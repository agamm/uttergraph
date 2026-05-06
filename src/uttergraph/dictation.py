from __future__ import annotations

import array
import json
import math
import os
import queue
import re
import sys
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any, Optional, Set

from .audio import AudioQueueLog, QueuedAudioChunk
from .console import (
    show_action_busy,
    show_partial,
    show_silent,
    show_state,
    show_status,
    show_transcript,
)
from .meeting import MeetingWriter


@dataclass(frozen=True)
class DictationConfig:
    api_key: str
    model: str = "gpt-4o-transcribe-diarize"
    language: str = "en"
    chunking_strategy: str = "auto"
    stream: bool = True
    silence_rms_threshold: float = 80.0
    fallback_model: str = "gpt-4o-transcribe"
    max_retries: int = 3
    silence_calibration_chunks: int = 4
    silence_calibration_floor: float = 30.0
    silence_calibration_ceiling: float = 200.0


class DictationTranscriber:
    """Upload completed local WAV chunks to the Transcriptions API with diarization."""

    def __init__(
        self,
        incoming_chunks: "queue.Queue[QueuedAudioChunk]",
        queue_log: AudioQueueLog,
        writer: MeetingWriter,
        graph: Any,
        config: DictationConfig,
        client: Optional[Any] = None,
    ) -> None:
        if not config.api_key and client is None:
            raise RuntimeError("OPENAI_API_KEY is required for dictation transcription.")
        self.incoming_chunks = incoming_chunks
        self.queue_log = queue_log
        self.writer = writer
        self.graph = graph
        self.config = config
        self.client = client
        self._silence_threshold, self._silence_threshold_explicit = _resolve_silence_threshold(
            config.silence_rms_threshold
        )
        self._stop_event = threading.Event()
        self._finish_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._in_flight: Set[str] = set()
        self._written_item_ids = writer.transcript_item_ids()
        self._last_status = ""
        self._active_model = config.model
        self._fallback_used = False
        self._unknown_event_warned = False
        self._calibration_samples: list[float] = []
        self._calibrated = self._silence_threshold_explicit

    def start(self) -> None:
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.config.api_key)
        self._thread = threading.Thread(target=self._run, name="uttergraph-dictation", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 120.0, *, drain: bool = True) -> bool:
        if drain:
            self._finish_event.set()
        else:
            self._stop_event.set()
        if self._thread is None:
            return True
        self._thread.join(timeout=timeout)
        if not self._thread.is_alive():
            return True
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self.writer.append_event({"type": "dictation.stop_timeout"})
            return False
        return True

    def _run(self) -> None:
        self._status("recording", "dictation worker started")
        while not self._stop_event.is_set():
            chunk = self._next_chunk()
            if chunk is None:
                if self._finish_event.is_set():
                    break
                time.sleep(0.1)
                continue
            self._process_chunk(chunk)

    def _next_chunk(self) -> Optional[QueuedAudioChunk]:
        for chunk in self.queue_log.pending_chunks():
            if chunk.chunk_id not in self._in_flight:
                return chunk
        try:
            chunk = self.incoming_chunks.get(timeout=0.1)
        except queue.Empty:
            return None
        if not self._is_pending(chunk.chunk_id):
            return None
        return chunk

    def _process_chunk(self, chunk: QueuedAudioChunk) -> None:
        if chunk.chunk_id in self._in_flight or not self._is_pending(chunk.chunk_id):
            return
        self._in_flight.add(chunk.chunk_id)
        started_at = time.monotonic()
        try:
            silence_rms = _wav_pcm16_rms(chunk.path)
            if silence_rms is not None:
                self._maybe_calibrate_silence(silence_rms)
            if silence_rms is not None and silence_rms < self._silence_threshold:
                self._mark_locally_silent(chunk, silence_rms)
                return

            self.queue_log.mark_sent(chunk.chunk_id)
            show_action_busy("Dictating audio with speaker labels...")
            self.writer.append_event(
                {
                    "type": "dictation.chunk_started",
                    "chunk_id": chunk.chunk_id,
                    "duration_ms": chunk.duration_ms,
                    "rms": round(silence_rms, 2) if silence_rms is not None else None,
                    "model": self._active_model,
                }
            )
            segments = self._transcribe_with_retries(chunk)
            elapsed = time.monotonic() - started_at
            self.queue_log.mark_transcribed([chunk.chunk_id], item_id="dictation:" + chunk.chunk_id)
            self.writer.append_event(
                {
                    "type": "dictation.chunk_transcribed",
                    "chunk_id": chunk.chunk_id,
                    "segments": len(segments),
                    "latency_sec": round(elapsed, 3),
                    "model": self._active_model,
                }
            )
            if segments:
                show_status(f"Transcribed {len(segments)} speaker segment(s)")
            else:
                show_silent()
                show_status("Skipped silent audio chunk")
        except Exception as exc:
            self.queue_log.mark_error(chunk.chunk_id, str(exc))
            self.writer.append_event({"type": "dictation.error", "chunk_id": chunk.chunk_id, "error": str(exc)})
            self._status("offline · dictation behind", str(exc))
            if self._finish_event.is_set():
                self._stop_event.set()
            time.sleep(2.0)
        finally:
            self._in_flight.discard(chunk.chunk_id)
            show_action_busy(None)

    def _transcribe_with_retries(self, chunk: QueuedAudioChunk) -> list[str]:
        """Wrap _transcribe_chunk with exponential backoff and a one-time diarization fallback.

        Fallback is on its own budget — switching from diarized to plain doesn't consume a retry.
        Fallback only triggers on auth/404-style errors that signal the diarized model is genuinely
        unavailable for this account; transient 5xx/timeouts are retried instead, so a flaky chunk
        does not permanently downgrade the rest of the meeting.
        """
        max_attempts = max(1, self.config.max_retries)
        attempt = 0
        last_exc: Optional[Exception] = None
        while attempt < max_attempts:
            try:
                return self._transcribe_chunk(chunk)
            except Exception as exc:
                last_exc = exc
                message = str(exc)
                if (
                    not self._fallback_used
                    and self._active_model != self.config.fallback_model
                    and _looks_like_diarize_unavailable(exc, message)
                ):
                    show_status(
                        f"Diarized model unavailable; falling back to {self.config.fallback_model}."
                    )
                    self.writer.append_event(
                        {
                            "type": "dictation.fallback_to_plain",
                            "from_model": self._active_model,
                            "to_model": self.config.fallback_model,
                            "error": message,
                        }
                    )
                    self._active_model = self.config.fallback_model
                    self._fallback_used = True
                    # Don't burn a retry on the model switch.
                    continue
                attempt += 1
                if attempt >= max_attempts:
                    break
                delay = 2.0 ** (attempt - 1)
                self.writer.append_event(
                    {
                        "type": "dictation.retry",
                        "chunk_id": chunk.chunk_id,
                        "attempt": attempt,
                        "delay_seconds": delay,
                        "error": message,
                    }
                )
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _maybe_calibrate_silence(self, rms: float) -> None:
        """Estimate the noise floor from the first N chunks and pick a threshold a bit above it.

        Skipped entirely when the user set UTTERGRAPH_SILENCE_RMS_THRESHOLD explicitly. Bounded by
        config.silence_calibration_floor/ceiling so a freak loud or dead-quiet sample can't pin
        the threshold to absurd values.
        """
        if self._calibrated:
            return
        self._calibration_samples.append(rms)
        if len(self._calibration_samples) < self.config.silence_calibration_chunks:
            return
        baseline = sorted(self._calibration_samples)[len(self._calibration_samples) // 2]
        # Voice usually sits 3-5x above ambient noise; pick 2.5x to keep recall high.
        proposed = max(
            self.config.silence_calibration_floor,
            min(self.config.silence_calibration_ceiling, baseline * 2.5),
        )
        previous = self._silence_threshold
        self._silence_threshold = proposed
        self._calibrated = True
        self.writer.append_event(
            {
                "type": "dictation.silence_calibrated",
                "baseline_rms": round(baseline, 2),
                "samples": [round(value, 2) for value in self._calibration_samples],
                "previous_threshold": round(previous, 2),
                "new_threshold": round(proposed, 2),
            }
        )
        if abs(proposed - previous) > 5:
            show_status(
                f"Silence threshold auto-calibrated: {previous:.0f} -> {proposed:.0f} (baseline {baseline:.0f})."
            )

    def _mark_locally_silent(self, chunk: QueuedAudioChunk, silence_rms: float) -> None:
        self.queue_log.mark_transcribed([chunk.chunk_id], item_id="silence:" + chunk.chunk_id)
        self.writer.append_event(
            {
                "type": "dictation.chunk_skipped_local_silence",
                "chunk_id": chunk.chunk_id,
                "duration_ms": chunk.duration_ms,
                "rms": round(silence_rms, 2),
                "threshold": self._silence_threshold,
            }
        )
        show_silent()
        show_status("Skipped silent audio locally")

    def _transcribe_chunk(self, chunk: QueuedAudioChunk) -> list[str]:
        assert self.client is not None
        diarized = "diarize" in self._active_model.lower()
        request: dict[str, Any] = {
            "model": self._active_model,
            "response_format": "diarized_json" if diarized else "json",
            "chunking_strategy": self.config.chunking_strategy,
            "language": self.config.language,
            "stream": self.config.stream,
        }
        segments: list[str] = []
        done_text = ""
        with chunk.path.open("rb") as handle:
            response = self.client.audio.transcriptions.create(file=handle, **request)
            if self.config.stream:
                for event in response:
                    payload = _event_to_dict(event)
                    event_type = str(payload.get("type") or "")
                    if event_type == "transcript.text.segment":
                        text = str(payload.get("text") or "").strip()
                        if text:
                            speaker = _speaker_label(payload.get("speaker"))
                            item_id = _segment_item_id(chunk, payload, len(segments))
                            self._write_segment(text=text, speaker=speaker, chunk=chunk, payload=payload, item_id=item_id)
                            segments.append(text)
                    elif event_type == "transcript.text.done":
                        done_text = str(payload.get("text") or "").strip()
                    elif event_type == "transcript.text.delta":
                        delta = str(payload.get("delta") or "").strip()
                        if delta:
                            show_partial(delta)
                    else:
                        self.writer.append_event(
                            {
                                "type": "dictation.server_event",
                                "chunk_id": chunk.chunk_id,
                                "event": event_type,
                            }
                        )
                        if not self._unknown_event_warned and event_type:
                            self._unknown_event_warned = True
                            show_status(
                                f"Unknown transcription stream event '{event_type}'; "
                                "OpenAI may have changed the API. Continuing."
                            )
            else:
                payload = _event_to_dict(response)
                for segment in _response_segments(payload):
                    text = str(segment.get("text") or "").strip()
                    if not text:
                        continue
                    speaker = _speaker_label(segment.get("speaker"))
                    item_id = _segment_item_id(chunk, segment, len(segments))
                    self._write_segment(text=text, speaker=speaker, chunk=chunk, payload=segment, item_id=item_id)
                    segments.append(text)
                done_text = str(payload.get("text") or "").strip()

        if not segments and done_text and not self._chunk_has_written_segment(chunk.chunk_id):
            item_id = chunk.chunk_id + ":done"
            self._write_segment(text=done_text, speaker="Unknown speaker", chunk=chunk, payload={}, item_id=item_id)
            segments.append(done_text)
        return segments

    def _write_segment(
        self,
        *,
        text: str,
        speaker: str,
        chunk: QueuedAudioChunk,
        payload: dict[str, Any],
        item_id: str,
    ) -> None:
        if item_id in self._written_item_ids:
            self.writer.append_event(
                {
                    "type": "dictation.segment_duplicate_skipped",
                    "chunk_id": chunk.chunk_id,
                    "item_id": item_id,
                }
            )
            return
        show_transcript(speaker + ": " + text)
        evidence = self.writer.write_transcript_turn(text, speaker=speaker, item_id=item_id)
        self.writer.append_event(
            {
                "type": "dictation.segment",
                "chunk_id": chunk.chunk_id,
                "item_id": item_id,
                "speaker": speaker,
                "start": payload.get("start"),
                "end": payload.get("end"),
                "text": text,
                "evidence": evidence.ref,
            }
        )
        self._written_item_ids.add(item_id)
        self.graph.process_transcript_turn(text, evidence)

    def _status(self, status: str, detail: str = "") -> None:
        if status == self._last_status:
            return
        self._last_status = status
        show_state(status)
        self.writer.record_status(status, detail)

    def _is_pending(self, chunk_id: str) -> bool:
        return any(chunk.chunk_id == chunk_id for chunk in self.queue_log.pending_chunks())

    def _chunk_has_written_segment(self, chunk_id: str) -> bool:
        prefix = chunk_id + ":"
        return any(item_id.startswith(prefix) for item_id in self._written_item_ids)


def _event_to_dict(event: Any) -> dict[str, Any]:
    if hasattr(event, "model_dump"):
        return event.model_dump()
    if isinstance(event, dict):
        return event
    return json.loads(json.dumps(event, default=lambda value: getattr(value, "__dict__", str(value))))


def _response_segments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    segments = payload.get("segments")
    if isinstance(segments, list):
        return [segment for segment in segments if isinstance(segment, dict)]
    return []


def _speaker_label(value: Any) -> str:
    clean = str(value or "").strip()
    if not clean:
        return "Unknown speaker"
    lowered = clean.lower()
    # Strip API-style prefixes (speaker_0, speaker-A) so we don't end up with "Speaker speaker_0".
    stripped = re.sub(r"^speaker[_\-\s]*", "", clean, flags=re.IGNORECASE).strip()
    if not stripped:
        return "Unknown speaker"
    if lowered.startswith("speaker"):
        return "Speaker " + stripped if stripped != clean else clean
    return "Speaker " + stripped


def _segment_item_id(chunk: QueuedAudioChunk, payload: dict[str, Any], index: int) -> str:
    raw_id = str(payload.get("id") or payload.get("segment_id") or "").strip()
    suffix = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_id).strip("-") if raw_id else ""
    if not suffix:
        suffix = str(index).zfill(4)
    return chunk.chunk_id + ":" + suffix


def _resolve_silence_threshold(default: float) -> tuple[float, bool]:
    """Returns (threshold, user_set_explicitly). When unset, calibration kicks in at runtime."""
    raw_value = os.environ.get("UTTERGRAPH_SILENCE_RMS_THRESHOLD")
    if raw_value is None:
        return default, False
    try:
        return max(0.0, float(raw_value)), True
    except ValueError:
        return default, False


def _looks_like_diarize_unavailable(exc: Exception, message: str) -> bool:
    """Conservative: only fall back when the API clearly says the diarized model isn't available.

    Reads `status_code` off the exception (openai SDK exceptions expose this) and only fires on
    401/403/404 paired with a diarization-related message. Plain transient errors (timeouts,
    5xx, connection resets) take the retry path instead.
    """
    status_code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = message.lower()
    diarize_mentioned = "diariz" in text or "diarized_json" in text
    if not diarize_mentioned:
        return False
    if status_code in (401, 403, 404):
        return True
    # Some SDK error wrappers don't surface status_code; trust strong textual signals only.
    if "not found" in text or "does not have access" in text or "model_not_found" in text:
        return True
    return False


def _wav_pcm16_rms(path) -> Optional[float]:  # type: ignore[no-untyped-def]
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getsampwidth() != 2:
                return None
            frames = handle.readframes(handle.getnframes())
    except (OSError, wave.Error):
        return None
    if not frames:
        return 0.0
    samples = array.array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    total = sum(sample * sample for sample in samples)
    return math.sqrt(total / len(samples))
