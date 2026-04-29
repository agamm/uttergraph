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
from .console import get_live_ui, say, show_action_busy, show_status
from .meeting import MeetingWriter


@dataclass(frozen=True)
class DictationConfig:
    api_key: str
    model: str = "gpt-4o-transcribe-diarize"
    language: str = "en"
    chunking_strategy: str = "auto"
    stream: bool = True
    silence_rms_threshold: float = 80.0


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
        self._stop_event = threading.Event()
        self._finish_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._in_flight: Set[str] = set()
        self._written_item_ids = writer.transcript_item_ids()
        self._last_status = ""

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
        self._status("online, recording and dictating", "dictation worker started")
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
        if chunk.chunk_id in self._in_flight:
            return
        if not self._is_pending(chunk.chunk_id):
            return
        self._in_flight.add(chunk.chunk_id)
        started_at = time.monotonic()
        try:
            silence_rms = _wav_pcm16_rms(chunk.path)
            threshold = _silence_rms_threshold(self.config.silence_rms_threshold)
            if silence_rms is not None and silence_rms < threshold:
                self.queue_log.mark_transcribed([chunk.chunk_id], item_id="silence:" + chunk.chunk_id)
                self.writer.append_event(
                    {
                        "type": "dictation.chunk_skipped_local_silence",
                        "chunk_id": chunk.chunk_id,
                        "duration_ms": chunk.duration_ms,
                        "rms": round(silence_rms, 2),
                        "threshold": threshold,
                    }
                )
                self._show_silent()
                show_status("Skipped silent audio locally")
                return

            self.queue_log.mark_sent(chunk.chunk_id)
            show_action_busy("Dictating audio with speaker labels...")
            self.writer.append_event(
                {
                    "type": "dictation.chunk_started",
                    "chunk_id": chunk.chunk_id,
                    "duration_ms": chunk.duration_ms,
                    "rms": round(silence_rms, 2) if silence_rms is not None else None,
                }
            )
            segments = self._transcribe_chunk(chunk)
            elapsed = time.monotonic() - started_at
            self.queue_log.mark_transcribed([chunk.chunk_id], item_id="dictation:" + chunk.chunk_id)
            self.writer.append_event(
                {
                    "type": "dictation.chunk_transcribed",
                    "chunk_id": chunk.chunk_id,
                    "segments": len(segments),
                    "latency_sec": round(elapsed, 3),
                }
            )
            if segments:
                show_status("Transcribed " + str(len(segments)) + " speaker segment(s)")
            else:
                self._show_silent()
                show_status("Skipped silent audio chunk")
        except Exception as exc:
            self.queue_log.mark_error(chunk.chunk_id, str(exc))
            self.writer.append_event({"type": "dictation.error", "chunk_id": chunk.chunk_id, "error": str(exc)})
            self._status("offline, recording... dictation behind", str(exc))
            if self._finish_event.is_set():
                self._stop_event.set()
            time.sleep(2.0)
        finally:
            self._in_flight.discard(chunk.chunk_id)
            show_action_busy(None)

    def _transcribe_chunk(self, chunk: QueuedAudioChunk) -> list[str]:
        assert self.client is not None
        request: dict[str, Any] = {
            "model": self.config.model,
            "response_format": "diarized_json",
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
                            self._write_segment(
                                text=text,
                                speaker=speaker,
                                chunk=chunk,
                                payload=payload,
                                item_id=item_id,
                            )
                            segments.append(text)
                    elif event_type == "transcript.text.done":
                        done_text = str(payload.get("text") or "").strip()
                    elif event_type == "transcript.text.delta":
                        delta = str(payload.get("delta") or "").strip()
                        if delta:
                            self._show_delta(delta)
                    else:
                        self.writer.append_event(
                            {
                                "type": "dictation.server_event",
                                "chunk_id": chunk.chunk_id,
                                "event": event_type,
                            }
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
        self._show_transcript(speaker + ": " + text)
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
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.set_status(status)
        else:
            say("status: " + status)
        self.writer.record_status(status, detail)

    def _show_delta(self, text: str) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.partial_delta(text)
        else:
            say("partial: " + text)

    def _show_transcript(self, text: str) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.transcript(text)
        else:
            say("transcript: " + text)

    def _show_silent(self) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.silent()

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
    if lowered.startswith("speaker"):
        return clean
    return "Speaker " + clean


def _segment_item_id(chunk: QueuedAudioChunk, payload: dict[str, Any], index: int) -> str:
    raw_id = str(payload.get("id") or payload.get("segment_id") or "").strip()
    if raw_id:
        suffix = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_id).strip("-")
    else:
        suffix = str(index).zfill(4)
    return chunk.chunk_id + ":" + (suffix or str(index).zfill(4))


def _silence_rms_threshold(default: float) -> float:
    raw_value = os.environ.get("UTTERGRAPH_SILENCE_RMS_THRESHOLD")
    if raw_value is None:
        return default
    try:
        return max(0.0, float(raw_value))
    except ValueError:
        return default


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
