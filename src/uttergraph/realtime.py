from __future__ import annotations

import base64
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from .audio import AudioQueueLog, QueuedAudioChunk
from .console import get_live_ui, say
from .meeting import MeetingWriter


@dataclass(frozen=True)
class RealtimeConfig:
    api_key: str
    realtime_model: str = "gpt-realtime"
    transcription_model: str = "gpt-4o-transcribe"
    language: str = "en"
    prompt: str = ""
    realtime_url: str = ""
    rotate_after_seconds: int = 3000
    stream_commit_ms: int = 0
    noise_reduction: str = "far_field"
    vad_threshold: float = 0.65
    vad_silence_duration_ms: int = 500
    transcript_flush_words: int = 24
    transcript_flush_seconds: float = 4.0
    min_transcript_logprob: float = -2.0


class RealtimeReconnect(RuntimeError):
    pass


class RealtimeTranscriber:
    def __init__(
        self,
        incoming_chunks: "queue.Queue[QueuedAudioChunk]",
        queue_log: AudioQueueLog,
        writer: MeetingWriter,
        graph: Any,
        config: RealtimeConfig,
    ) -> None:
        self.incoming_chunks = incoming_chunks
        self.queue_log = queue_log
        self.writer = writer
        self.graph = graph
        self.config = config
        self._stop_event = threading.Event()
        self._finish_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ws = None
        self._last_status = ""
        self._flush_deadline: Optional[float] = None
        self._buffer_dirty = False
        self._buffer_duration_ms = 0
        self._seen_transcript_items: Set[str] = set()
        self._open_buffer_chunk_ids: list[str] = []
        self._pending_commit_chunk_ids: list[list[str]] = []
        self._item_chunk_ids: Dict[str, list[str]] = {}
        self._flushed_transcript_items: Set[str] = set()
        self._item_sequence: list[str] = []
        self._item_order: Dict[str, int] = {}
        self._arrival_order = 0
        self._transcript_buffer: list[tuple[int, str, str]] = []
        self._transcript_buffer_started_at: Optional[float] = None
        self._vad_speech_active = False
        self._vad_speech_seen_since_commit = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="uttergraph-realtime", daemon=True)
        self._thread.start()

    def stop(self, flush_timeout: float = 12.0) -> None:
        self._finish_event.set()
        self._flush_deadline = time.monotonic() + flush_timeout
        if self._thread is not None:
            self._thread.join(timeout=flush_timeout + 2.0)
        self._close_ws()
        if self._thread is not None and self._thread.is_alive():
            self._stop_event.set()
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        if not self.config.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for realtime transcription.")

        while not self._stop_event.is_set():
            try:
                ws = self._connect()
                self._ws = ws
                self._configure_session(ws)
                self._status("online, recording and transcribing", "Realtime WebSocket connected")
                self._run_connected(ws)
                self._flush_transcript_buffer(force=True)
                if self._finish_event.is_set():
                    break
            except RealtimeReconnect as exc:
                self._flush_transcript_buffer(force=True)
                self.writer.append_event({"type": "realtime.reconnect", "reason": str(exc)})
                self._close_ws()
                if self._finish_event.is_set():
                    break
            except Exception as exc:
                self._flush_transcript_buffer(force=True)
                self._close_ws()
                if self._stop_event.is_set() or self._finish_event.is_set():
                    break
                if self._is_quota_error(str(exc)):
                    self._handle_quota_unavailable(str(exc))
                    break
                self._status("offline, recording... transcription behind", str(exc))
                self.writer.append_event({"type": "realtime.error", "error": str(exc)})
                self._sleep_with_stop(2.0)

    def _connect(self) -> Any:
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError(
                "Missing websocket-client. Install dependencies with `uv sync` or run `uv run uttergraph start`."
            ) from exc

        url = self.config.realtime_url or (
            "wss://api.openai.com/v1/realtime?intent=transcription"
        )
        headers = ["Authorization: Bearer " + self.config.api_key]
        ws = websocket.create_connection(url, header=headers, timeout=10)
        ws.settimeout(0.05)
        self.writer.append_event({"type": "realtime.connected", "url": self._redact_url(url)})
        return ws

    def _configure_session(self, ws: Any) -> None:
        turn_detection: Optional[Dict[str, Any]]
        if self._manual_commit_mode():
            turn_detection = None
        else:
            turn_detection = {
                "type": "server_vad",
                "threshold": self.config.vad_threshold,
                "prefix_padding_ms": 300,
                "silence_duration_ms": self.config.vad_silence_duration_ms,
            }
        noise_reduction = None
        if self.config.noise_reduction:
            noise_reduction = {"type": self.config.noise_reduction}
        session: Dict[str, Any] = {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "noise_reduction": noise_reduction,
                    "transcription": {
                        "model": self.config.transcription_model,
                        "language": self.config.language,
                    },
                    "turn_detection": turn_detection,
                }
            },
            "include": ["item.input_audio_transcription.logprobs"],
        }
        if self.config.prompt:
            session["audio"]["input"]["transcription"]["prompt"] = self.config.prompt
        ws.send(json.dumps({"type": "session.update", "session": session}))
        self.writer.append_event(
            {
                "type": "realtime.session_update_sent",
                "realtime_model": self.config.realtime_model,
                "transcription_model": self.config.transcription_model,
                "language": self.config.language,
            }
        )
        self._wait_for_session_update(ws)

    def _wait_for_session_update(self, ws: Any) -> None:
        deadline = time.monotonic() + 5.0
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            try:
                message = ws.recv()
            except Exception as exc:
                if exc.__class__.__name__ == "WebSocketTimeoutException":
                    continue
                raise
            if not message:
                raise RuntimeError("Realtime WebSocket closed before session update")
            event = json.loads(message)
            event_type = event.get("type", "")
            if event_type == "error":
                error = event.get("error", {})
                message_text = error.get("message") or json.dumps(error)
                raise RuntimeError("Realtime error: " + message_text)
            self.writer.append_event({"type": "realtime.server_event", "event": event_type})
            if event_type in {"session.updated", "transcription_session.updated"}:
                return
        self.writer.append_event({"type": "realtime.session_update_wait_timeout"})

    def _run_connected(self, ws: Any) -> None:
        sent_this_connection: Set[str] = set()
        connected_at = time.monotonic()
        self._send_pending(ws, sent_this_connection)
        while not self._stop_event.is_set():
            self._send_pending(ws, sent_this_connection)
            self._send_live_chunks(ws, sent_this_connection)
            if self._should_commit_stream_buffer():
                self._commit_audio_buffer(ws)
            if self._finish_event.is_set() and self.incoming_chunks.empty():
                if self._buffer_dirty:
                    if self._manual_commit_mode():
                        self._commit_audio_buffer(ws)
                    elif not self._vad_speech_active and not self._vad_speech_seen_since_commit:
                        self._mark_open_buffer_no_speech("vad_no_speech_shutdown")
                if self._flush_deadline is not None and time.monotonic() >= self._flush_deadline:
                    if self._buffer_dirty:
                        if self._manual_commit_mode() or self._vad_speech_active or self._vad_speech_seen_since_commit:
                            self._commit_audio_buffer(ws)
                        else:
                            self._mark_open_buffer_no_speech("vad_no_speech_shutdown")
                    self._flush_transcript_buffer(force=True)
                    break
            self._receive_event(ws, connected_at)
            self._flush_transcript_buffer()

    def _send_pending(self, ws: Any, sent_this_connection: Set[str], max_batch: int = 50) -> None:
        sent = 0
        for chunk in self.queue_log.pending_chunks():
            if self._stop_event.is_set():
                return
            if chunk.chunk_id in sent_this_connection:
                continue
            self._send_chunk(ws, chunk)
            sent_this_connection.add(chunk.chunk_id)
            sent += 1
            if self._should_commit_stream_buffer():
                self._commit_audio_buffer(ws)
            if sent >= max_batch:
                return

    def _send_live_chunks(self, ws: Any, sent_this_connection: Set[str]) -> None:
        while True:
            try:
                chunk = self.incoming_chunks.get_nowait()
            except queue.Empty:
                return
            if chunk.chunk_id in sent_this_connection:
                continue
            self._send_chunk(ws, chunk)
            sent_this_connection.add(chunk.chunk_id)
            if self._should_commit_stream_buffer():
                self._commit_audio_buffer(ws)

    def _send_chunk(self, ws: Any, chunk: QueuedAudioChunk) -> None:
        try:
            payload = base64.b64encode(chunk.path.read_bytes()).decode("ascii")
            ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": payload}))
            self._buffer_dirty = True
            self._buffer_duration_ms += chunk.duration_ms
            self._open_buffer_chunk_ids.append(chunk.chunk_id)
            self.queue_log.mark_sent(chunk.chunk_id)
        except Exception as exc:
            self.queue_log.mark_error(chunk.chunk_id, str(exc))
            raise

    def _should_commit_stream_buffer(self) -> bool:
        return (
            self._manual_commit_mode()
            and self._buffer_dirty
            and self._buffer_duration_ms >= self.config.stream_commit_ms
        )

    def _commit_audio_buffer(self, ws: Any) -> None:
        if not self._buffer_dirty:
            return
        chunk_ids = list(self._open_buffer_chunk_ids)
        self._open_buffer_chunk_ids = []
        if chunk_ids:
            self._pending_commit_chunk_ids.append(chunk_ids)
        try:
            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            self.writer.append_event({"type": "realtime.commit_sent"})
            self._buffer_dirty = False
            self._buffer_duration_ms = 0
        except Exception:
            if chunk_ids:
                if self._pending_commit_chunk_ids and self._pending_commit_chunk_ids[-1] == chunk_ids:
                    self._pending_commit_chunk_ids.pop()
                self._open_buffer_chunk_ids = chunk_ids + self._open_buffer_chunk_ids
            self._buffer_dirty = True
            raise

    def _receive_event(self, ws: Any, connected_at: float) -> None:
        try:
            message = ws.recv()
        except Exception as exc:
            if exc.__class__.__name__ == "WebSocketTimeoutException":
                return
            raise
        if not message:
            raise RuntimeError("Realtime WebSocket closed")
        try:
            event = json.loads(message)
        except json.JSONDecodeError:
            self.writer.append_event({"type": "realtime.unparseable_event", "message": str(message)[:500]})
            return

        event_type = event.get("type", "")
        if event_type == "error":
            error = event.get("error", {})
            message_text = error.get("message") or json.dumps(error)
            if self._finish_event.is_set():
                self.writer.append_event({"type": "realtime.error", "error": message_text})
                return
            raise RuntimeError("Realtime error: " + message_text)
        if event_type == "conversation.item.input_audio_transcription.delta":
            delta = event.get("delta", "")
            if delta:
                self._show_partial_delta(delta)
            return
        if event_type == "input_audio_buffer.speech_started":
            self._vad_speech_active = True
            self._vad_speech_seen_since_commit = True
            self.writer.append_event({"type": "realtime.server_event", "event": event_type})
            return
        if event_type == "input_audio_buffer.speech_stopped":
            self._vad_speech_active = False
            self.writer.append_event({"type": "realtime.server_event", "event": event_type})
            return
        if event_type == "input_audio_buffer.cleared":
            self.writer.append_event({"type": "realtime.server_event", "event": event_type})
            return
        if event_type == "conversation.item.input_audio_transcription.segment":
            text = str(event.get("text", "")).strip()
            if text:
                self._show_partial_text(text)
            self.writer.append_event(
                {
                    "type": "realtime.transcription_segment",
                    "item_id": event.get("item_id"),
                    "segment_id": event.get("id"),
                    "text": text,
                    "start": event.get("start"),
                    "end": event.get("end"),
                    "speaker": event.get("speaker"),
                }
            )
            return
        if event_type == "conversation.item.input_audio_transcription.failed":
            error = event.get("error", {})
            error_code = str(error.get("code") or "")
            message_text = error.get("message") or json.dumps(error)
            self.writer.append_event(
                {
                    "type": "realtime.transcription_failed",
                    "item_id": event.get("item_id"),
                    "code": error_code,
                    "error": message_text,
                }
            )
            item_id = str(event.get("item_id") or "")
            if self._is_unintelligible_error(error_code, message_text):
                self._mark_item_transcribed(item_id)
                return
            self._mark_item_failed(item_id, message_text)
            if self._is_quota_error(message_text):
                self._handle_quota_unavailable(message_text)
            else:
                say("transcription failed: " + message_text)
            return
        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript = event.get("transcript", "").strip()
            item_id = str(event.get("item_id") or event.get("event_id") or "")
            self._handle_completed_transcript(transcript, item_id, self._average_logprob(event))
            if time.monotonic() - connected_at > self.config.rotate_after_seconds:
                raise RealtimeReconnect("Rotating Realtime transcription session after completed turn.")
            return
        if event_type in {
            "session.created",
            "session.updated",
            "transcription_session.created",
            "transcription_session.updated",
            "input_audio_buffer.committed",
            "conversation.item.created",
            "conversation.item.added",
            "conversation.item.done",
        }:
            self._record_item_order(event)
            if event_type == "input_audio_buffer.committed":
                self._vad_speech_active = False
                self._vad_speech_seen_since_commit = False
                item_id = str(event.get("item_id") or "")
                if self._manual_commit_mode():
                    if self._pending_commit_chunk_ids:
                        committed_chunk_ids = self._pending_commit_chunk_ids.pop(0)
                    else:
                        committed_chunk_ids = []
                else:
                    committed_chunk_ids = list(self._open_buffer_chunk_ids)
                    self._open_buffer_chunk_ids = []
                    self._buffer_dirty = False
                    self._buffer_duration_ms = 0
                if item_id and committed_chunk_ids:
                    existing = self._item_chunk_ids.setdefault(item_id, [])
                    existing.extend(committed_chunk_ids)
                    if item_id in self._flushed_transcript_items:
                        self._mark_item_transcribed(item_id)
            transcript = self._extract_item_transcript(event)
            if transcript:
                item_id = str(event.get("item", {}).get("id") or event.get("item_id") or event.get("event_id") or "")
                self._handle_completed_transcript(transcript, item_id, self._average_logprob(event))
            self.writer.append_event({"type": "realtime.server_event", "event": event_type})
            return
        self.writer.append_event({"type": "realtime.server_event", "event": event_type})

    def _handle_completed_transcript(
        self,
        transcript: str,
        item_id: str,
        average_logprob: Optional[float] = None,
    ) -> None:
        if not transcript:
            return
        if item_id and item_id in self._seen_transcript_items:
            return
        if item_id:
            self._seen_transcript_items.add(item_id)
        if self._should_drop_low_confidence(average_logprob):
            self.writer.append_event(
                {
                    "type": "realtime.transcript_dropped_low_confidence",
                    "item_id": item_id,
                    "average_logprob": average_logprob,
                    "text": transcript[:240],
                }
            )
            if item_id:
                self._flushed_transcript_items.add(item_id)
            self._mark_item_transcribed(item_id)
            return
        self._show_transcript(transcript)
        if self._manual_commit_mode():
            self._buffer_completed_transcript(transcript, item_id)
            self._flush_transcript_buffer()
        else:
            self._write_transcript_turn(transcript, [item_id] if item_id else [])

    def _buffer_completed_transcript(self, transcript: str, item_id: str) -> None:
        if self._transcript_buffer_started_at is None:
            self._transcript_buffer_started_at = time.monotonic()
        self._arrival_order += 1
        order = self._item_order.get(item_id, 1_000_000 + self._arrival_order)
        self._transcript_buffer.append((order, item_id, transcript))

    def _flush_transcript_buffer(self, force: bool = False) -> None:
        if not self._transcript_buffer:
            return
        combined_text = self._join_transcript_parts(text for _, _, text in self._transcript_buffer)
        word_count = len(combined_text.split())
        age = 0.0
        if self._transcript_buffer_started_at is not None:
            age = time.monotonic() - self._transcript_buffer_started_at
        should_flush = (
            force
            or word_count >= self.config.transcript_flush_words
            or age >= self.config.transcript_flush_seconds
        )
        if not should_flush:
            return
        entries = sorted(self._transcript_buffer, key=lambda entry: entry[0])
        item_ids = [item_id for _, item_id, _ in entries if item_id]
        text = self._join_transcript_parts(text for _, _, text in entries)
        self._transcript_buffer = []
        self._transcript_buffer_started_at = None
        self._write_transcript_turn(text, item_ids)

    def _write_transcript_turn(self, transcript: str, item_ids: List[str]) -> None:
        clean_transcript = transcript.strip()
        if not clean_transcript:
            return
        item_id = ",".join(item_ids) if item_ids else None
        evidence = self.writer.write_transcript_turn(
            clean_transcript,
            speaker="Unknown speaker",
            item_id=item_id,
        )
        self.graph.process_transcript_turn(clean_transcript, evidence)
        for completed_item_id in item_ids:
            self._flushed_transcript_items.add(completed_item_id)
            self._mark_item_transcribed(completed_item_id)

    def _record_item_order(self, event: Dict[str, Any]) -> None:
        item = event.get("item")
        if not isinstance(item, dict):
            item = {}
        item_id = str(item.get("id") or event.get("item_id") or "")
        if not item_id or item_id in self._item_order:
            return
        previous_item_id = str(item.get("previous_item_id") or event.get("previous_item_id") or "")
        if previous_item_id and previous_item_id in self._item_sequence:
            insert_at = self._item_sequence.index(previous_item_id) + 1
            self._item_sequence.insert(insert_at, item_id)
        else:
            self._item_sequence.append(item_id)
        self._item_order = {value: index for index, value in enumerate(self._item_sequence)}

    def _join_transcript_parts(self, parts: Any) -> str:
        text = ""
        for part in parts:
            clean = str(part).strip()
            if not clean:
                continue
            if not text:
                text = clean
            elif clean.startswith((".", ",", "?", "!", ";", ":", "'", "\"", ")", "]")):
                text += clean
            else:
                text += " " + clean
        return text.strip()

    def _mark_item_transcribed(self, item_id: str) -> None:
        if not item_id:
            return
        chunk_ids = self._item_chunk_ids.pop(item_id, [])
        if chunk_ids:
            self.queue_log.mark_transcribed(chunk_ids, item_id)

    def _mark_item_failed(self, item_id: str, error: str) -> None:
        if not item_id:
            return
        for chunk_id in self._item_chunk_ids.get(item_id, []):
            self.queue_log.mark_error(chunk_id, error)

    def _mark_open_buffer_no_speech(self, reason: str) -> None:
        chunk_ids = list(self._open_buffer_chunk_ids)
        self._open_buffer_chunk_ids = []
        self._buffer_dirty = False
        self._buffer_duration_ms = 0
        if not chunk_ids:
            return
        self.queue_log.mark_transcribed(chunk_ids, item_id=reason)
        self.writer.append_event(
            {
                "type": "realtime.no_speech_audio_skipped",
                "chunks": len(chunk_ids),
                "reason": reason,
            }
        )

    def _manual_commit_mode(self) -> bool:
        return self.config.stream_commit_ms > 0

    def _handle_quota_unavailable(self, message_text: str) -> None:
        self._status(
            "offline, recording locally... transcription quota unavailable",
            message_text,
        )
        self.writer.append_event({"type": "realtime.quota_unavailable", "error": message_text})
        say("transcription unavailable: OpenAI quota exceeded. Recording locally and keeping audio queued.")
        self._drain_without_sending()

    def _is_quota_error(self, message_text: str) -> bool:
        lowered = message_text.lower()
        return "insufficient_quota" in lowered or "exceeded your current quota" in lowered

    def _is_unintelligible_error(self, error_code: str, message_text: str) -> bool:
        lowered = (error_code + " " + message_text).lower()
        return "audio_unintelligible" in lowered or "could not be transcribed" in lowered

    def _extract_item_transcript(self, event: Dict[str, Any]) -> str:
        item = event.get("item")
        if not isinstance(item, dict):
            return ""
        content = item.get("content")
        if not isinstance(content, list):
            return ""
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            transcript = str(part.get("transcript") or "").strip()
            if transcript:
                parts.append(transcript)
        return " ".join(parts).strip()

    def _average_logprob(self, event: Dict[str, Any]) -> Optional[float]:
        values: list[float] = []

        def collect(value: Any) -> None:
            if isinstance(value, dict):
                raw_logprob = value.get("logprob")
                if isinstance(raw_logprob, (int, float)):
                    values.append(float(raw_logprob))
                for nested in value.values():
                    if isinstance(nested, (dict, list)):
                        collect(nested)
            elif isinstance(value, list):
                for item in value:
                    collect(item)

        collect(event.get("logprobs"))
        if not values:
            collect(event.get("item"))
        if not values:
            return None
        return sum(values) / len(values)

    def _should_drop_low_confidence(self, average_logprob: Optional[float]) -> bool:
        if average_logprob is None:
            return False
        return average_logprob < self.config.min_transcript_logprob

    def _drain_without_sending(self) -> None:
        while not self._stop_event.is_set() and not self._finish_event.is_set():
            try:
                self.incoming_chunks.get(timeout=0.5)
            except queue.Empty:
                continue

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

    def _show_partial_delta(self, delta: str) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.partial_delta(delta)
        else:
            say("partial: " + delta)

    def _show_partial_text(self, text: str) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.partial_text(text)
        else:
            say("partial: " + text)

    def _show_transcript(self, transcript: str) -> None:
        ui = get_live_ui()
        if ui is not None and ui.active:
            ui.transcript(transcript)
        else:
            say("transcript: " + transcript)

    def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        self._ws = None

    def _sleep_with_stop(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop_event.is_set() and time.monotonic() < end:
            time.sleep(0.1)

    def _redact_url(self, url: str) -> str:
        return url.replace(os.environ.get("OPENAI_API_KEY", ""), "<redacted>")
