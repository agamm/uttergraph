from __future__ import annotations

import json
import queue
import re
import threading
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .console import say
from .meeting import MeetingWriter, now_iso


REALTIME_SAMPLE_RATE = 24000


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    default_samplerate: int
    max_input_channels: int


@dataclass(frozen=True)
class QueuedAudioChunk:
    chunk_id: str
    path: Path
    queued_at: str
    duration_ms: int
    bytes_count: int


def list_input_devices() -> List[InputDevice]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Missing sounddevice. Install dependencies with `uv sync` or run `uv run uttergraph start`."
        ) from exc

    devices = []
    for index, device in enumerate(sd.query_devices()):
        channels = int(device.get("max_input_channels", 0))
        if channels <= 0:
            continue
        devices.append(
            InputDevice(
                index=index,
                name=str(device.get("name", "Input " + str(index))),
                default_samplerate=int(round(float(device.get("default_samplerate", REALTIME_SAMPLE_RATE)))),
                max_input_channels=channels,
            )
        )
    return devices


def choose_input_device(preselected: Optional[str] = None, prompt=None) -> InputDevice:  # type: ignore[no-untyped-def]
    devices = list_input_devices()
    if not devices:
        raise RuntimeError("No audio input devices were found.")
    default_index = _default_input_device_index()

    if preselected:
        if preselected.isdigit():
            device = _device_from_numeric_choice(devices, preselected, prefer_position=False)
            if device is not None:
                return device
        lowered = preselected.lower()
        matches = [device for device in devices if lowered in device.name.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise RuntimeError("Audio input matched more than one device; use the numeric device id.")
        raise RuntimeError(
            "Audio input device not found: "
            + preselected
            + "\nAvailable inputs:\n"
            + "\n".join(_format_input_device(device, position=index + 1) for index, device in enumerate(devices))
        )

    options = [
        _format_input_device(device, position=index + 1, default_index=default_index)
        for index, device in enumerate(devices)
    ]
    if prompt is None:
        say("Audio input sources:")
        for option in options:
            say("  " + option)
    while True:
        if prompt is None:
            choice = input("Choose input source number: ").strip()
        else:
            choice = prompt(
                "Choose input source",
                default="",
                title="Audio Input",
                detail="Select the microphone/source for this meeting.",
                options=options,
            ).strip()
        if not choice:
            for device in devices:
                if device.index == default_index:
                    return device
            return devices[0]
        if choice.isdigit():
            device = _device_from_numeric_choice(devices, choice, prefer_position=True)
            if device is not None:
                return device
        say("Please enter one of the listed numbers.")


def _default_input_device_index() -> Optional[int]:
    try:
        import sounddevice as sd
    except ImportError:
        return None
    default_device = sd.default.device
    if isinstance(default_device, (list, tuple)) and default_device:
        value = default_device[0]
    else:
        value = default_device
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _device_from_numeric_choice(
    devices: List[InputDevice],
    value: str,
    *,
    prefer_position: bool,
) -> Optional[InputDevice]:
    target = int(value)
    if prefer_position and 1 <= target <= len(devices):
        return devices[target - 1]
    for device in devices:
        if device.index == target:
            return device
    if not prefer_position and 1 <= target <= len(devices):
        return devices[target - 1]
    return None


def _format_input_device(
    device: InputDevice,
    position: int,
    default_index: Optional[int] = None,
) -> str:
    default_marker = " default" if device.index == default_index else ""
    return (
        f"{position}: {device.name} "
        f"(device id {device.index}, {device.max_input_channels} ch, "
        f"{device.default_samplerate} Hz{default_marker})"
    )


class AudioQueueLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, event: Dict[str, Any]) -> None:
        payload = dict(event)
        payload.setdefault("created_at", now_iso())
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def mark_queued(self, chunk: QueuedAudioChunk, source_sample_rate: int) -> None:
        self.append(
            {
                "type": "queued",
                "chunk_id": chunk.chunk_id,
                "path": str(chunk.path),
                "queued_at": chunk.queued_at,
                "duration_ms": chunk.duration_ms,
                "bytes": chunk.bytes_count,
                "source_sample_rate": source_sample_rate,
                "realtime_sample_rate": REALTIME_SAMPLE_RATE,
                "format": "pcm16-mono",
            }
        )

    def mark_sent(self, chunk_id: str) -> None:
        self.append({"type": "sent", "chunk_id": chunk_id})

    def mark_transcribed(self, chunk_ids: List[str], item_id: str) -> None:
        for chunk_id in chunk_ids:
            self.append({"type": "transcribed", "chunk_id": chunk_id, "item_id": item_id})

    def mark_error(self, chunk_id: str, error: str) -> None:
        self.append({"type": "send_error", "chunk_id": chunk_id, "error": error})

    def pending_chunks(self) -> List[QueuedAudioChunk]:
        queued: Dict[str, Dict[str, Any]] = {}
        transcribed = set()
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            event = json.loads(line)
            chunk_id = event.get("chunk_id")
            if not chunk_id:
                continue
            if event.get("type") == "queued":
                queued[chunk_id] = event
            elif event.get("type") == "transcribed":
                transcribed.add(chunk_id)
        pending = []
        for chunk_id, event in queued.items():
            if chunk_id in transcribed:
                continue
            path = Path(event["path"])
            if not path.exists():
                continue
            pending.append(
                QueuedAudioChunk(
                    chunk_id=chunk_id,
                    path=path,
                    queued_at=str(event.get("queued_at", event.get("created_at", ""))),
                    duration_ms=int(event.get("duration_ms", 0)),
                    bytes_count=int(event.get("bytes", 0)),
                )
            )
        pending.sort(key=lambda item: item.chunk_id)
        return pending


class AudioRecorder:
    def __init__(
        self,
        writer: MeetingWriter,
        device: InputDevice,
        chunk_ms: int = 500,
    ) -> None:
        self.writer = writer
        self.device = device
        self.chunk_ms = chunk_ms
        self.queue_log = AudioQueueLog(writer.audio_queue_path)
        self.transcription_queue: "queue.Queue[QueuedAudioChunk]" = queue.Queue()
        self._raw_queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stream = None
        self._wave: Optional[wave.Wave_write] = None
        self._error: Optional[BaseException] = None
        self._chunk_counter = self._existing_chunk_counter()
        self.raw_wav_path = self._next_raw_wav_path()

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Missing sounddevice. Install dependencies with `uv sync` or run `uv run uttergraph start`."
            ) from exc

        sample_rate = self.device.default_samplerate or REALTIME_SAMPLE_RATE
        blocksize = max(1, int(sample_rate * self.chunk_ms / 1000))
        self._wave = wave.open(str(self.raw_wav_path), "wb")
        self._wave.setnchannels(1)
        self._wave.setsampwidth(2)
        self._wave.setframerate(sample_rate)
        self._thread = threading.Thread(target=self._consume_loop, name="uttergraph-audio-writer", daemon=True)
        self._thread.start()
        self._stream = sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=blocksize,
            device=self.device.index,
            channels=1,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()
        self.writer.append_event(
            {
                "type": "audio.recording_started",
                "device_index": self.device.index,
                "device_name": self.device.name,
                "sample_rate": sample_rate,
                "raw_wav": str(self.raw_wav_path),
            }
        )
        self.writer.record_status("recording", "local audio recording started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:  # pragma: no cover - hardware cleanup path
                self.writer.append_event({"type": "audio.stop_error", "error": str(exc)})
        self._raw_queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._wave is not None:
            self._wave.close()
        if self._error is not None:
            say("audio writer failed: " + str(self._error))
        self.writer.append_event({"type": "audio.recording_stopped", "raw_wav": str(self.raw_wav_path)})

    def _next_raw_wav_path(self) -> Path:
        first_path = self.writer.audio_dir / "raw-audio.wav"
        if not first_path.exists():
            return first_path
        index = 2
        while True:
            path = self.writer.audio_dir / ("raw-audio-" + str(index).zfill(4) + ".wav")
            if not path.exists():
                return path
            index += 1

    def _existing_chunk_counter(self) -> int:
        highest = 0
        pattern = re.compile(r"chunk-(\d+)\.pcm$")
        for path in self.writer.chunks_dir.glob("chunk-*.pcm"):
            match = pattern.match(path.name)
            if not match:
                continue
            highest = max(highest, int(match.group(1)))
        return highest

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if status:
            self.writer.append_event({"type": "audio.input_status", "status": str(status)})
        self._raw_queue.put(bytes(indata))

    def _consume_loop(self) -> None:
        try:
            source_rate = self.device.default_samplerate or REALTIME_SAMPLE_RATE
            while not self._stop_event.is_set():
                item = self._raw_queue.get()
                if item is None:
                    break
                self._write_chunk(item, source_rate)
            while True:
                try:
                    item = self._raw_queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    self._write_chunk(item, source_rate)
        except Exception as exc:
            self._error = exc
            try:
                self.writer.append_event({"type": "audio.writer_error", "error": str(exc)})
            except Exception:
                pass

    def _write_chunk(self, raw_pcm: bytes, source_rate: int) -> None:
        if self._wave is not None:
            self._wave.writeframes(raw_pcm)

        realtime_pcm = resample_pcm16_mono(raw_pcm, source_rate, REALTIME_SAMPLE_RATE)
        self._chunk_counter += 1
        chunk_id = "chunk-" + str(self._chunk_counter).zfill(8)
        chunk_path = self.writer.chunks_dir / (chunk_id + ".pcm")
        chunk_path.write_bytes(realtime_pcm)
        duration_ms = int(round((len(realtime_pcm) / 2) / REALTIME_SAMPLE_RATE * 1000))
        chunk = QueuedAudioChunk(
            chunk_id=chunk_id,
            path=chunk_path,
            queued_at=datetime.now().isoformat(timespec="milliseconds"),
            duration_ms=duration_ms,
            bytes_count=len(realtime_pcm),
        )
        self.queue_log.mark_queued(chunk, source_sample_rate=source_rate)
        self.transcription_queue.put(chunk)


def resample_pcm16_mono(pcm_bytes: bytes, source_rate: int, target_rate: int) -> bytes:
    if source_rate == target_rate or not pcm_bytes:
        return pcm_bytes
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Missing numpy, which is required to resample audio for OpenAI Realtime transcription."
        ) from exc

    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    if len(samples) == 0:
        return b""
    target_len = max(1, int(round(len(samples) * target_rate / source_rate)))
    old_positions = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_positions = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    resampled = np.interp(new_positions, old_positions, samples)
    clipped = np.clip(resampled, -32768, 32767).astype("<i2")
    return clipped.tobytes()
