from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from uttergraph.audio import choose_input_device


def main() -> int:
    args = build_parser().parse_args()
    load_dotenv(Path.cwd() / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is required. Add it to .env or export it.", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key)
    request: dict[str, Any] = {
        "model": args.model,
        "response_format": args.response_format,
        "stream": not args.no_stream,
    }
    if args.language:
        request["language"] = args.language
    if args.chunking_strategy:
        request["chunking_strategy"] = args.chunking_strategy
    if args.known_speaker:
        names, references = load_known_speakers(args.known_speaker)
        request["extra_body"] = {
            "known_speaker_names": names,
            "known_speaker_references": references,
        }

    if args.rolling_window_seconds and not args.audio_file:
        return record_rolling(args, client, request)

    audio_path = Path(args.audio_file).expanduser().resolve() if args.audio_file else record_sample(args)
    print("Audio file: " + str(audio_path))
    transcribe_file(client, audio_path, request)
    return 0


def transcribe_file(
    client: OpenAI,
    audio_path: Path,
    request: dict[str, Any],
    label: str = "file",
    captured_at: float | None = None,
) -> None:
    started_at = time.perf_counter()
    with audio_path.open("rb") as handle:
        response = client.audio.transcriptions.create(file=handle, **request)
        if not request.get("stream"):
            elapsed = time.perf_counter() - started_at
            print(label + " total_latency_sec=" + format(elapsed, ".3f"))
            print_response(response)
            return

        first_event_at = None
        text_parts: list[str] = []
        segments: list[dict[str, Any]] = []
        for event in response:
            now = time.perf_counter()
            if first_event_at is None:
                first_event_at = now
                print(label + " first_event_latency_sec=" + format(first_event_at - started_at, ".3f"))
                if captured_at is not None:
                    print(label + " first_event_after_window_capture_sec=" + format(first_event_at - captured_at, ".3f"))
            payload = event_to_dict(event)
            event_type = str(payload.get("type") or "")
            if event_type == "transcript.text.delta":
                delta = str(payload.get("delta") or "")
                if delta:
                    text_parts.append(delta)
                    print(label + " delta: " + delta)
            elif event_type == "transcript.text.segment":
                segments.append(payload)
                speaker = payload.get("speaker", "speaker")
                start = payload.get("start", "?")
                end = payload.get("end", "?")
                text = str(payload.get("text") or "")
                print(f"{label} segment {speaker} {start}-{end}: {text}")
            elif event_type == "transcript.text.done":
                text = str(payload.get("text") or "")
                if text:
                    print(label + " done: " + text)
            else:
                print(label + " event: " + json.dumps(payload, sort_keys=True))

        total_elapsed = time.perf_counter() - started_at
        print(label + " total_latency_sec=" + format(total_elapsed, ".3f"))
        if text_parts:
            print(label + " combined_delta_text=" + "".join(text_parts).strip())
        if segments:
            print(label + " segments_json=" + json.dumps(segments, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manual latency check for OpenAI Audio Transcriptions / diarization."
    )
    parser.add_argument("--audio-file", help="existing wav/mp3/m4a/etc file to transcribe")
    parser.add_argument("--record-seconds", type=float, default=8.0, help="seconds to record when no file is passed")
    parser.add_argument(
        "--rolling-window-seconds",
        type=float,
        default=0.0,
        help="record continuously and upload each N-second window as soon as it closes",
    )
    parser.add_argument("--input-device", help="audio input device id or unique name substring")
    parser.add_argument("--model", default="gpt-4o-transcribe-diarize")
    parser.add_argument("--response-format", default="diarized_json", choices=["json", "text", "diarized_json"])
    parser.add_argument("--chunking-strategy", default="auto")
    parser.add_argument("--language", default="en")
    parser.add_argument("--no-stream", action="store_true", help="wait for the full response instead of streaming events")
    parser.add_argument(
        "--known-speaker",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="optional 2-10s reference clip for diarization; can be repeated up to four times",
    )
    return parser


def record_sample(args: argparse.Namespace) -> Path:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Missing sounddevice. Run with `uv run` so project dependencies are available.") from exc

    device = choose_input_device(args.input_device)
    sample_rate = int(device.default_samplerate)
    output_path = Path(tempfile.gettempdir()) / (
        "uttergraph-dictation-latency-" + str(int(time.time())) + ".wav"
    )
    frames: list[bytes] = []

    def callback(indata: Any, frame_count: int, time_info: Any, status: Any) -> None:
        if status:
            print("input status: " + str(status), file=sys.stderr)
        frames.append(bytes(indata))

    print("Recording " + format(args.record_seconds, ".1f") + "s from " + device.name + "...")
    with sd.RawInputStream(
        samplerate=sample_rate,
        device=device.index,
        channels=1,
        dtype="int16",
        callback=callback,
    ):
        time.sleep(args.record_seconds)

    write_wav(output_path, b"".join(frames), sample_rate)
    return output_path


def record_rolling(args: argparse.Namespace, client: OpenAI, request: dict[str, Any]) -> int:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Missing sounddevice. Run with `uv run` so project dependencies are available.") from exc

    device = choose_input_device(args.input_device)
    sample_rate = int(device.default_samplerate)
    bytes_per_second = sample_rate * 2
    window_seconds = max(1.0, float(args.rolling_window_seconds))
    window_bytes = int(bytes_per_second * window_seconds)
    total_seconds = max(window_seconds, float(args.record_seconds))
    buffer = bytearray()
    buffer_lock = threading.Lock()
    upload_threads: list[threading.Thread] = []
    started_at = time.perf_counter()
    window_index = 0

    def callback(indata: Any, frame_count: int, time_info: Any, status: Any) -> None:
        if status:
            print("input status: " + str(status), file=sys.stderr)
        with buffer_lock:
            buffer.extend(bytes(indata))

    def submit_window(raw_pcm: bytes, captured_at: float) -> None:
        nonlocal window_index
        window_index += 1
        label = "window-" + str(window_index).zfill(3)
        path = Path(tempfile.gettempdir()) / (
            "uttergraph-dictation-" + label + "-" + str(int(time.time())) + ".wav"
        )
        write_wav(path, raw_pcm, sample_rate)
        print(
            label
            + " captured_at_sec="
            + format(captured_at - started_at, ".3f")
            + " path="
            + str(path)
        )
        thread = threading.Thread(
            target=transcribe_file,
            args=(client, path, dict(request), label, captured_at),
            daemon=True,
        )
        upload_threads.append(thread)
        thread.start()

    print(
        "Rolling "
        + format(total_seconds, ".1f")
        + "s from "
        + device.name
        + " in "
        + format(window_seconds, ".1f")
        + "s windows..."
    )
    with sd.RawInputStream(
        samplerate=sample_rate,
        device=device.index,
        channels=1,
        dtype="int16",
        callback=callback,
    ):
        deadline = started_at + total_seconds
        while time.perf_counter() < deadline:
            time.sleep(0.05)
            while True:
                with buffer_lock:
                    if len(buffer) < window_bytes:
                        break
                    raw_pcm = bytes(buffer[:window_bytes])
                    del buffer[:window_bytes]
                submit_window(raw_pcm, time.perf_counter())

    with buffer_lock:
        tail = bytes(buffer)
        buffer.clear()
    if len(tail) >= bytes_per_second:
        submit_window(tail, time.perf_counter())

    for thread in upload_threads:
        thread.join()
    return 0


def write_wav(path: Path, raw_pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(raw_pcm)


def load_known_speakers(values: list[str]) -> tuple[list[str], list[str]]:
    names: list[str] = []
    references: list[str] = []
    for value in values[:4]:
        if "=" not in value:
            raise ValueError("--known-speaker must look like NAME=/path/to/reference.wav")
        name, raw_path = value.split("=", 1)
        path = Path(raw_path).expanduser().resolve()
        mime_type = mimetypes.guess_type(path.name)[0] or "audio/wav"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        names.append(name.strip())
        references.append("data:" + mime_type + ";base64," + encoded)
    return names, references


def event_to_dict(event: Any) -> dict[str, Any]:
    if hasattr(event, "model_dump"):
        return event.model_dump()
    if isinstance(event, dict):
        return event
    return json.loads(json.dumps(event, default=lambda value: getattr(value, "__dict__", str(value))))


def print_response(response: Any) -> None:
    if isinstance(response, str):
        print(response)
        return
    payload = event_to_dict(response)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
