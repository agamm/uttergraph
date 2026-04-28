from __future__ import annotations

import argparse
import os
import signal
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .audio import AudioRecorder, choose_input_device
from .console import LiveTerminal, SetupTerminal, say, set_live_ui, show_action_busy
from .graph import GraphAgent, GraphWorker
from .meeting import MeetingWriter
from .realtime import RealtimeConfig, RealtimeTranscriber


STOP_PHRASES = {
    "end meeting",
    "end the meeting",
    "stop meeting",
    "stop recording",
    "quit",
    "exit",
}


@dataclass(frozen=True)
class ResumeDecision:
    resume_root: Optional[Path]
    suggested_title: Optional[str] = None


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "start":
        return start(args)
    parser.print_help()
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uttergraph")
    subparsers = parser.add_subparsers(dest="command")

    start_parser = subparsers.add_parser("start", help="start a live meeting capture")
    start_parser.add_argument("--title", help="meeting title/client")
    start_parser.add_argument("--context", help="optional background context")
    start_parser.add_argument("--meetings-dir", default="meetings", help="directory where meeting vaults are created")
    start_parser.add_argument("--input-device", help="audio input device id or unique name substring")
    start_parser.add_argument("--new", action="store_true", help="start a new meeting instead of resuming a paused one")
    start_parser.add_argument("--no-obsidian", action="store_true", help="do not try to open Obsidian")
    start_parser.add_argument("--chunk-ms", type=int, default=None, help=argparse.SUPPRESS)
    start_parser.add_argument("--stream-commit-ms", type=int, default=None, help=argparse.SUPPRESS)
    start_parser.add_argument("--language", default=None, help=argparse.SUPPRESS)
    start_parser.add_argument(
        "--realtime-model",
        default=None,
        help=argparse.SUPPRESS,
    )
    start_parser.add_argument(
        "--transcription-model",
        default=None,
        help=argparse.SUPPRESS,
    )
    start_parser.add_argument(
        "--realtime-url",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def start(args: argparse.Namespace) -> int:
    load_dotenv(Path.cwd() / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        say("OPENAI_API_KEY is required. Add it to .env or export it before starting.")
        return 2

    setup = SetupTerminal()
    setup.start()
    meetings_dir = Path(args.meetings_dir).expanduser().resolve()
    try:
        resume_root = None
        suggested_title = None
        latest_root = None if args.new else MeetingWriter.find_latest_resumable(meetings_dir)
        if latest_root is not None:
            decision = _choose_resume_or_new(latest_root, prompt=setup.ask, selector=setup.select)
            resume_root = decision.resume_root
            suggested_title = decision.suggested_title
        if resume_root is not None:
            writer = MeetingWriter.resume(resume_root)
            title = writer.title
            context = writer.context
            setup.message("Resuming meeting: " + title + "\n" + str(writer.root), title="Meeting")
        else:
            default_title = suggested_title or "Untitled Meeting"
            title = args.title or setup.ask(
                "Meeting title/client",
                default=default_title,
                title="Meeting",
                detail="Create a local Obsidian vault for this meeting.",
            ).strip() or "Untitled Meeting"
            context = args.context
            if context is None:
                context = setup.ask(
                    "Background context (optional)",
                    default="",
                    title="Meeting Context",
                    detail="Add any context the agent should know before transcription starts.",
                ).strip()
            writer = MeetingWriter.create(meetings_dir=meetings_dir, title=title, context=context)
            setup.message("Started meeting: " + title + "\n" + str(writer.root), title="Meeting")

        device = choose_input_device(args.input_device, prompt=setup.ask)
        setup.message("Using audio input: " + device.name, title="Audio Input")
    except BaseException:
        setup.stop()
        raise
    setup.stop()
    say("Meeting directory: " + str(writer.root))
    say("Using audio input: " + device.name)
    writer.append_event(
        {
            "type": "audio.input_selected",
            "device_index": device.index,
            "device_name": device.name,
            "sample_rate": device.default_samplerate,
        }
    )

    graph_agent = GraphAgent(
        writer,
        api_key=api_key,
        model=os.environ.get("UTTERGRAPH_AGENT_MODEL", "gpt-5.5"),
    )
    graph = GraphWorker(graph_agent)
    recorder = AudioRecorder(writer=writer, device=device, chunk_ms=_chunk_ms(args))
    config = RealtimeConfig(
        api_key=api_key,
        realtime_model=args.realtime_model or os.environ.get("UTTERGRAPH_REALTIME_MODEL", "gpt-realtime"),
        transcription_model=args.transcription_model
        or os.environ.get("UTTERGRAPH_TRANSCRIPTION_MODEL", "gpt-4o-transcribe"),
        language=args.language or os.environ.get("UTTERGRAPH_LANGUAGE", "en"),
        prompt=_transcription_prompt(context),
        realtime_url=args.realtime_url or os.environ.get("UTTERGRAPH_REALTIME_URL", ""),
        rotate_after_seconds=_rotate_after_seconds(),
        stream_commit_ms=_stream_commit_ms(args),
        noise_reduction=os.environ.get("UTTERGRAPH_NOISE_REDUCTION", "far_field"),
        vad_threshold=_vad_threshold(),
        vad_silence_duration_ms=_vad_silence_duration_ms(),
        min_transcript_logprob=_min_transcript_logprob(),
    )
    transcriber = RealtimeTranscriber(
        incoming_chunks=recorder.transcription_queue,
        queue_log=recorder.queue_log,
        writer=writer,
        graph=graph,
        config=config,
    )
    ui = LiveTerminal(title=title, root=writer.root)

    original_sigint = signal.getsignal(signal.SIGINT)
    stop_reason = "paused"
    cleaning_up = False

    def handle_sigint(signum, frame):  # type: ignore[no-untyped-def]
        nonlocal stop_reason
        stop_reason = "paused"
        if cleaning_up:
            say("")
            say("Still saving meeting; finishing cleanup...")
            return
        say("")
        say("Pausing after Ctrl+C...")
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        recorder.start()
        graph.start()
        ui.start()
        set_live_ui(ui if ui.active else None)
        transcriber.start()
        if not args.no_obsidian:
            writer.try_open_obsidian()

        say("Recording. Natural-language notes are saved to notes.md.")
        while True:
            try:
                line = ui.read_line().strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                stop_reason = "paused"
                break
            if not line:
                continue
            evidence = writer.write_manual_note(line)
            if line.lower() in STOP_PHRASES:
                stop_reason = "stopped"
                break
            graph.process_manual_note(line, evidence)
    except KeyboardInterrupt:
        stop_reason = "paused"
    finally:
        cleaning_up = True
        signal.signal(signal.SIGINT, handle_sigint)
        say("Stopping local recorder...")
        recorder.stop()
        say("Flushing realtime transcription...")
        transcriber.stop()
        say("Finishing queued graph updates...")
        graph_finished = graph.stop()
        if graph_finished:
            say("Writing meeting summary...")
            try:
                show_action_busy("Writing meeting summary...")
                summary = graph_agent.summarize_meeting()
            except Exception as exc:
                writer.append_event({"type": "summary.error", "error": str(exc)})
                summary = None
            finally:
                show_action_busy(None)
        else:
            say("Skipped summary because graph updates are still running.")
            writer.append_event({"type": "summary.skipped_graph_pending"})
            summary = None
        if summary:
            ui.show_summary(summary)
            say("Summary written to summary.md.")
        if stop_reason == "stopped":
            writer.finish()
            ui.set_status("stopped")
        else:
            writer.pause()
            ui.set_status("paused")
        set_live_ui(None)
        ui.stop()
        signal.signal(signal.SIGINT, original_sigint)
        say("Saved meeting: " + str(writer.root))

    return 0


def _chunk_ms(args: argparse.Namespace) -> int:
    raw_value = args.chunk_ms or os.environ.get("UTTERGRAPH_CHUNK_MS", "500")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 250
    return max(50, value)


def _transcription_prompt(context: str) -> str:
    prompt = (
        "Live physical meeting transcription. Transcribe only clear spoken words from the meeting. "
        "If the audio is silence, background noise, music, or unrelated distant speech, do not invent text. "
        "Preserve names, project names, and technical terms when they are clear."
    )
    clean_context = context.strip()
    if clean_context:
        prompt += "\nMeeting context: " + clean_context
    return prompt


def _choose_resume_or_new(
    latest_root: Path,
    prompt=None,
    selector=None,
) -> ResumeDecision:  # type: ignore[no-untyped-def]
    latest_title = latest_root.name
    state_path = latest_root / ".uttergraph" / "state.json"
    if state_path.exists():
        try:
            import json

            state = json.loads(state_path.read_text(encoding="utf-8"))
            latest_title = str(state.get("title") or latest_title)
        except (OSError, ValueError):
            pass

    detail = "Found paused meeting: " + latest_title + "\n" + str(latest_root)
    if prompt is None:
        say("Found paused meeting: " + latest_title)
        say("Meeting directory: " + str(latest_root))
    choices = [
        ("1", "Resume paused meeting", "Continue writing into this vault."),
        ("2", "Delete and start new", "Remove this vault and reuse its meeting title."),
        ("3", "Start new meeting", "Keep this paused vault on disk."),
    ]
    while True:
        if selector is not None:
            choice = selector(
                "Choose meeting action",
                options=choices,
                default="1",
                title="Resume Meeting",
                detail=detail,
            ).strip().lower()
        elif prompt is None:
            choice = input("Choose [1 resume, 2 delete, 3 start new]: ").strip().lower()
        else:
            choice = prompt(
                "Choose meeting action",
                default="1",
                title="Resume Meeting",
                detail=detail,
                options=[f"{value}: {label} - {description}" for value, label, description in choices],
            ).strip().lower()
        if choice in {"", "1", "r", "resume", "y", "yes"}:
            return ResumeDecision(latest_root)
        if choice in {"2", "d", "delete"}:
            shutil.rmtree(latest_root)
            return ResumeDecision(None, suggested_title=latest_title)
        if choice in {"3", "n", "new", "no", "start new"}:
            return ResumeDecision(None)
        if prompt is None:
            say("Please enter 1, 2, or 3.")
        else:
            detail = "Please enter 1, 2, or 3.\nFound paused meeting: " + latest_title + "\n" + str(latest_root)


def _rotate_after_seconds() -> int:
    raw_value = os.environ.get("UTTERGRAPH_REALTIME_ROTATE_SECONDS", "3000")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 3000
    return max(600, value)


def _stream_commit_ms(args: argparse.Namespace) -> int:
    raw_value = args.stream_commit_ms
    if raw_value is None:
        raw_value = os.environ.get("UTTERGRAPH_REALTIME_COMMIT_MS", "0")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 0
    if value <= 0:
        return 0
    return max(500, value)


def _vad_threshold() -> float:
    raw_value = os.environ.get("UTTERGRAPH_VAD_THRESHOLD", "0.65")
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return 0.65
    return min(max(value, 0.0), 1.0)


def _vad_silence_duration_ms() -> int:
    raw_value = os.environ.get("UTTERGRAPH_VAD_SILENCE_MS", "500")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 500
    return max(200, value)


def _min_transcript_logprob() -> float:
    raw_value = os.environ.get("UTTERGRAPH_MIN_TRANSCRIPT_LOGPROB", "-2.0")
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return -2.0
