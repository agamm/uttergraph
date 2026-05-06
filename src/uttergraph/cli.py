from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from .audio import AudioRecorder, choose_input_device
from .console import (
    say,
    set_live_ui,
    setup_ask,
    setup_message,
    setup_select,
    show_action_busy,
)
from .dictation import DictationConfig, DictationTranscriber
from .graph import GraphAgent, GraphWorker
from .meeting import MeetingWriter
from .tui import MeetingApp, _is_stop_intent


STOP_PHRASES = {
    "end meeting",
    "end the meeting",
    "stop meeting",
    "stop recording",
    "quit",
    "exit",
    "/end",
    "/stop",
}


DEFAULT_AGENT_MODEL = "gpt-4.1-mini"
DEFAULT_CONSOLIDATE_MODEL = "gpt-4.1"
DEFAULT_DICTATION_MODEL = "gpt-4o-transcribe-diarize"


def _default_meetings_dir() -> Path:
    """Stable default: $XDG_DATA_HOME/uttergraph/meetings, else ~/Documents/Uttergraph/meetings."""
    xdg_home = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_home:
        return Path(xdg_home).expanduser() / "uttergraph" / "meetings"
    documents = Path.home() / "Documents"
    if documents.exists():
        return documents / "Uttergraph" / "meetings"
    return Path.home() / ".uttergraph" / "meetings"


def _load_env_files() -> None:
    """Load .env from CWD, $XDG_CONFIG_HOME/uttergraph, and ~/.config/uttergraph in priority order."""
    candidates = [Path.cwd() / ".env"]
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        candidates.append(Path(xdg_config).expanduser() / "uttergraph" / ".env")
    candidates.append(Path.home() / ".config" / "uttergraph" / ".env")
    for path in candidates:
        if path.is_file():
            load_dotenv(path, override=False)


@dataclass(frozen=True)
class ResumeDecision:
    resume_root: Optional[Path]
    suggested_title: Optional[str] = None


@dataclass
class Services:
    writer: Optional[MeetingWriter] = None
    recorder: Optional[AudioRecorder] = None
    transcriber: Optional[DictationTranscriber] = None
    graph: Optional[GraphWorker] = None
    graph_agent: Optional[GraphAgent] = None
    threads: list[threading.Thread] = field(default_factory=list)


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
    start_parser.add_argument(
        "--meetings-dir",
        default=None,
        help="directory where meeting vaults are created (default: $XDG_DATA_HOME/uttergraph/meetings or ~/Documents/Uttergraph/meetings)",
    )
    start_parser.add_argument("--input-device", help="audio input device id or unique name substring")
    start_parser.add_argument("--new", action="store_true", help="start a new meeting instead of resuming a paused one")
    start_parser.add_argument("--no-obsidian", action="store_true", help="do not try to open Obsidian")
    start_parser.add_argument(
        "--no-register-obsidian-vault",
        action="store_true",
        help="don't add this meeting to ~/Library/Application Support/obsidian/obsidian.json (the URI switch to the new vault will likely fail without registration)",
    )
    start_parser.add_argument("--chunk-ms", type=int, default=None, help=argparse.SUPPRESS)
    start_parser.add_argument("--language", default=None, help=argparse.SUPPRESS)
    start_parser.add_argument("--dictation-model", default=None, help=argparse.SUPPRESS)
    return parser


def start(args: argparse.Namespace) -> int:
    _load_env_files()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        say(
            "OPENAI_API_KEY is required.\n"
            "Set it in one of:\n"
            "  - .env in your current directory\n"
            "  - $XDG_CONFIG_HOME/uttergraph/.env\n"
            "  - ~/.config/uttergraph/.env\n"
            "  - process environment\n"
        )
        return 2
    if not _validate_openai_key(api_key):
        return 2

    raw_dir = args.meetings_dir or os.environ.get("UTTERGRAPH_MEETINGS_DIR")
    if raw_dir:
        meetings_dir = Path(raw_dir).expanduser().resolve()
    else:
        meetings_dir = _default_meetings_dir().resolve()
    _print_startup_banner(meetings_dir)
    try:
        writer, device = _setup(args, meetings_dir)
    except KeyboardInterrupt:
        say("Cancelled.")
        return 130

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

    services = Services(writer=writer)
    services.graph_agent = GraphAgent(
        writer,
        api_key=api_key,
        model=os.environ.get("UTTERGRAPH_AGENT_MODEL", DEFAULT_AGENT_MODEL),
        consolidate_model=os.environ.get("UTTERGRAPH_CONSOLIDATE_MODEL", DEFAULT_CONSOLIDATE_MODEL),
    )
    services.graph = GraphWorker(services.graph_agent)
    services.recorder = AudioRecorder(writer=writer, device=device, chunk_ms=_chunk_ms(args))
    services.transcriber = DictationTranscriber(
        incoming_chunks=services.recorder.transcription_queue,
        queue_log=services.recorder.queue_log,
        writer=writer,
        graph=services.graph,
        config=DictationConfig(
            api_key=api_key,
            model=args.dictation_model or os.environ.get("UTTERGRAPH_DICTATION_MODEL", DEFAULT_DICTATION_MODEL),
            language=args.language or os.environ.get("UTTERGRAPH_LANGUAGE", "en"),
        ),
    )

    def handle_submit(line: str) -> None:
        evidence = writer.write_manual_note(line)
        if _is_stop_intent(line, STOP_PHRASES):
            return
        services.graph.process_manual_note(line, evidence)  # type: ignore[union-attr]

    def on_ready(app: MeetingApp) -> None:
        app.set_device(device.name)
        app.set_state("recording")
        services.recorder.start()  # type: ignore[union-attr]
        services.graph.start()  # type: ignore[union-attr]
        app.set_graph_queue(services.graph.pending_count())  # type: ignore[union-attr]
        services.transcriber.start()  # type: ignore[union-attr]
        if not args.no_obsidian:
            thread = threading.Thread(
                target=writer.try_open_obsidian,
                name="uttergraph-obsidian-launcher",
                daemon=True,
                kwargs={"register_vault": not args.no_register_obsidian_vault},
            )
            thread.start()
            services.threads.append(thread)

    ui = MeetingApp(
        title=writer.title,
        root=writer.root,
        stop_phrases=STOP_PHRASES,
        on_submit=handle_submit,
        on_ready=on_ready,
    )

    set_live_ui(ui)
    try:
        ui.run()
    finally:
        set_live_ui(None)

    return _shutdown(ui, services, args)


def _setup(args: argparse.Namespace, meetings_dir: Path) -> tuple[MeetingWriter, "object"]:
    resume_root: Optional[Path] = None
    suggested_title: Optional[str] = None
    latest_root = None if args.new else MeetingWriter.find_latest_resumable(meetings_dir)
    if latest_root is not None:
        decision = _choose_resume_or_new(latest_root, prompt=setup_ask, selector=setup_select)
        resume_root = decision.resume_root
        suggested_title = decision.suggested_title

    if resume_root is not None:
        writer = MeetingWriter.resume(resume_root)
        setup_message(f"Resuming meeting: {writer.title}\n{writer.root}", title="Meeting")
    else:
        title = (
            args.title
            or suggested_title
            or setup_ask(
                "Meeting title/client",
                default="Untitled Meeting",
                title="Meeting",
                detail="Create a local Obsidian vault for this meeting.",
            ).strip()
            or "Untitled Meeting"
        )
        context = args.context if args.context is not None else setup_ask(
            "Background context (optional)",
            default="",
            title="Meeting Context",
            detail="Add any context the agent should know before transcription starts.",
        ).strip()
        writer = MeetingWriter.create(meetings_dir=meetings_dir, title=title, context=context)
        setup_message(f"Started meeting: {writer.title}\n{writer.root}", title="Meeting")

    device = choose_input_device(args.input_device, prompt=setup_ask, selector=setup_select)
    setup_message(f"Using audio input: {device.name}", title="Audio Input")
    return writer, device


def _shutdown(ui: MeetingApp, services: Services, args: argparse.Namespace) -> int:
    writer = services.writer
    assert writer is not None
    stop_reason = ui.exit_reason or "paused"
    say("Stopping local recorder...")
    if services.recorder is not None:
        services.recorder.stop()

    drain_dictation = stop_reason == "stopped"
    if drain_dictation:
        say("Finishing dictation transcription...")
    else:
        say("Pausing dictation; queued audio will resume next time...")
    dictation_finished = (
        services.transcriber.stop(timeout=120.0 if drain_dictation else 1.0, drain=drain_dictation)
        if services.transcriber is not None
        else True
    )
    pending_audio = services.recorder.queue_log.pending_chunks() if services.recorder else []
    if not dictation_finished or pending_audio:
        say("Dictation still has pending audio; it will retry when you resume.")

    can_finish = stop_reason == "stopped" and dictation_finished and not pending_audio
    say("Finishing queued graph updates...")
    graph_finished = (
        services.graph.stop(timeout=300.0 if can_finish else 3.0)
        if services.graph is not None
        else True
    )
    pending_graph = services.graph.pending_count() if services.graph else 0
    can_finish = can_finish and graph_finished

    summary: Optional[str] = None
    if can_finish and services.graph_agent is not None:
        say("Writing meeting summary...")
        try:
            show_action_busy("Writing meeting summary...")
            summary = services.graph_agent.summarize_meeting()
        except Exception as exc:
            writer.append_event({"type": "summary.error", "error": str(exc)})
        finally:
            show_action_busy(None)
    elif stop_reason == "stopped":
        say("Meeting has pending transcription or graph work; saved as paused for resume.")
        writer.append_event(
            {
                "type": "meeting.stop_deferred",
                "pending_audio_chunks": len(pending_audio),
                "pending_graph_tasks": pending_graph,
                "dictation_finished": dictation_finished,
                "graph_finished": graph_finished,
            }
        )

    if summary:
        say("Summary written to summary.md.")

    if can_finish:
        writer.finish()
    else:
        writer.pause()
    say(f"Saved meeting: {writer.root}")
    return 0


def _validate_openai_key(api_key: str) -> bool:
    """Quick sanity check on the key. Always returns True so offline starts still record.

    Distinguishes auth failures (printed prominently) from network failures (soft warning).
    Recording is the source of truth — we never block capture on a network probe.
    """
    if os.environ.get("UTTERGRAPH_SKIP_KEY_CHECK", "").strip():
        return True
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        client.with_options(timeout=5.0).models.list()
    except Exception as exc:
        message = str(exc).lower()
        if "401" in message or "invalid api key" in message or "incorrect api key" in message:
            say(
                "OpenAI rejected the API key (401). Recording will still start, but transcription "
                "and graph extraction will fail until the key is fixed.\n"
                "Set UTTERGRAPH_SKIP_KEY_CHECK=1 to suppress this check next time."
            )
        else:
            say(
                f"OpenAI key probe failed (likely offline): {exc}. Recording will start; "
                "transcription will queue locally and resume when connectivity returns."
            )
    return True


def _print_startup_banner(meetings_dir: Path) -> None:
    """One-time heads-up about what gets sent off-machine and roughly what it costs."""
    if os.environ.get("UTTERGRAPH_QUIET", "").strip():
        return
    say(
        "uttergraph: live local recorder + OpenAI transcription + agent graph editor.\n"
        "Audio chunks and meeting prompts are sent to the OpenAI API. Local files stay on disk.\n"
        "Expect roughly $1-5 per hour at default models; tune via UTTERGRAPH_AGENT_MODEL etc.\n"
        f"Meetings dir: {meetings_dir}\n"
    )


def _chunk_ms(args: argparse.Namespace) -> int:
    raw_value = args.chunk_ms or os.environ.get("UTTERGRAPH_CHUNK_MS", "5000")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 5000
    return max(1000, value)


def _choose_resume_or_new(
    latest_root: Path,
    prompt=None,
    selector=None,
) -> ResumeDecision:  # type: ignore[no-untyped-def]
    latest_title = latest_root.name
    state_path = latest_root / ".uttergraph" / "state.json"
    if state_path.exists():
        try:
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
