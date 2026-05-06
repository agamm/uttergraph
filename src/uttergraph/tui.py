"""Textual TUI for `uttergraph start`.

The main thread runs `MeetingApp.run()`. Worker threads (audio recorder,
dictation transcriber, graph worker) call into the app via the helpers in
`uttergraph.console`, which marshal calls onto the Textual event loop using
`call_from_thread`.

Setup-phase prompts (`prompt_text`, `prompt_select`) are small one-shot
Textual apps that take over the screen briefly and return the chosen value.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Input, OptionList, Static
from textual.widgets.option_list import Option


_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _spinner_frame() -> str:
    return _SPINNER_FRAMES[int(time.monotonic() * 12) % len(_SPINNER_FRAMES)]


def _format_token_count(value: int) -> str:
    if value < 1000:
        return str(value)
    return f"{value / 1000:.1f}k"


def _format_tokens(tokens: Dict[str, int]) -> str:
    input_tokens = tokens.get("input")
    output_tokens = tokens.get("output")
    if input_tokens is not None and output_tokens is not None:
        return f"in {_format_token_count(input_tokens)} / out {_format_token_count(output_tokens)} tok"
    total = tokens.get("total")
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    if total is not None:
        return f"{_format_token_count(total)} tok"
    return ""


def _sliding_window(value: str, limit: int = 320) -> str:
    clean = " ".join(value.split())
    if len(clean) <= limit:
        return clean
    return "..." + clean[-limit:].lstrip()


def _join(left: str, right: str) -> str:
    if not left:
        return right.strip()
    if not right:
        return left.rstrip()
    right = right.strip()
    if right.startswith((".", ",", "?", "!", ";", ":", "'", "\"", ")", "]")):
        return left.rstrip() + right
    return left.rstrip() + " " + right


def _append_partial(current: str, delta: str) -> str:
    if not current:
        return delta.strip()
    if not delta:
        return current
    if delta.startswith((" ", ".", ",", "?", "!", ";", ":", "'", "\"", ")", "]")):
        return current + delta
    if current.endswith((" ", "(", "[")):
        return current + delta
    return current + " " + delta.strip()


class StatusLine(Static):
    """One-line strip showing recording state, elapsed time, queue, device."""


class LivePanel(Static):
    """Rolling transcript plus partial delta."""


class UpdatesPanel(Static):
    """Recent graph entity creations/updates."""


class PipelinePanel(Static):
    """Spinner + busy caption + transient status events + queue."""


class MeetingApp(App):
    """Live recording UI."""

    CSS = """
    Screen { layout: vertical; }

    #status_line {
        height: 1;
        padding: 0 1;
        background: $surface;
        color: $text;
    }

    #live_panel {
        height: 5;
        margin: 1 1 0 1;
        padding: 0 1;
        border: round $accent;
        background: $surface;
    }

    #body {
        height: 1fr;
        margin: 1 1 0 1;
    }

    #updates_panel {
        width: 2fr;
        margin-right: 1;
        padding: 0 1;
        border: round $success;
        background: $surface;
    }

    #pipeline_panel {
        width: 1fr;
        padding: 0 1;
        border: round $warning;
        background: $surface;
    }

    #summary_panel {
        height: auto;
        margin: 0 1;
        padding: 0 1;
        border: round $secondary;
        background: $surface;
        display: none;
    }

    Input {
        margin: 1 1 0 1;
        border: round $primary;
    }

    Footer {
        height: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "pause", "Pause", show=True, priority=True),
    ]

    def __init__(
        self,
        *,
        title: str,
        root: Path,
        stop_phrases: Iterable[str],
        on_submit: Callable[[str], None],
        on_ready: Callable[["MeetingApp"], None],
    ) -> None:
        super().__init__()
        self.meeting_title = title
        self.meeting_root = root
        self._stop_phrases = {phrase.lower() for phrase in stop_phrases}
        self._on_submit = on_submit
        self._on_ready = on_ready

        # State
        self._state_label = "starting"
        self._device_name = ""
        self._graph_queue_pending = 0
        self._started_at = time.monotonic()
        self._partial = ""
        self._completed_live = ""
        self._live_placeholder = "listening..."
        self._actions: deque[str] = deque(maxlen=4)
        self._status_events: deque[str] = deque(maxlen=3)
        self._busy_caption: Optional[str] = None
        self._busy_started_at: Optional[float] = None
        self._busy_snippet: Optional[str] = None
        self._busy_tokens: Optional[Dict[str, int]] = None
        self._summary_text: str = ""
        self._exit_reason: Optional[str] = None

    # ─── compose ────────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        yield StatusLine(id="status_line")
        yield LivePanel(id="live_panel")
        yield Horizontal(
            UpdatesPanel(id="updates_panel"),
            PipelinePanel(id="pipeline_panel"),
            id="body",
        )
        yield Static(id="summary_panel")
        yield Input(
            placeholder="Manual note · type 'stop recording' to finish",
            id="note_input",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Uttergraph"
        self.sub_title = self.meeting_title
        self._render_status()
        self._render_live()
        self._render_updates()
        self._render_pipeline()
        self.set_interval(0.2, self._tick)
        self.query_one(Input).focus()
        self._on_ready(self)

    # ─── rendering ──────────────────────────────────────────────────────────
    def _tick(self) -> None:
        # Re-render status line for elapsed time and pipeline for spinner
        self._render_status()
        if self._busy_caption:
            self._render_pipeline()

    def _render_status(self) -> None:
        elapsed = int(time.monotonic() - self._started_at)
        mins, secs = divmod(elapsed, 60)
        text = Text()
        text.append(_state_dot(self._state_label) + " ", style=_state_style(self._state_label))
        text.append(self._state_label, style=_state_style(self._state_label))
        text.append(f"  {mins:02d}:{secs:02d}", style="bold white")
        if self._device_name:
            text.append("  · ", style="dim")
            text.append(self._device_name, style="white")
        if self._graph_queue_pending:
            text.append("  · ", style="dim")
            unit = "update" if self._graph_queue_pending == 1 else "updates"
            text.append(f"queue: {self._graph_queue_pending} {unit}", style="bold yellow")
        text.append("  · ", style="dim")
        text.append(str(self.meeting_root), style="dim")
        widget = self.query_one("#status_line", Static)
        widget.update(text)

    def _render_live(self) -> None:
        widget = self.query_one("#live_panel", Static)
        live = _join(self._completed_live, self._partial)
        body = Text()
        body.append("Live  ", style="bold cyan")
        if live:
            body.append(_sliding_window(live), style="bold yellow" if self._partial else "white")
        else:
            body.append(self._live_placeholder, style="dim")
        body.append("\n")
        body.append("audio saved locally", style="dim")
        widget.update(body)

    def _render_updates(self) -> None:
        widget = self.query_one("#updates_panel", Static)
        text = Text()
        text.append("Recent updates", style="bold green")
        text.append("\n")
        if not self._actions:
            text.append("(no graph updates yet)", style="dim")
        else:
            for index, action in enumerate(self._actions):
                if index:
                    text.append("\n")
                text.append("• ", style="green")
                text.append(action, style="white")
        widget.update(text)

    def _render_pipeline(self) -> None:
        widget = self.query_one("#pipeline_panel", Static)
        text = Text()
        text.append("Pipeline", style="bold yellow")
        lines = 0
        if self._busy_caption:
            text.append("\n")
            text.append(_spinner_frame() + " ", style="bold yellow")
            text.append(self._busy_caption, style="yellow")
            if self._busy_started_at is not None:
                elapsed = int(time.monotonic() - self._busy_started_at)
                if elapsed >= 1:
                    text.append(f"  {elapsed}s", style="dim")
            if self._busy_tokens:
                formatted = _format_tokens(self._busy_tokens)
                if formatted:
                    text.append(f"  · {formatted}", style="dim")
            lines += 1
            if self._busy_snippet:
                text.append("\n  └ ", style="dim")
                text.append(_sliding_window(self._busy_snippet, limit=160), style="dim cyan")
                lines += 1
        if self._graph_queue_pending:
            text.append("\n")
            unit = "update" if self._graph_queue_pending == 1 else "updates"
            text.append(f"queued: {self._graph_queue_pending} {unit}", style="bold yellow")
            lines += 1
        for event in self._status_events:
            text.append("\n")
            text.append("• ", style="blue")
            text.append(event, style="dim")
            lines += 1
        if lines == 0:
            text.append("\n")
            text.append("idle", style="dim")
        widget.update(text)

    def _render_summary(self) -> None:
        widget = self.query_one("#summary_panel", Static)
        if not self._summary_text:
            widget.styles.display = "none"
            return
        widget.styles.display = "block"
        widget.update(Markdown(self._summary_text))

    # ─── input ──────────────────────────────────────────────────────────────
    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        event.input.value = ""
        if not line:
            return
        if _is_stop_intent(line, self._stop_phrases):
            self._exit_reason = "stopped"
            try:
                self._on_submit(line)
            finally:
                self.exit("stopped")
            return
        self._on_submit(line)

    def action_pause(self) -> None:
        self._exit_reason = "paused"
        self.exit("paused")

    @property
    def exit_reason(self) -> str:
        return self._exit_reason or "paused"

    # ─── worker-thread API (call via call_from_thread) ──────────────────────
    def set_state(self, status: str) -> None:
        self._state_label = status
        self._render_status()

    def set_device(self, device: str) -> None:
        self._device_name = device
        self._render_status()

    def set_partial(self, delta: str) -> None:
        if not delta:
            return
        self._live_placeholder = "listening..."
        self._partial = _append_partial(self._partial, delta)
        self._render_live()

    def set_transcript(self, text: str) -> None:
        self._live_placeholder = "listening..."
        if text:
            self._completed_live = _sliding_window(_join(self._completed_live, text), limit=1200)
        self._partial = ""
        self._render_live()

    def show_silent(self) -> None:
        self._partial = ""
        self._completed_live = ""
        self._live_placeholder = "silent"
        self._render_live()

    def add_action(self, value: str) -> None:
        if value:
            self._actions.append(value)
            self._render_updates()

    def add_status_event(self, value: str) -> None:
        if value and (not self._status_events or self._status_events[-1] != value):
            self._status_events.append(value)
            self._render_pipeline()

    def set_busy(self, caption: Optional[str], snippet: Optional[str] = None) -> None:
        if caption:
            if caption != self._busy_caption:
                self._busy_started_at = time.monotonic()
                self._busy_tokens = None
            self._busy_caption = caption
            cleaned = (snippet or "").strip()
            self._busy_snippet = cleaned or None
        else:
            self._busy_caption = None
            self._busy_started_at = None
            self._busy_snippet = None
            self._busy_tokens = None
        self._render_pipeline()

    def set_busy_tokens(self, tokens: Optional[Dict[str, int]]) -> None:
        if not self._busy_caption:
            return
        self._busy_tokens = tokens or None
        self._render_pipeline()

    def set_graph_queue(self, pending: int) -> None:
        self._graph_queue_pending = max(0, pending)
        self._render_status()
        self._render_pipeline()

    def show_summary(self, markdown: str) -> None:
        self._summary_text = markdown.strip()
        self._render_summary()


def _state_dot(state: str) -> str:
    if "paused" in state.lower() or "stopped" in state.lower():
        return "■"
    return "●"


def _state_style(state: str) -> str:
    lowered = state.lower()
    if "online" in lowered or "recording" in lowered:
        return "bold green"
    if "offline" in lowered or "behind" in lowered:
        return "bold yellow"
    if "paused" in lowered or "stopped" in lowered:
        return "bold blue"
    return "white"


# ─── Setup prompts ──────────────────────────────────────────────────────────


class _SelectPromptApp(App[str]):
    """Single-question selector: arrow keys to navigate, Enter to choose."""

    CSS = """
    Screen { align: center middle; }
    #card {
        width: 80%;
        max-width: 90;
        height: auto;
        border: round $primary;
        padding: 1 2;
        background: $surface;
    }
    #title { text-style: bold; color: $primary; }
    #detail { color: $text-muted; padding-bottom: 1; }
    #prompt { text-style: bold; color: $accent; padding-bottom: 1; }
    OptionList { height: auto; max-height: 16; border: none; background: $surface; }
    #hint { color: $text-muted; padding-top: 1; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=True, priority=True),
    ]

    def __init__(
        self,
        *,
        prompt: str,
        options: List[Tuple[str, str, str]],
        title: str,
        detail: str,
        default: str,
    ) -> None:
        super().__init__()
        self._prompt = prompt
        self._options = options
        self._title = title or "Setup"
        self._detail = detail
        self._default = default

    def compose(self) -> ComposeResult:
        option_widgets: list[Option] = []
        for value, label, description in self._options:
            text = Text()
            text.append(f"{value}.  ", style="dim")
            text.append(label, style="bold white")
            if description:
                text.append("\n     ", style="")
                text.append(description, style="dim")
            option_widgets.append(Option(text, id=value))
        option_list = OptionList(*option_widgets, id="options")

        with Vertical(id="card"):
            yield Static(self._title, id="title")
            if self._detail:
                yield Static(self._detail, id="detail")
            yield Static(self._prompt, id="prompt")
            yield option_list
            yield Static("↑/↓ navigate · Enter selects · Esc cancels · number keys jump", id="hint")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Uttergraph"
        option_list = self.query_one(OptionList)
        default_index = 0
        for index, (value, _, _) in enumerate(self._options):
            if value == self._default:
                default_index = index
                break
        option_list.highlighted = default_index
        option_list.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id is not None:
            self.exit(event.option.id)

    async def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        # Number-key shortcuts: jump and select
        for value, _, _ in self._options:
            if event.key == value:
                self.exit(value)
                event.stop()
                return

    def action_cancel(self) -> None:
        self.exit(self._default or (self._options[0][0] if self._options else ""))


class _TextPromptApp(App[str]):
    """Single-question text input."""

    CSS = """
    Screen { align: center middle; }
    #card {
        width: 80%;
        max-width: 100;
        height: auto;
        border: round $primary;
        padding: 1 2;
        background: $surface;
    }
    #title { text-style: bold; color: $primary; }
    #detail { color: $text-muted; padding-bottom: 1; }
    #prompt { text-style: bold; color: $accent; padding-bottom: 1; }
    #options { color: $text-muted; padding-bottom: 1; }
    Input { border: round $accent; }
    #hint { color: $text-muted; padding-top: 1; }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=True, priority=True),
    ]

    def __init__(
        self,
        *,
        prompt: str,
        default: str,
        title: str,
        detail: str,
        options: Optional[List[str]],
    ) -> None:
        super().__init__()
        self._prompt = prompt
        self._default = default
        self._title = title or "Setup"
        self._detail = detail
        self._options = options or []

    def compose(self) -> ComposeResult:
        from textual.containers import Vertical

        placeholder = self._default or "Enter to accept default"
        with Vertical(id="card"):
            yield Static(self._title, id="title")
            if self._detail:
                yield Static(self._detail, id="detail")
            yield Static(self._prompt, id="prompt")
            if self._options:
                yield Static("\n".join("• " + option for option in self._options), id="options")
            yield Input(value=self._default, placeholder=placeholder, id="answer")
            yield Static("Enter accepts · Esc cancels (uses default)", id="hint")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "Uttergraph"
        widget = self.query_one(Input)
        widget.focus()
        widget.action_end()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.exit(event.value.strip() or self._default)

    def action_cancel(self) -> None:
        self.exit(self._default)


def prompt_select(
    prompt: str,
    options: List[Tuple[str, str, str]],
    default: str = "",
    title: str = "",
    detail: str = "",
) -> str:
    """Run a Textual selector. Falls back to plain input if not a TTY."""
    if not options:
        return default
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _fallback_select(prompt, options, default, detail)
    app = _SelectPromptApp(
        prompt=prompt,
        options=options,
        title=title,
        detail=detail,
        default=default,
    )
    result = app.run()
    return result or default or options[0][0]


def prompt_text(
    prompt: str,
    default: str = "",
    title: str = "",
    detail: str = "",
    options: Optional[List[str]] = None,
) -> str:
    """Run a Textual text-input. Falls back to plain input if not a TTY."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _fallback_ask(prompt, default, detail, options)
    app = _TextPromptApp(
        prompt=prompt,
        default=default,
        title=title,
        detail=detail,
        options=options,
    )
    result = app.run()
    return (result or default).strip()


def _fallback_select(
    prompt: str,
    options: List[Tuple[str, str, str]],
    default: str,
    detail: str,
) -> str:
    if detail:
        print(detail, flush=True)
    print(prompt + ":", flush=True)
    for value, label, description in options:
        suffix = " - " + description if description else ""
        print(f"  {value}: {label}{suffix}", flush=True)
    fallback = default or options[0][0]
    try:
        value = input(f"Choose [{fallback}]: ").strip()
    except EOFError:
        return fallback
    return value or fallback


def _is_stop_intent(line: str, exact_phrases: set[str]) -> bool:
    """Match exact stop phrases plus /end-style slash commands.

    Slash commands match as line prefixes followed by end-of-string or whitespace, so
    "/end this meeting" or "/stop please" both end recording, while "the API will exit
    cleanly" does not.
    """
    lowered = line.lower().strip()
    if lowered in exact_phrases:
        return True
    for cmd in ("/end", "/stop"):
        if lowered == cmd or lowered.startswith(cmd + " "):
            return True
    return False


def _fallback_ask(
    prompt: str,
    default: str,
    detail: str,
    options: Optional[List[str]],
) -> str:
    if detail:
        print(detail, flush=True)
    if options:
        for option in options:
            print("  " + option, flush=True)
    suffix = " [" + default + "]" if default else ""
    try:
        value = input(prompt + suffix + ": ").strip()
    except EOFError:
        return default
    return value or default
