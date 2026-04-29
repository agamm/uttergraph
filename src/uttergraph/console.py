import os
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from typing import Optional

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


_PRINT_LOCK = threading.Lock()
_ACTIVE_UI: Optional["LiveTerminal"] = None


def set_live_ui(ui: Optional["LiveTerminal"]) -> None:
    global _ACTIVE_UI
    _ACTIVE_UI = ui


def get_live_ui() -> Optional["LiveTerminal"]:
    return _ACTIVE_UI


def say(message: str = "") -> None:
    ui = get_live_ui()
    if ui is not None and ui.active:
        ui.status_event(message)
        return
    with _PRINT_LOCK:
        print(message, flush=True)


def show_action(message: str) -> None:
    ui = get_live_ui()
    if ui is not None and ui.active:
        ui.action(message)
        return
    say("[Action] " + message)


def show_action_busy(message: Optional[str]) -> None:
    ui = get_live_ui()
    if ui is not None and ui.active:
        ui.set_action_busy(message)


def show_status(message: str) -> None:
    ui = get_live_ui()
    if ui is not None and ui.active:
        ui.status_event(message)
        return
    say(message)


def show_graph_queue_status(pending: int) -> None:
    ui = get_live_ui()
    if ui is not None and ui.active:
        ui.set_graph_queue_status(pending)


class LiveTerminal:
    def __init__(self, title: str, root: Path) -> None:
        self.title = title
        self.root = root
        self.active = False
        self.status = "starting"
        self.partial = ""
        self.input_text = ""
        self.summary = ""
        self.live_text = ""
        self.completed_live_text = ""
        self.live_placeholder = "listening..."
        self.actions: list[str] = []
        self.status_events: list[str] = []
        self.action_busy: Optional[str] = None
        self.action_busy_started_at: Optional[float] = None
        self.graph_queue_pending = 0
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._original_termios = None
        self._console: Optional[Console] = None
        self._live: Optional[Live] = None
        self._refresh_stop = threading.Event()
        self._refresh_thread: Optional[threading.Thread] = None
        self._last_render = 0.0

    def start(self) -> None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return
        self._console = Console()
        self._original_termios = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        self.active = True
        self._live = Live(
            self._renderable(),
            console=self._console,
            refresh_per_second=6,
            transient=False,
        )
        self._live.start()
        self._refresh_stop.clear()
        self._refresh_thread = threading.Thread(target=self._refresh_loop, name="uttergraph-tui-refresh", daemon=True)
        self._refresh_thread.start()

    def stop(self) -> None:
        self._refresh_stop.set()
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=1.0)
            self._refresh_thread = None
        if self._original_termios is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._original_termios)
            self._original_termios = None
        if self._live is not None:
            self._live.update(self._renderable(), refresh=True)
            self._live.stop()
            self._live = None
        self.active = False

    def set_status(self, value: str) -> None:
        with self._lock:
            self.status = value
        self.render()

    def partial_delta(self, value: str) -> None:
        if not value:
            return
        with self._lock:
            self.live_placeholder = "listening..."
            self.partial = _append_transcript_delta(self.partial, value)
            self.live_text = _join_transcript_text(self.completed_live_text, self.partial)
        self.render(force=True)

    def transcript(self, value: str) -> None:
        with self._lock:
            self.live_placeholder = "listening..."
            if value:
                self.completed_live_text = _sliding_window(
                    _join_transcript_text(self.completed_live_text, value),
                    limit=1200,
                )
            self.partial = ""
            self.live_text = self.completed_live_text
        self.render()

    def silent(self) -> None:
        with self._lock:
            self.partial = ""
            self.completed_live_text = ""
            self.live_text = ""
            self.live_placeholder = "silent"
        self.render(force=True)

    def message(self, value: str) -> None:
        if value:
            self.status_event(value)

    def action(self, value: str) -> None:
        with self._lock:
            if value:
                self.actions.append(value)
                self.actions = self.actions[-3:]
        self.render()

    def status_event(self, value: str) -> None:
        with self._lock:
            if value:
                if not self.status_events or self.status_events[-1] != value:
                    self.status_events.append(value)
                    self.status_events = self.status_events[-3:]
        self.render()

    def set_action_busy(self, value: Optional[str]) -> None:
        with self._lock:
            if value and value != self.action_busy:
                self.action_busy_started_at = time.monotonic()
            elif not value:
                self.action_busy_started_at = None
            self.action_busy = value
        self.render(force=True)

    def set_graph_queue_status(self, pending: int) -> None:
        with self._lock:
            self.graph_queue_pending = max(0, pending)
        self.render(force=True)

    def show_summary(self, value: str) -> None:
        with self._lock:
            self.summary = value.strip()
        self.render()

    def read_line(self) -> str:
        if not self.active:
            return input("> ")
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            data = os.read(sys.stdin.fileno(), 4096).decode(errors="ignore")
            for char in data:
                result = self._handle_input_char(char)
                if result is not None:
                    return result

    def _handle_input_char(self, char: str) -> Optional[str]:
        if char in {"\n", "\r"}:
            with self._lock:
                line = self.input_text
                self.input_text = ""
            self.render()
            return line
        if char == "\x03":
            raise KeyboardInterrupt
        if char == "\x04":
            raise EOFError
        if char in {"\x7f", "\b"}:
            with self._lock:
                self.input_text = self.input_text[:-1]
            self.render()
            return None
        if char.isprintable():
            with self._lock:
                self.input_text += char
            self.render()
        return None

    def render(self, throttle: bool = False, force: bool = False) -> None:
        if self.active and self._live is not None:
            now = time.monotonic()
            if not force and throttle and now - self._last_render < 0.15:
                return
            self._last_render = now
            with self._render_lock:
                self._live.update(self._renderable(), refresh=True)

    def _refresh_loop(self) -> None:
        while not self._refresh_stop.wait(0.25):
            with self._lock:
                should_refresh = self.active and bool(self.action_busy)
            if should_refresh:
                self.render(force=True)

    def _renderable(self) -> Group:
        with self._lock:
            status = self.status
            partial = self.partial
            live_text = self.live_text
            live_placeholder = self.live_placeholder
            input_text = self.input_text
            actions = list(self.actions)
            status_events = list(self.status_events)
            action_busy = self.action_busy
            action_busy_started_at = self.action_busy_started_at
            graph_queue_pending = self.graph_queue_pending
            summary = self.summary

        header = Table.grid(expand=True)
        header.add_column(ratio=1)
        header.add_column(justify="right")
        header.add_row(Text("Uttergraph", style="bold cyan"), _status_text(status))
        header.add_row(Text("Meeting: " + self.title, style="white"), Text(str(self.root), style="dim"))
        header.add_row(
            Text("Ctrl+C pauses and exits. Run start again to resume.", style="bold yellow"),
            Text("Type stop recording to finish.", style="bold yellow"),
        )
        live_line = Text()
        live_line.append("Live: ", style="bold blue")
        if live_text:
            live_line.append(_sliding_window(live_text), style="bold yellow" if partial else "white")
        else:
            live_line.append(live_placeholder, style="dim")
        header.add_row(live_line, Text("audio saved locally", style="dim"))

        panels = [
            Panel(header, box=box.ROUNDED, border_style="cyan", padding=(0, 1)),
        ]

        status_panel = None
        if action_busy or graph_queue_pending or status_events:
            status_text = Text()
            has_line = False
            if graph_queue_pending:
                status_text.append(
                    "Graph queue: "
                    + str(graph_queue_pending)
                    + " unfinished markdown update"
                    + ("s" if graph_queue_pending != 1 else ""),
                    style="bold yellow",
                )
                has_line = True
            if action_busy:
                if has_line:
                    status_text.append("\n")
                status_text.append(_spinner_frame() + " ", style="bold yellow")
                status_text.append(action_busy, style="yellow")
                if action_busy_started_at is not None:
                    elapsed = int(time.monotonic() - action_busy_started_at)
                    if elapsed >= 2:
                        status_text.append(" " + str(elapsed) + "s", style="dim")
                has_line = True
            for event in status_events:
                if has_line:
                    status_text.append("\n")
                status_text.append("• ", style="blue")
                status_text.append(event, style="dim")
                has_line = True
            status_panel = Panel(
                status_text,
                title="Status",
                box=box.ROUNDED,
                border_style="blue",
                padding=(0, 1),
            )

        action_panel = None
        if actions:
            action_text = Text()
            for index, action in enumerate(actions):
                if index:
                    action_text.append("\n")
                action_text.append("• ", style="green")
                action_text.append(action, style="white")
            action_panel = Panel(
                action_text,
                title="Actions",
                box=box.ROUNDED,
                border_style="green",
                padding=(0, 1),
            )

        if action_panel is not None and status_panel is not None:
            action_status = Table.grid(expand=True)
            action_status.add_column(ratio=1)
            action_status.add_column(ratio=1)
            action_status.add_row(action_panel, status_panel)
            panels.append(action_status)
        elif action_panel is not None:
            panels.append(action_panel)
        elif status_panel is not None:
            panels.append(status_panel)

        if summary:
            panels.append(
                Panel(
                    Markdown(summary),
                    title="Meeting Summary",
                    box=box.ROUNDED,
                    border_style="magenta",
                    padding=(0, 1),
                )
            )

        input_text_rendered = Text()
        input_text_rendered.append("> ", style="bold magenta")
        input_text_rendered.append(input_text, style="white")
        input_text_rendered.append("▌", style="bold magenta")
        input_text_rendered.append("\nCtrl+C pauses and exits. Type stop recording to finish.", style="bold yellow")
        panels.append(
            Panel(
                input_text_rendered,
                title="Input User Notes",
                box=box.ROUNDED,
                border_style="magenta",
                padding=(0, 1),
            )
        )
        return Group(*panels)


def _status_text(status: str) -> Text:
    lowered = status.lower()
    if "online" in lowered:
        style = "bold green"
    elif "offline" in lowered or "quota" in lowered:
        style = "bold yellow"
    elif "paused" in lowered or "stopped" in lowered:
        style = "bold blue"
    else:
        style = "white"
    return Text(status, style=style)


def _append_transcript_delta(current: str, delta: str) -> str:
    if not current:
        return delta.strip()
    if not delta:
        return current
    if delta.startswith((" ", ".", ",", "?", "!", ";", ":", "'", "\"", ")", "]")):
        return current + delta
    if current.endswith((" ", "(", "[")):
        return current + delta
    return current + " " + delta.strip()


def _join_transcript_text(left: str, right: str) -> str:
    if not left:
        return right.strip()
    if not right:
        return left.strip()
    right = right.strip()
    if right.startswith((".", ",", "?", "!", ";", ":", "'", "\"", ")", "]")):
        return left.rstrip() + right
    return left.rstrip() + " " + right


def _sliding_window(value: str, limit: int = 260) -> str:
    clean = " ".join(value.split())
    if len(clean) <= limit:
        return clean
    return "..." + clean[-limit:].lstrip()


def _spinner_frame() -> str:
    frames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    return frames[int(time.monotonic() * 12) % len(frames)]


class SetupTerminal:
    def __init__(self) -> None:
        self.active = False
        self.prompt = ""
        self.input_text = ""
        self.title = "Setup"
        self.detail = ""
        self.options: list[str] = []
        self.select_options: list[tuple[str, str, str]] = []
        self.selected_index = 0
        self._lock = threading.Lock()
        self._original_termios = None
        self._console: Optional[Console] = None
        self._live: Optional[Live] = None

    def start(self) -> None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return
        self._console = Console()
        self._original_termios = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        self.active = True
        self._live = Live(
            self._renderable(),
            console=self._console,
            refresh_per_second=10,
            transient=True,
        )
        self._live.start()

    def stop(self) -> None:
        if self._original_termios is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._original_termios)
            self._original_termios = None
        if self._live is not None:
            self._live.update(self._renderable(), refresh=True)
            self._live.stop()
            self._live = None
        self.active = False

    def ask(
        self,
        prompt: str,
        default: str = "",
        title: str = "Setup",
        detail: str = "",
        options: Optional[list[str]] = None,
    ) -> str:
        if not self.active:
            suffix = " [" + default + "]" if default else ""
            value = input(prompt + suffix + ": ").strip()
            return value or default
        with self._lock:
            self.prompt = prompt
            self.title = title
            self.detail = detail
            self.options = list(options or [])
            self.select_options = []
            self.input_text = ""
        self.render()
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            data = os.read(sys.stdin.fileno(), 4096).decode(errors="ignore")
            for char in data:
                result = self._handle_input_char(char)
                if result is not None:
                    return result or default

    def select(
        self,
        prompt: str,
        options: list[tuple[str, str, str]],
        default: str = "",
        title: str = "Setup",
        detail: str = "",
    ) -> str:
        if not options:
            return default
        normalized = [(str(value), label, description) for value, label, description in options]
        default_index = 0
        for index, (value, _, _) in enumerate(normalized):
            if value == default:
                default_index = index
                break
        if not self.active:
            if detail:
                say(detail)
            say(prompt + ":")
            for value, label, description in normalized:
                suffix = " - " + description if description else ""
                say(f"  {value}: {label}{suffix}")
            value = input("Choose [" + (default or normalized[default_index][0]) + "]: ").strip()
            return value or default or normalized[default_index][0]
        with self._lock:
            self.prompt = prompt
            self.title = title
            self.detail = detail
            self.options = []
            self.select_options = normalized
            self.selected_index = default_index
            self.input_text = ""
        self.render()
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            data = os.read(sys.stdin.fileno(), 4096).decode(errors="ignore")
            result = self._handle_select_input(data)
            if result is not None:
                return result

    def message(self, value: str, title: str = "Setup") -> None:
        if not self.active:
            say(value)
            return
        with self._lock:
            self.title = title
            self.detail = value
            self.prompt = ""
            self.input_text = ""
            self.options = []
            self.select_options = []
        self.render()

    def _handle_input_char(self, char: str) -> Optional[str]:
        if char in {"\n", "\r"}:
            with self._lock:
                line = self.input_text
                self.input_text = ""
            self.render()
            return line
        if char == "\x03":
            raise KeyboardInterrupt
        if char == "\x04":
            raise EOFError
        if char in {"\x7f", "\b"}:
            with self._lock:
                self.input_text = self.input_text[:-1]
            self.render()
            return None
        if char.isprintable():
            with self._lock:
                self.input_text += char
            self.render()
        return None

    def _handle_select_input(self, data: str) -> Optional[str]:
        if "\x03" in data:
            raise KeyboardInterrupt
        if "\x04" in data:
            raise EOFError
        if "\n" in data or "\r" in data:
            with self._lock:
                return self.select_options[self.selected_index][0]
        lowered = data.lower()
        if "\x1b[A" in data or "\x1bOA" in data or "k" in lowered:
            self._move_selection(-1)
            return None
        if "\x1b[B" in data or "\x1bOB" in data or "j" in lowered:
            self._move_selection(1)
            return None
        with self._lock:
            options = list(self.select_options)
        for char in data:
            for value, _, _ in options:
                if char == value:
                    return value
        return None

    def _move_selection(self, delta: int) -> None:
        with self._lock:
            if not self.select_options:
                return
            self.selected_index = (self.selected_index + delta) % len(self.select_options)
        self.render()

    def render(self) -> None:
        if self.active and self._live is not None:
            self._live.update(self._renderable(), refresh=True)

    def _renderable(self) -> Group:
        with self._lock:
            title = self.title
            detail = self.detail
            prompt = self.prompt
            input_text = self.input_text
            options = list(self.options)
            select_options = list(self.select_options)
            selected_index = self.selected_index

        header = Text("Uttergraph", style="bold cyan")
        body = Text()
        if detail:
            body.append(detail, style="white")
            body.append("\n")
        if select_options:
            if prompt:
                body.append("\n" if body.plain else "")
                body.append(prompt, style="bold magenta")
                body.append("\n")
            for index, (value, label, description) in enumerate(select_options):
                selected = index == selected_index
                marker = ">" if selected else " "
                line = f" {marker} {value}  {label}"
                body.append(line, style="bold black on cyan" if selected else "white")
                body.append("\n")
                if description:
                    body.append("     " + description + "\n", style="dim")
            body.append("\nUp/down or j/k to move. Enter selects. Number keys are shortcuts.", style="dim")
        else:
            for option in options:
                body.append(option + "\n", style="white")
        if prompt and not select_options:
            body.append("\n" if body.plain else "")
            body.append(prompt, style="bold magenta")
            body.append("\n> ", style="bold magenta")
            body.append(input_text, style="white")
            body.append("▌", style="bold magenta")
        elif not detail and not options and not select_options:
            body.append("Starting...", style="dim")
        return Group(
            Panel(
                Group(header, body),
                title=title,
                box=box.ROUNDED,
                border_style="cyan",
                padding=(0, 1),
            )
        )
