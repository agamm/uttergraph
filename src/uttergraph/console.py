"""Worker-thread facade that routes UI calls to the running Textual app.

When `MeetingApp` is running, helpers marshal calls onto its asyncio loop via
`App.call_from_thread`. When no app is registered (setup phase, tests, fallback),
they fall back to plain `print` to stdout.

This module also contains the small input/select prompt helpers used during the
pre-TUI setup phase.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # pragma: no cover - import cycle avoided at runtime
    from .tui import MeetingApp


_PRINT_LOCK = threading.Lock()
_ACTIVE_APP: Optional["MeetingApp"] = None


def set_live_ui(app: Optional["MeetingApp"]) -> None:
    global _ACTIVE_APP
    _ACTIVE_APP = app


def get_live_ui() -> Optional["MeetingApp"]:
    return _ACTIVE_APP


def _route(callback_name: str, *args) -> bool:  # type: ignore[no-untyped-def]
    """Run `app.<callback_name>(*args)` on the Textual loop. Return True on success."""
    app = _ACTIVE_APP
    if app is None or not getattr(app, "is_running", False):
        return False
    try:
        callback = getattr(app, callback_name)
        app.call_from_thread(callback, *args)
        return True
    except (RuntimeError, AttributeError):
        return False


def say(message: str = "") -> None:
    """Surface text to the user. Routes to status events when the TUI is up."""
    if message and _route("add_status_event", message):
        return
    with _PRINT_LOCK:
        print(message, flush=True)


def show_action(message: str) -> None:
    """An entity creation/update on the graph."""
    if _route("add_action", message):
        return
    say("[Action] " + message)


def show_action_busy(message: Optional[str], snippet: Optional[str] = None) -> None:
    """Set or clear the spinner caption. ``snippet`` is shown under the caption to surface what's being processed."""
    _route("set_busy", message, snippet)


def show_action_tokens(tokens: Optional[Dict[str, int]]) -> None:
    """Update the LLM token counts shown alongside the active busy caption."""
    _route("set_busy_tokens", tokens)


def show_status(message: str) -> None:
    """A transient status event (queue updates, retries, info)."""
    if _route("add_status_event", message):
        return
    say(message)


def show_graph_queue_status(pending: int) -> None:
    _route("set_graph_queue", pending)


def show_state(state: str) -> None:
    if _route("set_state", state):
        return
    with _PRINT_LOCK:
        print("status: " + state, flush=True)


def show_silent() -> None:
    _route("show_silent")


def show_partial(delta: str) -> None:
    if not _route("set_partial", delta):
        say("partial: " + delta)


def show_transcript(text: str) -> None:
    if not _route("set_transcript", text):
        say("transcript: " + text)


def show_summary(markdown: str) -> None:
    _route("show_summary", markdown)


# ─── Pre-TUI setup prompts ─────────────────────────────────────────────────


def setup_message(message: str, title: str = "") -> None:
    if title:
        print(f"\n[{title}] {message}", flush=True)
    else:
        print(message, flush=True)


def setup_ask(
    prompt: str,
    default: str = "",
    title: str = "",
    detail: str = "",
    options: Optional[List[str]] = None,
) -> str:
    from .tui import prompt_text

    return prompt_text(prompt, default=default, title=title, detail=detail, options=options)


def setup_select(
    prompt: str,
    options: List[Tuple[str, str, str]],
    default: str = "",
    title: str = "",
    detail: str = "",
) -> str:
    from .tui import prompt_select

    return prompt_select(prompt, options=options, default=default, title=title, detail=detail)
