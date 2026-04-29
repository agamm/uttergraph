from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote

from .console import say, show_action, show_action_busy, show_status


BAD_OBSIDIAN_CHARS = re.compile(r"[#|^:\[\]/\\]|%%")
EVENT_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


@dataclass(frozen=True)
class Evidence:
    source: str
    block_id: str
    ref: str
    summary: str


def now_iso() -> str:
    return datetime.now().strftime(EVENT_TIME_FORMAT)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text to *path* atomically so concurrent readers never see partial content."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)




def slugify(value: str, fallback: str = "meeting") -> str:
    value = value.strip().lower()
    value = BAD_OBSIDIAN_CHARS.sub(" ", value)
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value or fallback


def safe_obsidian_name(value: str, fallback: str = "Entity") -> str:
    value = BAD_OBSIDIAN_CHARS.sub(" ", value).strip()
    value = re.sub(r"\s+", " ", value)
    value = value.strip(". ")
    return value or fallback


def wikilink(value: str) -> str:
    return "[[" + safe_obsidian_name(value) + "]]"


def short_text(value: str, limit: int = 180) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "..."


class MeetingWriter:
    def __init__(self, root: Path, title: str, context: str = "") -> None:
        self.root = root
        self.title = title
        self.context = context
        self.entities_dir = root / "entities"
        self.research_dir = root / "research"
        self.audio_dir = root / "audio"
        self.chunks_dir = self.audio_dir / "chunks"
        self.meta_dir = root / ".uttergraph"
        self.transcript_path = root / "transcript.md"
        self.notes_path = root / "notes.md"
        self.graph_path = root / "graph.md"
        self.actions_path = root / "actions.md"
        self.open_ended_path = root / "open_ended.md"
        self.summary_path = root / "summary.md"
        self.events_path = self.meta_dir / "events.jsonl"
        self.state_path = self.meta_dir / "state.json"
        self.audio_queue_path = self.meta_dir / "audio-queue.jsonl"
        self.graph_queue_path = self.meta_dir / "graph-queue.jsonl"
        self.graph_memory_path = self.meta_dir / "graph-memory.json"
        self._lock = threading.RLock()
        self._state = self._load_state()

    @classmethod
    def create(
        cls,
        meetings_dir: Path,
        title: str,
        context: str = "",
    ) -> "MeetingWriter":
        date_part = datetime.now().strftime("%Y-%m-%d")
        base_name = date_part + "-" + slugify(title)
        meetings_dir.mkdir(parents=True, exist_ok=True)
        root = meetings_dir / base_name
        suffix = 2
        while root.exists():
            root = meetings_dir / (base_name + "-" + str(suffix))
            suffix += 1

        for path in [
            root,
            root / "entities",
            root / "research",
            root / "audio",
            root / "audio" / "chunks",
            root / ".uttergraph",
        ]:
            path.mkdir(parents=True, exist_ok=True)

        writer = cls(root=root, title=title, context=context)
        writer._initialize_files()
        writer.append_event(
            {
                "type": "meeting.created",
                "title": title,
                "context": context,
                "meeting_dir": str(root),
            }
        )
        writer._save_state()
        return writer

    @classmethod
    def resume(cls, root: Path) -> "MeetingWriter":
        state_path = root / ".uttergraph" / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        writer = cls(
            root=root,
            title=state.get("title", root.name),
            context=state.get("context", ""),
        )
        writer._ensure_structure()
        writer.append_event({"type": "meeting.resumed", "meeting_dir": str(root)})
        writer.record_status("resumed", "meeting resumed from existing vault")
        return writer

    @classmethod
    def find_latest_resumable(cls, meetings_dir: Path) -> Optional[Path]:
        if not meetings_dir.exists():
            return None
        candidates = []
        for state_path in meetings_dir.glob("*/.uttergraph/state.json"):
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if state.get("status") == "stopped":
                continue
            candidates.append((state_path.stat().st_mtime, state_path.parent.parent))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _initialize_files(self) -> None:
        self._ensure_structure()
        context_block = ""
        if self.context:
            context_block = "\n## Background Context\n\n" + self.context.strip() + "\n"
        self.transcript_path.write_text("# Transcript\n" + context_block + "\n", encoding="utf-8")

    def _ensure_structure(self) -> None:
        for path in [
            self.root,
            self.entities_dir,
            self.research_dir,
            self.audio_dir,
            self.chunks_dir,
            self.meta_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)
        for path, header in [
            (self.transcript_path, "# Transcript"),
            (self.notes_path, "# Manual Notes"),
            (self.graph_path, "# Meeting Graph"),
            (self.actions_path, "# Actions"),
            (self.open_ended_path, "# Open Ended"),
            (self.summary_path, "# Summary"),
        ]:
            if not path.exists():
                path.write_text(header + "\n\n", encoding="utf-8")
        self.events_path.touch()
        self.audio_queue_path.touch()
        self.graph_queue_path.touch()
        if not self.graph_memory_path.exists():
            self.graph_memory_path.write_text(
                json.dumps(_empty_graph_memory(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        self._ensure_obsidian_graph_defaults()

    def _load_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {
                "title": self.title,
                "context": self.context,
                "created_at": now_iso(),
                "status": "created",
                "counters": {},
            }
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self) -> None:
        with self._lock:
            self._state["updated_at"] = now_iso()
            _atomic_write_text(
                self.state_path,
                json.dumps(self._state, indent=2, sort_keys=True) + "\n",
            )

    def _next_counter(self, name: str) -> int:
        with self._lock:
            counters = self._state.setdefault("counters", {})
            counters[name] = int(counters.get(name, 0)) + 1
            self._save_state()
            return counters[name]

    def append_event(self, event: Dict[str, Any]) -> None:
        with self._lock:
            payload = dict(event)
            payload.setdefault("created_at", now_iso())
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def transcript_item_ids(self) -> set[str]:
        if not self.events_path.exists():
            return set()
        with self._lock:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        item_ids: set[str] = set()
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item_id = event.get("item_id")
            if event.get("type") == "write_transcript_turn" and item_id:
                item_ids.add(str(item_id))
        return item_ids

    def entity_names(self) -> List[str]:
        if not self.entities_dir.exists():
            return []
        return sorted(path.stem for path in self.entities_dir.glob("*.md"))

    def recent_transcript_turns(
        self,
        *,
        exclude_block_ids: Optional[Iterable[str]] = None,
        limit: int = 4,
    ) -> List[Dict[str, str]]:
        """Last N transcript turns from events log, excluding the given block_ids."""
        excluded = {str(value) for value in (exclude_block_ids or [])}
        return _read_recent_events(
            path=self.events_path,
            event_type="write_transcript_turn",
            keys=("speaker", "text", "block_id"),
            exclude_block_ids=excluded,
            limit=limit,
        )

    def recent_manual_notes(self, *, limit: int = 2) -> List[Dict[str, str]]:
        return _read_recent_events(
            path=self.events_path,
            event_type="write_manual_note",
            keys=("text", "block_id"),
            exclude_block_ids=set(),
            limit=limit,
        )

    def load_graph_memory(self) -> Dict[str, Any]:
        if not self.graph_memory_path.exists():
            return _empty_graph_memory()
        try:
            value = json.loads(self.graph_memory_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _empty_graph_memory()
        return value if isinstance(value, dict) else _empty_graph_memory()

    def update_graph_memory(self, memory: Any) -> None:
        if not isinstance(memory, dict):
            return
        with self._lock:
            current = self.load_graph_memory()
            current["schema"] = _merge_text_list(current.get("schema"), memory.get("schema"), limit=12)
            current["active_threads"] = _merge_text_list(
                current.get("active_threads"),
                memory.get("active_threads"),
                limit=12,
            )
            current["do_not_create_nodes"] = _merge_text_list(
                current.get("do_not_create_nodes"),
                memory.get("do_not_create_nodes"),
                limit=40,
            )
            current["canonical_entities"] = _merge_canonical_entities(
                current.get("canonical_entities"),
                memory.get("canonical_entities"),
                limit=80,
            )
            _atomic_write_text(
                self.graph_memory_path,
                json.dumps(current, indent=2, sort_keys=True) + "\n",
            )
            self.append_event({"type": "graph_memory.updated", "path": str(self.graph_memory_path)})

    def record_status(self, status: str, detail: str = "") -> None:
        with self._lock:
            self._state["status"] = status
            self._save_state()
            self.append_event({"type": "status", "status": status, "detail": detail})

    def write_transcript_turn(
        self,
        text: str,
        speaker: str = "Unknown speaker",
        item_id: Optional[str] = None,
    ) -> Evidence:
        with self._lock:
            number = self._next_counter("segment")
            block_id = "seg-" + str(number).zfill(6)
            timestamp = datetime.now().strftime("%H:%M:%S")
            clean_speaker = safe_obsidian_name(speaker, fallback="Unknown speaker")
            clean_text = text.strip()
            with self.transcript_path.open("a", encoding="utf-8") as handle:
                handle.write(f"**{clean_speaker}** {timestamp}\n")
                handle.write(clean_text + f" ^{block_id}\n\n")

            evidence = Evidence(
                source="meeting",
                block_id=block_id,
                ref=f"[[transcript#^{block_id}]]",
                summary=short_text(clean_text),
            )
            self.append_event(
                {
                    "type": "write_transcript_turn",
                    "speaker": clean_speaker,
                    "text": clean_text,
                    "block_id": block_id,
                    "item_id": item_id,
                    "source": "meeting",
                }
            )
            return evidence

    def write_manual_note(self, text: str) -> Evidence:
        with self._lock:
            number = self._next_counter("note")
            block_id = "note-" + str(number).zfill(6)
            timestamp = datetime.now().strftime("%H:%M:%S")
            clean_text = re.sub(r"\s+", " ", text.strip())
            with self.notes_path.open("a", encoding="utf-8") as handle:
                handle.write(f"- {timestamp} {clean_text} ^{block_id}\n")

            evidence = Evidence(
                source="manual",
                block_id=block_id,
                ref=f"[[notes#^{block_id}]]",
                summary=short_text(clean_text),
            )
            self.append_event(
                {
                    "type": "write_manual_note",
                    "text": clean_text,
                    "block_id": block_id,
                    "source": "manual",
                }
            )
            return evidence

    def write_summary(self, content: str) -> None:
        with self._lock:
            clean_content = content.strip()
            if not clean_content:
                return
            _atomic_write_text(self.summary_path, "# Summary\n\n" + clean_content + "\n")
            self.append_event({"type": "summary_written", "path": str(self.summary_path)})

    # ─── Entity-file primitives (used by the tool-using agents) ─────────────

    def read_entity(self, name: str) -> str:
        """Return the entity's markdown content, or "" if it does not exist."""
        clean_name = safe_obsidian_name(name)
        path = self.entities_dir / (clean_name + ".md")
        with self._lock:
            if not path.exists():
                return ""
            return path.read_text(encoding="utf-8")

    def write_entity(self, name: str, content: str) -> Path:
        """Atomically create or overwrite an entity file. Refreshes the graph index."""
        with self._lock:
            clean_name = safe_obsidian_name(name)
            path = self.entities_dir / (clean_name + ".md")
            existed = path.exists()
            _atomic_write_text(path, content)
            self._refresh_graph_index()
            self.append_event(
                {
                    "type": "entity.updated" if existed else "entity.created",
                    "entity": clean_name,
                    "path": str(path),
                }
            )
            show_action(("Updated" if existed else "Created") + " entity [[" + clean_name + "]]")
            return path

    def delete_entity(self, name: str) -> bool:
        """Delete an entity file. Refreshes the graph index. Returns False if it didn't exist."""
        with self._lock:
            clean_name = safe_obsidian_name(name)
            path = self.entities_dir / (clean_name + ".md")
            if not path.exists():
                return False
            path.unlink()
            self._refresh_graph_index()
            self.append_event({"type": "entity.deleted", "entity": clean_name})
            show_action("Deleted entity [[" + clean_name + "]]")
            return True

    def append_action_line(self, line: str) -> bool:
        """Append a raw markdown line to actions.md. Skips duplicates. Returns whether it was added."""
        with self._lock:
            stripped = line.rstrip("\n")
            if not stripped.strip():
                return False
            current = self.actions_path.read_text(encoding="utf-8")
            if stripped in current:
                return False
            with self.actions_path.open("a", encoding="utf-8") as handle:
                handle.write(stripped + "\n")
            show_action("Action: " + short_text(stripped, limit=200))
            self.append_event({"type": "action_item", "line": stripped})
            return True

    def append_open_ended_line(self, line: str) -> bool:
        """Append a raw markdown line to open_ended.md. Skips duplicates."""
        with self._lock:
            stripped = line.rstrip("\n")
            if not stripped.strip():
                return False
            current = self.open_ended_path.read_text(encoding="utf-8")
            if stripped in current:
                return False
            with self.open_ended_path.open("a", encoding="utf-8") as handle:
                handle.write(stripped + "\n")
            self.append_event({"type": "open_ended_note", "line": stripped})
            return True

    def write_research_file(self, name: str, content: str) -> Path:
        """Create a research request file under research/ if not already present."""
        with self._lock:
            slug = slugify(name, fallback="research-request")
            path = self.research_dir / (slug + ".md")
            existed = path.exists()
            if not existed:
                _atomic_write_text(path, content)
                show_status("Queued web research: " + short_text(name, limit=90))
            self.append_event(
                {
                    "type": "web_research",
                    "path": str(path),
                    "source": "web",
                    "existed": existed,
                }
            )
            return path

    def _refresh_graph_index(self) -> None:
        """Regenerate graph.md as a derived index of every entity file."""
        names = sorted(path.stem for path in self.entities_dir.glob("*.md"))
        lines = ["# Meeting Graph", ""]
        for name in names:
            lines.append("- " + wikilink(name))
        _atomic_write_text(self.graph_path, "\n".join(lines) + "\n")

    def _ensure_obsidian_graph_defaults(self) -> None:
        obsidian_dir = self.root / ".obsidian"
        obsidian_dir.mkdir(exist_ok=True)
        graph_path = obsidian_dir / "graph.json"
        defaults = _obsidian_graph_defaults()
        if not graph_path.exists():
            graph_path.write_text(json.dumps(defaults, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return
        try:
            config = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            graph_path.write_text(json.dumps(defaults, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return
        if not isinstance(config, dict):
            config = {}
        changed = False
        for key, value in defaults.items():
            if key not in config or key in {"search", "showOrphans", "hideUnresolved"}:
                if config.get(key) != value:
                    config[key] = value
                    changed = True
        if changed:
            graph_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def try_open_obsidian(self) -> bool:
        if sys.platform != "darwin":
            say("Obsidian launch skipped: not macOS. Meeting directory: " + str(self.root))
            return False
        (self.root / ".obsidian").mkdir(exist_ok=True)
        show_action_busy("Opening Obsidian vault...")
        was_running = _macos_app_is_running("Obsidian")
        if was_running:
            _quit_macos_app("Obsidian")
            _wait_for_macos_app_to_quit("Obsidian", timeout=5.0)
        vault_id = self._register_obsidian_vault()
        vault_uri = _obsidian_vault_file_uri(vault_id, self.graph_path.name)
        app_code, app_error = _run_open_command(["open", "-a", "Obsidian", str(self.root)])
        if app_code == 0:
            time.sleep(1.0)
        vault_uri_code, vault_uri_error = _run_open_command(["open", vault_uri])
        uri_code = vault_uri_code
        used_uri_command = "open obsidian://open?vault=<vault-id>&file=graph.md"
        show_action_busy(None)
        if uri_code != 0:
            if app_code == 0:
                say("Opened Obsidian, but could not switch to this meeting vault.")
            else:
                say("Could not open Obsidian.")
            say("Meeting directory: " + str(self.root))
            self.append_event(
                {
                    "type": "obsidian.open_failed",
                    "vault_id": vault_id,
                    "command": used_uri_command,
                    "app_open_returncode": app_code,
                    "app_open_error": app_error,
                    "uri_open_returncode": uri_code,
                    "vault_uri_open_returncode": vault_uri_code,
                    "vault_uri_open_error": vault_uri_error,
                    "uri_target": str(self.graph_path),
                }
            )
            return False
        show_status("Opened Obsidian vault")
        self.append_event(
            {
                "type": "obsidian.open_attempted",
                "vault_id": vault_id,
                "command": used_uri_command,
                "fallback_command": "open -a Obsidian",
                "app_open_returncode": app_code,
                "restarted_running_app": was_running,
                "uri_target": str(self.graph_path),
            }
        )
        return True

    def _register_obsidian_vault(self) -> str:
        vault_id = hashlib.sha256(str(self.root).encode("utf-8")).hexdigest()[:16]
        config_path = Path.home() / "Library" / "Application Support" / "obsidian" / "obsidian.json"
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            if config_path.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
            else:
                config = {}
            vaults = config.setdefault("vaults", {})
            _prune_old_uttergraph_vaults(vaults, current_root=self.root)
            vaults[vault_id] = {
                "path": str(self.root),
                "ts": int(datetime.now().timestamp() * 1000),
                "open": True,
            }
            config_path.write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")
            self.append_event({"type": "obsidian.vault_registered", "vault_id": vault_id})
        except (OSError, json.JSONDecodeError) as exc:
            self.append_event({"type": "obsidian.register_failed", "error": str(exc)})
        return vault_id

    def finish(self) -> None:
        self.record_status("stopped")

    def pause(self) -> None:
        self.record_status("paused", "meeting paused; run uttergraph start to continue")


def _obsidian_vault_file_uri(vault_name: str, file_name: str) -> str:
    return "obsidian://open?vault=" + quote(vault_name, safe="") + "&file=" + quote(file_name, safe="")


def _macos_app_is_running(app_name: str) -> bool:
    code, output, _ = _run_command(["osascript", "-e", f'application "{app_name}" is running'])
    return code == 0 and output.strip().lower() == "true"


def _quit_macos_app(app_name: str) -> None:
    _run_command(["osascript", "-e", f'tell application "{app_name}" to quit'])


def _wait_for_macos_app_to_quit(app_name: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _macos_app_is_running(app_name):
            return
        time.sleep(0.2)


def _empty_graph_memory() -> Dict[str, Any]:
    return {
        "schema": [],
        "canonical_entities": [],
        "active_threads": [],
        "do_not_create_nodes": [],
    }


def _read_recent_events(
    *,
    path: Path,
    event_type: str,
    keys: Iterable[str],
    exclude_block_ids: set,
    limit: int,
) -> List[Dict[str, str]]:
    if not path.exists() or limit <= 0:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    keys_tuple = tuple(keys)
    results: List[Dict[str, str]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != event_type:
            continue
        block_id = str(event.get("block_id") or "")
        if block_id in exclude_block_ids:
            continue
        entry = {key: str(event.get(key) or "") for key in keys_tuple}
        results.append(entry)
        if len(results) >= limit:
            break
    results.reverse()
    return results


def _merge_text_list(existing: Any, incoming: Any, limit: int) -> List[str]:
    values: List[str] = []
    for source in [existing, incoming]:
        if not isinstance(source, list):
            continue
        for item in source:
            text = safe_obsidian_name(str(item), fallback="").strip()
            if text and text.casefold() not in {value.casefold() for value in values}:
                values.append(text)
    return values[-limit:]


def _merge_canonical_entities(existing: Any, incoming: Any, limit: int) -> List[Dict[str, Any]]:
    merged: Dict[str, set[str]] = {}
    for source in [existing, incoming]:
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            name = safe_obsidian_name(str(item.get("name") or ""), fallback="").strip()
            if not name:
                continue
            aliases = merged.setdefault(name, set())
            raw_aliases = item.get("aliases")
            if isinstance(raw_aliases, list):
                for alias in raw_aliases:
                    clean_alias = safe_obsidian_name(str(alias), fallback="").strip()
                    if clean_alias and clean_alias.casefold() != name.casefold():
                        aliases.add(clean_alias)
    results = [{"name": name, "aliases": sorted(aliases)} for name, aliases in merged.items()]
    return results[-limit:]


def _obsidian_graph_defaults() -> Dict[str, Any]:
    support_filter = " ".join(
        [
            "-path:transcript",
            "-path:notes",
            "-path:actions",
            "-path:summary",
            "-path:open_ended",
            "-path:graph",
        ]
    )
    return {
        "collapse-filter": True,
        "search": support_filter,
        "showTags": False,
        "showAttachments": False,
        "hideUnresolved": True,
        "showOrphans": False,
        "collapse-color-groups": True,
        "colorGroups": [],
        "collapse-display": True,
        "showArrow": False,
        "textFadeMultiplier": 0,
        "nodeSizeMultiplier": 1,
        "lineSizeMultiplier": 1,
        "collapse-forces": True,
        "centerStrength": 0.518713248970312,
        "repelStrength": 10,
        "linkStrength": 1,
        "linkDistance": 250,
        "scale": 1,
        "close": False,
    }


def _prune_old_uttergraph_vaults(vaults: Dict[str, Any], current_root: Path) -> None:
    meetings_dir = current_root.parent.resolve()
    current = current_root.resolve()
    for vault_id, value in list(vaults.items()):
        if not isinstance(value, dict):
            continue
        path_text = str(value.get("path") or "")
        if not path_text:
            continue
        try:
            path = Path(path_text).expanduser().resolve()
        except OSError:
            continue
        if path == current or path.parent != meetings_dir:
            continue
        if path.exists():
            value["open"] = False
        else:
            del vaults[vault_id]


def _run_open_command(command: List[str]) -> tuple[int, str]:
    code, _, error = _run_command(command, timeout=5)
    return code, error


def _run_command(command: List[str], timeout: float = 5) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        return 1, "", str(exc)
    except subprocess.TimeoutExpired as exc:
        return 1, "", str(exc)
    return result.returncode, (result.stdout or "").strip(), (result.stderr or "").strip()
