from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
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
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix="." + path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    tmp_name = handle.name
    try:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    try:
        os.replace(tmp_name, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise




def slugify(value: str, fallback: str = "meeting") -> str:
    """Lowercase ASCII slug. Folds accented characters before stripping non-alphanumerics."""
    folded = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    folded = folded.strip().lower()
    folded = BAD_OBSIDIAN_CHARS.sub(" ", folded)
    folded = re.sub(r"[^a-z0-9]+", "-", folded)
    folded = folded.strip("-")
    return folded or fallback


_SPELLED_LETTERS_RE = re.compile(r"^([A-Za-z])(?:[_\-.\s]+([A-Za-z]))+[_\-.\s]*$")


def _collapse_spelled_letters(value: str) -> str:
    """Detect diarization "K_K_R_" / "A.B.C." / "I-B-M" style spellings and join them.

    Only fires on tight all-single-letter sequences so legitimate underscored or hyphenated
    multi-letter names ("node_modules", "gpt-4o") are untouched.
    """
    stripped = value.strip()
    if _SPELLED_LETTERS_RE.match(stripped):
        return re.sub(r"[_\-.\s]+", "", stripped).upper()
    return value


def safe_obsidian_name(value: str, fallback: str = "Entity") -> str:
    value = BAD_OBSIDIAN_CHARS.sub(" ", value).strip()
    value = re.sub(r"\s+", " ", value)
    value = value.strip(". ")
    value = _collapse_spelled_letters(value)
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
        # Reset Obsidian's per-vault workspace cache so a freshly-recreated vault at the same
        # path doesn't inherit ghost nodes from a previously-deleted meeting. Obsidian rebuilds
        # workspace.json from disk on open, so removing it forces a clean view.
        self._reset_obsidian_workspace_cache()
        context_block = ""
        if self.context:
            context_block = "\n## Background Context\n\n" + self.context.strip() + "\n"
        self.transcript_path.write_text("# Transcript\n" + context_block + "\n", encoding="utf-8")

    def _reset_obsidian_workspace_cache(self) -> None:
        """Remove cached workspace files inside .obsidian/ so Obsidian recomputes from the vault."""
        obsidian_dir = self.root / ".obsidian"
        if not obsidian_dir.exists():
            return
        for name in ("workspace.json", "workspace-mobile.json", "workspaces.json"):
            stale = obsidian_dir / name
            with contextlib.suppress(OSError):
                if stale.exists():
                    stale.unlink()
        # Cache subdirectories Obsidian uses for indices.
        for subdir_name in ("workspace", "cache"):
            subdir = obsidian_dir / subdir_name
            if subdir.is_dir():
                with contextlib.suppress(OSError):
                    for path in subdir.rglob("*"):
                        if path.is_file():
                            path.unlink()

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

    def entity_contents(self) -> Dict[str, str]:
        """Return {name: full markdown} for every entity. Used to inline state into agent prompts."""
        if not self.entities_dir.exists():
            return {}
        contents: Dict[str, str] = {}
        with self._lock:
            for path in sorted(self.entities_dir.glob("*.md")):
                try:
                    contents[path.stem] = path.read_text(encoding="utf-8")
                except OSError:
                    continue
        return contents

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
                limit=200,
            )
            current["meeting_kind"] = _merge_meeting_kind(
                current.get("meeting_kind"),
                memory.get("meeting_kind"),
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
        """Atomically create or overwrite an entity file. Refreshes the graph index.

        Runs three repair passes before the atomic write:
          1. Wikify: wrap any unbracketed mention of a known entity name with [[…]].
          2. Canonicalize: rewrite [[Alias]] references to point at the canonical entity that
             declares Alias in its frontmatter aliases (fixes K_K_R_ vs [[KKR]] split-node bugs).
             Includes the current entity's own aliases — references like [[AI initiative]] inside
             [[Strategic AI initiatives]]'s body get rewritten so the next pass can strip them.
          3. Self-link strip: remove [[Self]] / [[Self|alias]] wikilinks inside the entity's
             own body — Obsidian doesn't render self-loops and they only clutter the markdown.
        """
        with self._lock:
            clean_name = safe_obsidian_name(name)
            path = self.entities_dir / (clean_name + ".md")
            existed = path.exists()
            known = set(self.entity_names())
            alias_map = self._build_alias_map(exclude=clean_name)
            # Aliases declared in the *incoming* content for this entity must also map to it,
            # so [[AliasOfSelf]] references inside the body get canonicalized then stripped.
            for alias in _frontmatter_aliases(content):
                alias_map.setdefault(alias.casefold(), clean_name)
            # Wikify references to OTHER entities only.
            known.discard(clean_name)
            wikified = _wikify_entity_references(content, known)
            canonicalized = _canonicalize_wikilinks(wikified, alias_map)
            cleaned = _strip_self_wikilinks(canonicalized, clean_name)
            _atomic_write_text(path, cleaned)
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

    def _build_alias_map(self, *, exclude: str) -> Dict[str, str]:
        """Map alias-or-canonical-name (case-folded) -> canonical entity filename stem.

        Excludes one entity from the source set (used so an entity's own aliases don't rewrite
        wikilinks inside its own body).
        """
        alias_map: Dict[str, str] = {}
        for path in sorted(self.entities_dir.glob("*.md")):
            stem = path.stem
            if stem == exclude:
                continue
            alias_map[stem.casefold()] = stem
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            for alias in _frontmatter_aliases(text):
                key = alias.casefold()
                # First entity to claim a given alias wins; later entities don't override.
                alias_map.setdefault(key, stem)
        return alias_map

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

    def try_open_obsidian(self, *, register_vault: bool = True) -> bool:
        """Open the meeting directory in Obsidian and switch focus to it via the obsidian:// URI.

        Registration writes a single entry to ~/Library/Application Support/obsidian/obsidian.json.
        We never quit a running Obsidian and never modify or remove other vault entries — those
        were the hostile behaviors removed earlier. Pass register_vault=False to skip writing to
        obsidian.json (the URI switch will likely fail in that case, but `open -a Obsidian` will
        still bring the app forward).
        """
        if sys.platform != "darwin":
            say("Obsidian launch skipped: not macOS. Meeting directory: " + str(self.root))
            return False
        (self.root / ".obsidian").mkdir(exist_ok=True)
        # If the user "delete-and-restart"ed onto a vault path Obsidian still has open, the live
        # app will rewrite workspace.json with stale ghost-entity filenames after our reset.
        # Wipe again here, immediately before the URI switch, to win that race.
        self._reset_obsidian_workspace_cache()
        show_action_busy("Opening Obsidian vault...")
        app_code, app_error = _run_open_command(["open", "-a", "Obsidian", str(self.root)])
        uri_code: Optional[int] = None
        uri_error = ""
        vault_id: Optional[str] = None
        if register_vault:
            vault_id = self._register_obsidian_vault()
            if vault_id:
                # Wait briefly for Obsidian to come up before asking it to switch vaults.
                # Bounded poll: faster than a fixed 1s sleep when Obsidian was already running,
                # and gives slow cold-starts up to 3s before we try the URI.
                _wait_for_obsidian_ready(timeout=3.0)
                vault_uri = _obsidian_vault_file_uri(vault_id, self.graph_path.name)
                uri_code, uri_error = _run_open_command(["open", vault_uri])
        show_action_busy(None)
        # Success = either app open or URI switch worked. URI switch is what actually focuses
        # the new meeting vault when other Obsidian windows are already open.
        switched = uri_code == 0
        opened = app_code == 0 or switched
        if not opened:
            say("Could not open Obsidian. Meeting directory: " + str(self.root))
            self.append_event(
                {
                    "type": "obsidian.open_failed",
                    "vault_id": vault_id,
                    "app_open_returncode": app_code,
                    "app_open_error": app_error,
                    "uri_open_returncode": uri_code,
                    "uri_open_error": uri_error,
                    "uri_target": str(self.graph_path),
                }
            )
            return False
        if register_vault and not switched:
            # App opened but URI switch failed — Obsidian likely showed a previously-open vault.
            say(
                "Obsidian opened, but switching to this meeting vault failed. "
                "If you see an old meeting, click this vault in Obsidian's vault picker: "
                + str(self.root)
            )
        show_status("Switched Obsidian to vault" if switched else "Opened Obsidian")
        self.append_event(
            {
                "type": "obsidian.open_attempted",
                "vault_id": vault_id,
                "registered": bool(register_vault),
                "app_open_returncode": app_code,
                "uri_open_returncode": uri_code,
                "uri_target": str(self.graph_path),
            }
        )
        return True

    def _register_obsidian_vault(self) -> Optional[str]:
        """Add this vault to Obsidian's local config (opt-in). Never deletes other vaults."""
        vault_id = hashlib.sha256(str(self.root).encode("utf-8")).hexdigest()[:16]
        config_path = Path.home() / "Library" / "Application Support" / "obsidian" / "obsidian.json"
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            if config_path.exists():
                config = json.loads(config_path.read_text(encoding="utf-8"))
            else:
                config = {}
            vaults = config.setdefault("vaults", {})
            vaults[vault_id] = {
                "path": str(self.root),
                "ts": int(datetime.now().timestamp() * 1000),
                "open": True,
            }
            config_path.write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")
            self.append_event({"type": "obsidian.vault_registered", "vault_id": vault_id})
            return vault_id
        except (OSError, json.JSONDecodeError) as exc:
            self.append_event({"type": "obsidian.register_failed", "error": str(exc)})
            return None

    def finish(self) -> None:
        self.record_status("stopped")

    def pause(self) -> None:
        self.record_status("paused", "meeting paused; run uttergraph start to continue")


def _frontmatter_aliases(text: str) -> List[str]:
    """Pull the YAML frontmatter aliases list out of an entity file. Tolerant of formatting."""
    if not text.startswith("---"):
        return []
    try:
        end = text.index("\n---", 3)
    except ValueError:
        return []
    block = text[3:end]
    aliases: List[str] = []
    in_list = False
    for line in block.splitlines():
        stripped = line.strip()
        if stripped.startswith("aliases"):
            after = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            if after.startswith("[") and after.endswith("]"):
                inner = after[1:-1]
                aliases.extend(_parse_inline_alias_list(inner))
                in_list = False
            else:
                in_list = True
            continue
        if in_list:
            if stripped.startswith("- "):
                aliases.append(_clean_alias_value(stripped[2:]))
            elif stripped and not stripped.startswith("-"):
                in_list = False
    return [alias for alias in aliases if alias]


def _parse_inline_alias_list(inner: str) -> List[str]:
    parts = re.split(r",\s*", inner.strip())
    return [_clean_alias_value(part) for part in parts if part.strip()]


def _clean_alias_value(raw: str) -> str:
    raw = raw.strip()
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        raw = raw[1:-1]
    return raw.strip()


def _canonicalize_wikilinks(content: str, alias_map: Dict[str, str]) -> str:
    """Rewrite `[[Alias]]` and `[[Alias|display]]` to `[[Canonical]]` using *alias_map*.

    Leaves transclusion targets like `[[transcript#^seg-…]]` alone (those have a `#` separator).
    Leaves wikilinks whose target is already the canonical name unchanged.
    """
    if not alias_map:
        return content

    def _rewrite(match: re.Match) -> str:
        target = match.group(1).strip()
        display = match.group(2)
        if "#" in target:
            return match.group(0)
        canonical = alias_map.get(target.casefold())
        if canonical is None or canonical == target:
            return match.group(0)
        if display is None:
            # Preserve original-cased display text so the prose still reads naturally.
            return "[[" + canonical + "|" + target + "]]" if target.casefold() != canonical.casefold() else "[[" + canonical + "]]"
        return "[[" + canonical + "|" + display + "]]"

    return re.sub(r"\[\[([^\[\]\n]+?)(?:\|([^\[\]\n]+?))?\]\]", _rewrite, content)


def _strip_self_wikilinks(content: str, self_name: str) -> str:
    """Remove [[Self]] and [[Self|display]] inside the entity's own body. Keeps frontmatter."""
    if not self_name.strip():
        return content
    # Skip frontmatter so aliases lists with the self name aren't mangled.
    body_start = 0
    if content.startswith("---"):
        end = content.find("\n---", 3)
        if end != -1:
            body_start = end + len("\n---")
    head = content[:body_start]
    body = content[body_start:]
    pattern = re.compile(
        r"\[\[" + re.escape(self_name) + r"(?:\|([^\[\]\n]+?))?\]\]",
        flags=re.IGNORECASE,
    )

    def _unwrap(match: re.Match) -> str:
        display = match.group(1)
        return display if display is not None else self_name

    return head + pattern.sub(_unwrap, body)


def _wikify_entity_references(content: str, known_names: set[str]) -> str:
    """Wrap unbracketed mentions of known entity names with [[…]] in entity-file body sections.

    Skips:
      - YAML frontmatter (between the first pair of `---` delimiters).
      - The single H1 heading line (`# Entity Name`).
      - Fenced code blocks (``` … ```).
      - Substrings that are already inside `[[…]]`.
      - Substrings inside Obsidian transclusion targets like `[[transcript#^seg-…]]`.

    Idempotent: if every reference is already wikilinked, the output equals the input.
    Sorts names by length descending so that "AI Build-out" matches before "AI" would.
    """
    if not known_names:
        return content
    lines = content.splitlines(keepends=True)
    in_frontmatter = False
    frontmatter_done = False
    fenced = False
    h1_seen = False
    sorted_names = sorted((n for n in known_names if n.strip()), key=len, reverse=True)
    out: List[str] = []
    for line in lines:
        stripped = line.strip()
        # Track YAML frontmatter (only the first --- block at top of file).
        if not frontmatter_done and stripped == "---":
            if not in_frontmatter and not out:
                in_frontmatter = True
                out.append(line)
                continue
            if in_frontmatter:
                in_frontmatter = False
                frontmatter_done = True
                out.append(line)
                continue
        if in_frontmatter:
            out.append(line)
            continue
        if stripped.startswith("```"):
            fenced = not fenced
            out.append(line)
            continue
        if fenced:
            out.append(line)
            continue
        if not h1_seen and stripped.startswith("# "):
            h1_seen = True
            out.append(line)
            continue
        out.append(_wikify_line(line, sorted_names))
    return "".join(out)


def _wikify_line(line: str, sorted_names: List[str]) -> str:
    """Wrap whole-token mentions of any name in *sorted_names* with [[…]] unless already wrapped."""
    for name in sorted_names:
        pattern = re.compile(
            r"(?<!\[)(?<!\w)" + re.escape(name) + r"(?!\w)(?![^\[]*\]\])",
            flags=re.IGNORECASE,
        )
        # Only replace occurrences that are NOT already inside a [[…]] span.
        line = _replace_outside_wikilinks(line, pattern, name)
    return line


def _replace_outside_wikilinks(text: str, pattern: re.Pattern, replacement_name: str) -> str:
    """Run *pattern* against the parts of *text* that aren't inside [[…]]; wrap each match."""
    result: List[str] = []
    cursor = 0
    while cursor < len(text):
        bracket_start = text.find("[[", cursor)
        if bracket_start == -1:
            result.append(_apply_replace(text[cursor:], pattern, replacement_name))
            break
        result.append(_apply_replace(text[cursor:bracket_start], pattern, replacement_name))
        bracket_end = text.find("]]", bracket_start + 2)
        if bracket_end == -1:
            # Unclosed; leave the rest untouched.
            result.append(text[bracket_start:])
            break
        result.append(text[bracket_start : bracket_end + 2])
        cursor = bracket_end + 2
    return "".join(result)


def _apply_replace(segment: str, pattern: re.Pattern, replacement_name: str) -> str:
    def _wrap(match: re.Match) -> str:
        # Preserve the matched casing inside the alias-piped form so headings/relationships read naturally.
        matched = match.group(0)
        if matched == replacement_name:
            return "[[" + replacement_name + "]]"
        return "[[" + replacement_name + "|" + matched + "]]"

    return pattern.sub(_wrap, segment)


def _obsidian_vault_file_uri(vault_name: str, file_name: str) -> str:
    return "obsidian://open?vault=" + quote(vault_name, safe="") + "&file=" + quote(file_name, safe="")


def _wait_for_obsidian_ready(timeout: float) -> None:
    """Poll until Obsidian appears running on macOS, up to *timeout* seconds. Best-effort only."""
    if sys.platform != "darwin":
        return
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        code, output, _ = _run_command(
            ["osascript", "-e", 'application "Obsidian" is running'],
            timeout=1.0,
        )
        if code == 0 and output.strip().lower() == "true":
            return
        time.sleep(0.2)


def _empty_graph_memory() -> Dict[str, Any]:
    return {
        "schema": [],
        "canonical_entities": [],
        "active_threads": [],
        "do_not_create_nodes": [],
        "meeting_kind": None,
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


def _merge_meeting_kind(existing: Any, incoming: Any) -> Optional[Dict[str, Any]]:
    """Replace meeting_kind wholesale if incoming has a non-empty label; otherwise keep existing."""
    incoming_kind = _coerce_meeting_kind(incoming)
    if incoming_kind is not None:
        return incoming_kind
    return _coerce_meeting_kind(existing)


def _coerce_meeting_kind(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    label = str(value.get("label") or "").strip()
    if not label:
        return None
    node_types = [str(item).strip() for item in value.get("node_types") or [] if str(item).strip()]
    hubs = [safe_obsidian_name(str(item), fallback="").strip() for item in value.get("hubs") or []]
    hubs = [hub for hub in hubs if hub]
    return {"label": label, "node_types": node_types[:24], "hubs": hubs[:16]}


def _merge_canonical_entities(existing: Any, incoming: Any, limit: int) -> List[Dict[str, Any]]:
    """Merge existing + incoming canonical entries with LRU recency eviction.

    Entries touched by `incoming` move to the end of the ordered dict so they survive the
    [-limit:] cap. Without this, recently-mentioned canonicals could be evicted just because
    they were originally added long ago.
    """
    merged: Dict[str, set[str]] = {}
    if isinstance(existing, list):
        for item in existing:
            _add_canonical_entry(merged, item, touch=False)
    if isinstance(incoming, list):
        for item in incoming:
            _add_canonical_entry(merged, item, touch=True)
    results = [{"name": name, "aliases": sorted(aliases)} for name, aliases in merged.items()]
    return results[-limit:]


def _add_canonical_entry(merged: Dict[str, set[str]], item: Any, *, touch: bool) -> None:
    if not isinstance(item, dict):
        return
    name = safe_obsidian_name(str(item.get("name") or ""), fallback="").strip()
    if not name:
        return
    if touch and name in merged:
        # Re-insert so this entry counts as most-recently-mentioned for FIFO eviction.
        aliases = merged.pop(name)
        merged[name] = aliases
    aliases = merged.setdefault(name, set())
    raw_aliases = item.get("aliases")
    if isinstance(raw_aliases, list):
        for alias in raw_aliases:
            clean_alias = safe_obsidian_name(str(alias), fallback="").strip()
            if clean_alias and clean_alias.casefold() != name.casefold():
                aliases.add(clean_alias)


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
