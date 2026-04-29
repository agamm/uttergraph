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


BAD_OBSIDIAN_CHARS = re.compile(r"[#|^:\[\]]|%%")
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

    def entity_catalog(self, limit: int = 120) -> List[Dict[str, Any]]:
        """Return enriched entity metadata for grounding the next extraction.

        Each entry: {name, type, claims (latest 2), relationships (latest 4)}.
        Sorted by file mtime descending (most recently touched first), capped.
        """
        if not self.entities_dir.exists():
            return []
        paths = sorted(
            self.entities_dir.glob("*.md"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )[:limit]
        catalog: List[Dict[str, Any]] = []
        for path in paths:
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                continue
            entry = _parse_entity_markdown(name=path.stem, content=content)
            if entry is not None:
                catalog.append(entry)
        return catalog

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

    def append_action(self, task: str, evidence: Evidence) -> None:
        with self._lock:
            clean_task = short_text(task, limit=220).rstrip(".")
            line = f"- [ ] {clean_task}. Evidence: {evidence.ref}\n"
            current = self.actions_path.read_text(encoding="utf-8")
            if line in current:
                return
            with self.actions_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            show_action("Added action item: " + clean_task)
            self.append_event(
                {
                    "type": "action_item",
                    "task": clean_task,
                    "evidence": evidence.ref,
                    "source": evidence.source,
                }
            )

    def append_open_ended(self, note: str, evidence: Evidence) -> None:
        with self._lock:
            clean_note = short_text(note, limit=260).rstrip(".")
            if not clean_note:
                return
            line = f"- {clean_note}. Evidence: {evidence.ref}\n"
            current = self.open_ended_path.read_text(encoding="utf-8")
            if line in current:
                return
            with self.open_ended_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            self.append_event(
                {
                    "type": "open_ended_note",
                    "note": clean_note,
                    "evidence": evidence.ref,
                    "source": evidence.source,
                }
            )

    def write_summary(self, content: str) -> None:
        with self._lock:
            clean_content = content.strip()
            if not clean_content:
                return
            _atomic_write_text(self.summary_path, "# Summary\n\n" + clean_content + "\n")
            self.append_event({"type": "summary_written", "path": str(self.summary_path)})

    def write_research_request(self, query: str, evidence: Evidence) -> Path:
        with self._lock:
            name = safe_obsidian_name(short_text(query, limit=64), fallback="research-request")
            path = self.research_dir / (slugify(name, fallback="research-request") + ".md")
            content = (
                "---\n"
                "source: web\n"
                "status: pending\n"
                "---\n\n"
                f"# External Research Request: {name}\n\n"
                f"Requested from manual note. Evidence: {evidence.ref}\n\n"
                "No external facts have been fetched yet.\n"
            )
            if not path.exists():
                _atomic_write_text(path, content)
                show_status("Queued web research: " + short_text(query, limit=90))
            self.append_event(
                {
                    "type": "web_research",
                    "status": "pending",
                    "query": query,
                    "evidence": evidence.ref,
                    "path": str(path),
                    "source": "web",
                }
            )
            return path

    def upsert_entity_markdown(
        self,
        name: str,
        entity_type: str,
        evidence: Evidence,
        evidence_summary: str,
        source: str,
        aliases: Optional[Iterable[str]] = None,
        relationships: Optional[Iterable[Any]] = None,
        claims: Optional[Iterable[str]] = None,
    ) -> Path:
        with self._lock:
            clean_name = safe_obsidian_name(name)
            path = self.entities_dir / (clean_name + ".md")
            aliases = [safe_obsidian_name(alias) for alias in (aliases or []) if alias.strip()]
            relationships = _normalize_relationships(relationships or [])
            claims = [short_text(claim, limit=240).rstrip(".") for claim in (claims or []) if claim.strip()]
            evidence_line = f"- {evidence.ref} {short_text(evidence_summary)}"
            claim_lines = [f"- {claim}. Evidence: {evidence.ref}" for claim in claims if claim]
            relationship_lines = [
                f"- {relation} {wikilink(other)}. Evidence: {evidence.ref}"
                for other, relation in relationships
                if other != clean_name and relation
            ]

            if path.exists():
                content = path.read_text(encoding="utf-8")
                changed = False
                updated_content = self._append_aliases(content, aliases)
                if updated_content != content:
                    content = updated_content
                    changed = True
                if evidence.ref not in content:
                    content = self._append_to_section(content, "## Evidence", evidence_line)
                    changed = True
                for line in claim_lines:
                    if line not in content:
                        content = self._append_to_section(content, "## Claims", line)
                        changed = True
                for line in relationship_lines:
                    if line not in content:
                        content = self._append_to_section(content, "## Relationships", line)
                        changed = True
                if changed:
                    _atomic_write_text(path, content)
                    show_action("Updated entity [[" + clean_name + "]]")
            else:
                alias_block = "[]"
                if aliases:
                    alias_block = "\n" + "\n".join("  - " + alias for alias in aliases)
                rel_block = ""
                if relationship_lines:
                    rel_block = "\n".join(relationship_lines) + "\n"
                claim_block = ""
                if claim_lines:
                    claim_block = "\n".join(claim_lines) + "\n"
                _atomic_write_text(
                    path,
                    "---\n"
                    f"type: {entity_type}\n"
                    f"source: {source}\n"
                    "confidence: low\n"
                    f"aliases: {alias_block}\n"
                    "---\n\n"
                    f"# {clean_name}\n\n"
                    "## Evidence\n\n"
                    f"{evidence_line}\n\n"
                    "## Claims\n\n"
                    f"{claim_block}\n"
                    "## Relationships\n\n"
                    f"{rel_block}",
                )
                show_action("Created entity [[" + clean_name + "]]")

            graph_content = self.graph_path.read_text(encoding="utf-8")
            if not _graph_has_entity(graph_content, clean_name):
                graph_line = f"- {wikilink(clean_name)} ({entity_type}). Evidence: {evidence.ref}\n"
                with self.graph_path.open("a", encoding="utf-8") as handle:
                    handle.write(graph_line)

            self.append_event(
                {
                    "type": "upsert_entity_markdown",
                    "entity": clean_name,
                    "entity_type": entity_type,
                    "evidence": evidence.ref,
                    "source": source,
                    "path": str(path),
                }
            )
            return path

    def merge_entity(self, from_name: str, to_name: str, evidence: Evidence) -> None:
        with self._lock:
            source_name = self._resolve_entity_name(from_name)
            target_name = self._resolve_entity_name(to_name)
            if source_name.casefold() == target_name.casefold():
                return

            target_path = self.entities_dir / (target_name + ".md")
            entity_type = self._read_entity_type(target_path) or "entity"
            self.upsert_entity_markdown(
                name=target_name,
                entity_type=entity_type,
                evidence=evidence,
                evidence_summary=f"Manual correction: {source_name} is {target_name}.",
                source="manual",
                aliases=[source_name],
            )
            self._replace_wikilink_everywhere(source_name, target_name)
            source_path = self.entities_dir / (source_name + ".md")
            if source_path.exists():
                source_path.unlink()
            show_action("Merged entity [[" + source_name + "]] into [[" + target_name + "]]")
            self.append_event(
                {
                    "type": "merge_entity",
                    "from": source_name,
                    "to": target_name,
                    "evidence": evidence.ref,
                    "source": evidence.source,
                }
            )

    def _read_entity_type(self, path: Path) -> Optional[str]:
        if not path.exists():
            return None
        match = re.search(r"^type:\s*(.+?)\s*$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        if not match:
            return None
        return match.group(1).strip()

    def _resolve_entity_name(self, name: str) -> str:
        clean_name = safe_obsidian_name(name)
        for path in self.entities_dir.glob("*.md"):
            if path.stem.casefold() == clean_name.casefold():
                return path.stem
        return clean_name

    def _replace_wikilink_everywhere(self, from_name: str, to_name: str) -> None:
        old_link = wikilink(from_name)
        new_link = wikilink(to_name)
        for path in [self.graph_path, self.actions_path, self.open_ended_path, self.summary_path]:
            self._replace_text(path, old_link, new_link)
        for path in self.entities_dir.glob("*.md"):
            self._replace_text(path, old_link, new_link)

    def _replace_text(self, path: Path, old: str, new: str) -> None:
        if not path.exists():
            return
        content = path.read_text(encoding="utf-8")
        updated = content.replace(old, new)
        if updated != content:
            _atomic_write_text(path, updated)

    def _append_aliases(self, content: str, aliases: Iterable[str]) -> str:
        clean_aliases = [safe_obsidian_name(alias) for alias in aliases if alias.strip()]
        if not clean_aliases:
            return content
        existing = set(re.findall(r"^\s*-\s+(.+?)\s*$", content, flags=re.MULTILINE))
        additions = [alias for alias in clean_aliases if alias not in existing and alias not in content.splitlines()[:8]]
        if not additions:
            return content
        if "aliases: []" in content:
            alias_block = "aliases:\n" + "\n".join("  - " + alias for alias in additions)
            return content.replace("aliases: []", alias_block, 1)
        alias_match = re.search(r"^aliases:\s*\n((?:\s+- .+\n)*)", content, flags=re.MULTILINE)
        if alias_match:
            insert_at = alias_match.end()
            return content[:insert_at] + "".join("  - " + alias + "\n" for alias in additions) + content[insert_at:]
        return content.replace("---\n\n", "---\naliases:\n" + "".join("  - " + alias + "\n" for alias in additions) + "\n", 1)

    def _append_to_section(self, content: str, heading: str, line: str) -> str:
        if heading not in content:
            return content.rstrip() + f"\n\n{heading}\n\n{line}\n"
        marker = heading + "\n"
        index = content.index(marker) + len(marker)
        next_heading = content.find("\n## ", index)
        insert_at = len(content) if next_heading == -1 else next_heading
        section = content[index:insert_at]
        prefix = "" if section.endswith("\n") else "\n"
        return content[:insert_at] + prefix + line + "\n" + content[insert_at:]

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


def _graph_has_entity(content: str, name: str) -> bool:
    pattern = r"^-\s+\[\[" + re.escape(safe_obsidian_name(name)) + r"\]\]\s+\("
    return re.search(pattern, content, flags=re.MULTILINE) is not None


def _normalize_relationships(relationships: Iterable[Any]) -> List[tuple[str, str]]:
    normalized: List[tuple[str, str]] = []
    seen: set[str] = set()
    for item in relationships:
        if isinstance(item, dict):
            raw_target = str(item.get("target") or "").strip()
            raw_relation = str(item.get("relation") or "").strip()
        else:
            continue
        target = safe_obsidian_name(raw_target, fallback="").strip()
        relation = _safe_relationship_label(raw_relation)
        if not target or not relation:
            continue
        folded = target.casefold()
        if folded in seen:
            continue
        normalized.append((target, relation))
        seen.add(folded)
    return normalized


def _safe_relationship_label(value: str) -> str:
    clean = re.sub(r"\s+", " ", value.strip())
    clean = clean.replace("[[", "").replace("]]", "")
    clean = clean.strip(". ")
    return short_text(clean, limit=90).rstrip(".")


def _empty_graph_memory() -> Dict[str, Any]:
    return {
        "schema": [],
        "canonical_entities": [],
        "active_threads": [],
        "do_not_create_nodes": [],
    }


def _parse_entity_markdown(*, name: str, content: str) -> Optional[Dict[str, Any]]:
    type_match = re.search(r"^type:\s*(.+?)\s*$", content, flags=re.MULTILINE)
    entity_type = type_match.group(1).strip() if type_match else "entity"
    claims = _extract_section_bullets(content, "## Claims", limit=2, strip_evidence=True)
    relationships = _extract_section_bullets(content, "## Relationships", limit=4, strip_evidence=True)
    entry: Dict[str, Any] = {"name": name, "type": entity_type}
    if claims:
        entry["claims"] = claims
    if relationships:
        entry["relationships"] = relationships
    return entry


def _extract_section_bullets(content: str, heading: str, *, limit: int, strip_evidence: bool) -> List[str]:
    if heading not in content:
        return []
    start = content.index(heading) + len(heading)
    next_heading = content.find("\n## ", start)
    section = content[start:] if next_heading == -1 else content[start:next_heading]
    results: List[str] = []
    for line in section.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("- "):
            continue
        bullet = stripped[2:].strip()
        if strip_evidence:
            evidence_index = bullet.rfind(". Evidence:")
            if evidence_index != -1:
                bullet = bullet[:evidence_index].strip()
        if bullet:
            results.append(bullet)
            if len(results) >= limit:
                break
    return results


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
