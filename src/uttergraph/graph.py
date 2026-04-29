from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .console import show_action_busy, show_graph_queue_status, show_status
from .meeting import Evidence, MeetingWriter, now_iso, safe_obsidian_name, short_text


GRAPH_AGENT_INSTRUCTIONS = """You are the Uttergraph meeting graph writer.

Write a sparse, useful Obsidian graph from the provided transcript turn or manual note.

Grounding:
- Use only the provided input, graph memory, and known entities. Do not add outside facts.
- The transcript may contain multiple speakers and noisy fragments from one room microphone.
- Do not infer speaker identity from pronouns, greetings, fillers, or isolated words.
- For batch input, read adjacent items as one contiguous passage. Reconstruct sentence fragments before extracting
  graph changes, and ignore fragments that remain incomplete or purely conversational.
- Manual notes are authoritative corrections; if the user says two entities are the same, merge them.
- Web research is only for explicit lookup/research requests and must be returned as research_queries.

Graph design:
- Create only durable nodes worth seeing later: actors, organizations, products, projects, tools, decisions,
  risks, goals, metrics, processes, major events, and major concepts.
- Organizer hubs are allowed when they make the graph easier to reason with than literal topic nodes. Prefer hubs
  such as Objectives, Success criteria, Value levers, Constraints, Risks, Options, or Open questions when the
  transcript is explicitly organizing around them.
- If text is important but too vague or noisy for a durable node, skip the entity rather than forcing one.
- Prefer a central event/decision/concept node for multi-party relationships. Connect participants to that hub
  with role labels instead of also creating duplicate direct pairwise edges.
- For corporate transactions, keep transaction structure and company structure distinct when supported:
  acquirer -> transaction, transaction -> acquired company, holding company -> brand/subsidiary, brand/subsidiary
  -> transaction. Do not flatten all transaction participants into one hub when an ownership/brand layer is stated.
- When the conversation asks what should be maximized or measured, create an Objectives or Success criteria hub.
  Put the specific goal as a claim on that hub, then connect revenue, cost, risk, timeline, defensibility, and
  other value levers to the hub.
- Prefer claims and typed relationships over co-mentions. Never use "mentioned with" unless there is no stronger
  supported relationship.
- Every edge must explain why the nodes are connected. If the reason is only adjacency, topic proximity, or
  co-mention, do not create the relationship.
- Relationship labels must be short and specific, reading as "source entity -> relation -> target entity".
- Relationships must be structured objects with both target and relation; never return bare relationship strings.
- Before creating an entity, use graph memory and known entities to decide if it is an alias, duplicate, metric
  variant, or narrower wording of an existing node.
- Create actions only for explicit commitments, assigned follow-ups, or user-typed requests for action.

Maintain memory for useful schema, canonical entity names, aliases, active threads, and terms that should not
become graph nodes.
Return JSON only with this shape:
{
  "memory": {
    "schema": ["short useful node/claim patterns for this conversation"],
    "canonical_entities": [{"name": "Canonical name", "aliases": ["variant"]}],
    "active_threads": ["important thread"],
    "do_not_create_nodes": ["vague or noisy term"]
  },
  "entities": [
    {
      "name": "Entity name",
      "type": "person|organization|software|process|goal|metric|risk|decision|event|concept|entity",
      "aliases": ["optional alias"],
      "relationships": [
        {"target": "Other entity name", "relation": "short supported relationship label"}
      ],
      "claims": ["short supported claim with useful relationship verbs"],
      "evidence_summary": "short supported claim",
      "evidence_index": 0
    }
  ],
  "merges": [
    {"from": "incorrect or duplicate entity", "to": "canonical entity", "evidence_index": 0}
  ],
  "actions": [{"text": "task text", "evidence_index": 0}],
  "research_queries": [{"query": "external lookup requested by the user", "evidence_index": 0}]
}

For single-item input, evidence_index is optional.
For batch input with an "items" array, set evidence_index to the most relevant item index.
Use research_queries only when the input explicitly asks to look up, research, or find out external information.
Do not use research_queries just because a named company, product, regulation, or person appears.
"""


SUMMARY_AGENT_INSTRUCTIONS = """You are the Uttergraph meeting summarizer.

Summarize only from the provided meeting files. Do not add outside facts.
Ignore operational CLI notes such as "stop recording", "quit", "exit", or "pause".
Return concise markdown with exactly these sections:

## What We Talked About
- 2-5 bullets grouped by topic.

## Action Items
- Use existing action items if provided, otherwise infer only explicit next steps.

## Insights
- 1-4 useful observations, uncertainties, risks, or decisions from the meeting.
"""


@dataclass(frozen=True)
class GraphTask:
    task_id: str
    source: str
    text: str
    evidence: Evidence


@dataclass(frozen=True)
class ExtractedGraphUpdate:
    update: Dict[str, Any]
    source: str
    default_text: str
    default_evidence: Evidence
    items: list[tuple[str, Evidence]]


class GraphQueueLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._loaded = False
        self._queued: Dict[str, Dict[str, Any]] = {}
        self._done: set[str] = set()
        self._order: list[str] = []

    def enqueue(self, task: GraphTask) -> bool:
        with self._lock:
            self._ensure_loaded_locked()
            if task.task_id in self._done or task.task_id in self._queued:
                return False
            event = {
                "type": "queued",
                "task_id": task.task_id,
                "source": task.source,
                "text": task.text,
                "evidence": _evidence_to_dict(task.evidence),
            }
            self._queued[task.task_id] = event
            self._order.append(task.task_id)
        self._append(event)
        return True

    def mark_done(self, task_ids: Iterable[str]) -> None:
        for task_id in task_ids:
            with self._lock:
                self._ensure_loaded_locked()
                self._done.add(task_id)
            self._append({"type": "done", "task_id": task_id})

    def pending_tasks(self) -> list[GraphTask]:
        with self._lock:
            self._ensure_loaded_locked()
            tasks = []
            for task_id in self._order:
                if task_id in self._done:
                    continue
                event = self._queued.get(task_id)
                if event is None:
                    continue
                tasks.append(
                    GraphTask(
                        task_id=task_id,
                        source=str(event.get("source") or "meeting"),
                        text=str(event.get("text") or ""),
                        evidence=_evidence_from_dict(event.get("evidence")),
                    )
                )
            return tasks

    def pending_count(self) -> int:
        return len(self.pending_tasks())

    def _append(self, event: Dict[str, Any]) -> None:
        payload = dict(event)
        payload.setdefault("created_at", now_iso())
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(event.get("task_id") or "")
            if not task_id:
                continue
            if event.get("type") == "queued":
                if task_id not in self._queued:
                    self._order.append(task_id)
                self._queued[task_id] = event
            elif event.get("type") == "done":
                self._done.add(task_id)


class GraphAgent:
    """OpenAI-backed graph extractor that applies local file side effects."""

    def __init__(
        self,
        writer: MeetingWriter,
        api_key: str,
        model: str = "gpt-5.5",
        agent: Optional[Any] = None,
        runner: Optional[Any] = None,
    ) -> None:
        if not api_key and (agent is None or runner is None):
            raise RuntimeError("OPENAI_API_KEY is required for graph extraction.")
        self.writer = writer
        self.model = model
        if agent is not None and runner is not None:
            self.agent = agent
            self.runner = runner
        else:
            os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")
            from agents import Agent, Runner

            self.agent = Agent(
                name="Uttergraph graph writer",
                instructions=GRAPH_AGENT_INSTRUCTIONS,
                model=model,
            )
            self.runner = Runner

    def process_transcript_turn(self, text: str, evidence: Evidence) -> None:
        self._process(text, evidence, source="meeting")

    def process_transcript_batch(self, items: list[tuple[str, Evidence]]) -> None:
        extracted = self.extract_transcript_batch(items)
        if extracted is not None:
            self.apply_extracted_update(extracted)

    def extract_transcript_batch(self, items: list[tuple[str, Evidence]]) -> Optional[ExtractedGraphUpdate]:
        if not items:
            return None
        if len(items) == 1:
            text, evidence = items[0]
            update = self._extract_graph_update(text=text, source="meeting", evidence=evidence)
            return ExtractedGraphUpdate(
                update=update,
                source="meeting",
                default_text=text,
                default_evidence=evidence,
                items=items,
            )
        update = self._extract_graph_update_batch(source="meeting", items=items)
        combined_text = "\n".join(text for text, _ in items)
        return ExtractedGraphUpdate(
            update=update,
            source="meeting",
            default_text=combined_text,
            default_evidence=items[0][1],
            items=items,
        )

    def apply_extracted_update(self, extracted: ExtractedGraphUpdate) -> None:
        self._apply_update(
            update=extracted.update,
            source=extracted.source,
            default_text=extracted.default_text,
            default_evidence=extracted.default_evidence,
            items=extracted.items,
        )

    def process_manual_note(self, text: str, evidence: Evidence) -> None:
        self._process(text, evidence, source="manual")

    def _process(self, text: str, evidence: Evidence, source: str) -> None:
        if source == "manual" and self._apply_manual_merge_note(text, evidence):
            return
        update = self._extract_graph_update(text=text, source=source, evidence=evidence)
        self._apply_update(
            update=update,
            source=source,
            default_text=text,
            default_evidence=evidence,
            items=[(text, evidence)],
        )

    def _apply_update(
        self,
        *,
        update: Dict[str, Any],
        source: str,
        default_text: str,
        default_evidence: Evidence,
        items: list[tuple[str, Evidence]],
    ) -> None:
        self.writer.update_graph_memory(update.get("memory"))
        for merge in update.get("merges", []):
            if not isinstance(merge, dict):
                continue
            from_name = str(merge.get("from", "")).strip()
            to_name = str(merge.get("to", "")).strip()
            if from_name and to_name:
                evidence = self._evidence_for_update_item(merge, default_evidence, items)
                self.writer.merge_entity(from_name, to_name, evidence)

        planned_entities = []
        for entity in update.get("entities", []):
            if not isinstance(entity, dict):
                continue
            raw_name = str(entity.get("name", "")).strip()
            if not raw_name:
                continue
            evidence = self._evidence_for_update_item(entity, default_evidence, items)
            text = self._text_for_update_item(entity, default_text, items)
            raw_aliases = self._clean_string_list(entity.get("aliases"))
            claims = self._clean_string_list(entity.get("claims"))
            name = self._canonical_entity_name(raw_name)
            if not name:
                summary = str(entity.get("evidence_summary") or short_text(text))
                self.writer.append_open_ended(summary, evidence)
                continue
            planned_entities.append((entity, name, evidence, text, raw_aliases, claims))

        valid_relationship_targets = {
            name.casefold(): name
            for name in self.writer.entity_names()
        }
        for _, name, _, _, _, _ in planned_entities:
            valid_relationship_targets[name.casefold()] = name

        for entity, name, evidence, text, raw_aliases, claims in planned_entities:
            aliases = list(raw_aliases)
            raw_name = str(entity.get("name", "")).strip()
            if safe_obsidian_name(raw_name) != name:
                aliases.append(raw_name)
            relationships = self._clean_relationships(
                value=entity.get("relationships"),
                text=text,
                valid_relationship_targets=valid_relationship_targets,
                current_name=name,
            )
            self.writer.upsert_entity_markdown(
                name=name,
                entity_type=self._clean_type(entity.get("type")),
                evidence=evidence,
                evidence_summary=str(entity.get("evidence_summary") or short_text(text)),
                source=source,
                aliases=aliases,
                relationships=relationships,
                claims=claims,
            )

        for action, evidence in self._clean_text_entries(update.get("actions"), default_evidence, items, "text"):
            self.writer.append_action(action, evidence)

        for query, evidence in self._clean_text_entries(update.get("research_queries"), default_evidence, items, "query"):
            self.writer.write_research_request(query, evidence)

    def _apply_manual_merge_note(self, text: str, evidence: Evidence) -> bool:
        clean = re.sub(r"\s+", " ", text.strip())
        merge_match = re.search(r"\bmerge\s+(.+?)\s+with\s+(.+?)(?:,|\.|$)", clean, re.IGNORECASE)
        if merge_match:
            from_name = merge_match.group(1).strip()
            to_name = merge_match.group(2).strip()
            only_match = re.search(r"\bonly\s+(.+?)\s+(?:is\s+)?real\b", clean, re.IGNORECASE)
            if only_match:
                candidate = only_match.group(1).strip()
                if candidate:
                    to_name = candidate
            self.writer.merge_entity(from_name, to_name, evidence)
            return True

        is_match = re.match(
            r"\s*([A-Za-z][A-Za-z0-9 ._'’-]{0,80}?)\s+(?:is|means|=)\s+([A-Za-z][A-Za-z0-9 ._'’-]{0,80}?)(?:,|\s+fix\b|\.|$)",
            clean,
            re.IGNORECASE,
        )
        if is_match and re.search(r"\b(fix|merge|same|actually|real)\b", clean, re.IGNORECASE):
            self.writer.merge_entity(is_match.group(1).strip(), is_match.group(2).strip(), evidence)
            return True
        return False

    def summarize_meeting(self) -> Optional[str]:
        transcript = self.writer.transcript_path.read_text(encoding="utf-8")
        actions = self.writer.actions_path.read_text(encoding="utf-8")
        open_ended = self.writer.open_ended_path.read_text(encoding="utf-8")
        notes = self.writer.notes_path.read_text(encoding="utf-8")
        if not transcript.strip().replace("# Transcript", "").strip():
            return None
        from agents import Agent

        agent = Agent(
            name="Uttergraph meeting summarizer",
            instructions=SUMMARY_AGENT_INSTRUCTIONS,
            model=self.model,
        )
        payload = {
            "transcript": transcript,
            "manual_notes": notes,
            "actions": actions,
            "open_ended": open_ended,
        }
        result = asyncio.run(self.runner.run(agent, json.dumps(payload, sort_keys=True)))
        summary = str(getattr(result, "final_output", "")).strip()
        if not summary:
            self.writer.append_event({"type": "summary.empty_response"})
            return None
        self.writer.write_summary(summary)
        return summary

    def _extract_graph_update(self, text: str, source: str, evidence: Evidence) -> Dict[str, Any]:
        user_payload = {
            "source": source,
            "evidence_ref": evidence.ref,
            "graph_memory": self.writer.load_graph_memory(),
            "known_entities": self.writer.entity_names(),
            "text": text,
        }
        return self._run_graph_agent(user_payload, source)

    def _extract_graph_update_batch(self, source: str, items: list[tuple[str, Evidence]]) -> Dict[str, Any]:
        user_payload = {
            "source": source,
            "graph_memory": self.writer.load_graph_memory(),
            "known_entities": self.writer.entity_names(),
            "items": [
                {
                    "index": index,
                    "evidence_ref": evidence.ref,
                    "text": text,
                }
                for index, (text, evidence) in enumerate(items)
            ],
        }
        return self._run_graph_agent(user_payload, source)

    def _run_graph_agent(self, user_payload: Dict[str, Any], source: str) -> Dict[str, Any]:
        result = asyncio.run(
            self.runner.run(
                self.agent,
                json.dumps(user_payload, sort_keys=True),
            )
        )
        output_text = str(getattr(result, "final_output", "")).strip()
        if not output_text:
            self.writer.append_event({"type": "graph_agent.empty_response", "source": source})
            return {"entities": [], "actions": [], "research_queries": []}
        try:
            parsed = json.loads(output_text)
        except json.JSONDecodeError as exc:
            self.writer.append_event(
                {
                    "type": "graph_agent.invalid_json",
                    "error": str(exc),
                    "source": source,
                    "output": output_text[:1000],
                }
            )
            return {"entities": [], "actions": [], "research_queries": []}
        if not isinstance(parsed, dict):
            return {"entities": [], "actions": [], "research_queries": []}
        return parsed

    def _evidence_for_update_item(
        self,
        value: Dict[str, Any],
        default_evidence: Evidence,
        items: list[tuple[str, Evidence]],
    ) -> Evidence:
        index = self._evidence_index(value)
        if index is None or index < 0 or index >= len(items):
            return default_evidence
        return items[index][1]

    def _text_for_update_item(
        self,
        value: Dict[str, Any],
        default_text: str,
        items: list[tuple[str, Evidence]],
    ) -> str:
        index = self._evidence_index(value)
        if index is None or index < 0 or index >= len(items):
            return default_text
        return items[index][0]

    def _evidence_index(self, value: Dict[str, Any]) -> Optional[int]:
        raw = value.get("evidence_index")
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    def _clean_text_entries(
        self,
        value: Any,
        default_evidence: Evidence,
        items: list[tuple[str, Evidence]],
        key: str,
    ) -> list[tuple[str, Evidence]]:
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
            return []
        results = []
        for item in value:
            if isinstance(item, dict):
                text = str(item.get(key) or item.get("text") or item.get("query") or "").strip()
                evidence = self._evidence_for_update_item(item, default_evidence, items)
            else:
                text = str(item).strip()
                evidence = default_evidence
            if text:
                results.append((text, evidence))
        return results

    def _clean_type(self, value: Any) -> str:
        allowed = {
            "person",
            "organization",
            "software",
            "process",
            "goal",
            "metric",
            "risk",
            "decision",
            "event",
            "concept",
            "entity",
        }
        clean = str(value or "entity").strip().lower()
        return clean if clean in allowed else "entity"

    def _clean_string_list(self, value: Any) -> List[str]:
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
            return []
        results = []
        for item in value:
            text = str(item).strip()
            if text:
                results.append(text)
        return results

    def _clean_relationships(
        self,
        *,
        value: Any,
        text: str,
        valid_relationship_targets: dict[str, str],
        current_name: str,
    ) -> list[dict[str, str]]:
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
            return []
        relationships: list[dict[str, str]] = []
        seen_targets: set[str] = set()
        for item in value:
            if isinstance(item, dict):
                raw_target = str(item.get("target") or "").strip()
                relation = str(item.get("relation") or "").strip()
            else:
                continue
            if not relation:
                continue
            canonical = self._canonical_entity_name(raw_target)
            target = valid_relationship_targets.get(canonical.casefold()) if canonical else None
            if not target or target == current_name:
                continue
            folded_target = target.casefold()
            if folded_target in seen_targets:
                continue
            relationship = {"target": target}
            if relation:
                relationship["relation"] = relation
            relationships.append(relationship)
            seen_targets.add(folded_target)
            if len(relationships) >= 4:
                break
        return relationships

    def _canonical_entity_name(self, raw_name: str) -> str:
        name = safe_obsidian_name(raw_name)
        if not name or len(name) > 120:
            return ""
        return name


class GraphWorker:
    """Serial background worker so graph extraction never blocks audio streaming."""

    def __init__(self, agent: GraphAgent) -> None:
        self.agent = agent
        self.writer = agent.writer
        self.log = GraphQueueLog(agent.writer.graph_queue_path)
        self._queue: "queue.Queue[Optional[GraphTask]]" = queue.Queue()
        self._deferred: list[Optional[GraphTask]] = []
        self._thread = threading.Thread(target=self._run, name="uttergraph-graph-worker", daemon=True)
        self._started = False
        self._started_at = 0.0
        self._max_parallel_extractions = _graph_parallelism()

    def start(self) -> None:
        self._started = True
        self._started_at = time.monotonic()
        for task in self.log.pending_tasks():
            self._queue.put(task)
        self._thread.start()
        self._publish_queue_status()

    def stop(self, timeout: float = 300.0) -> bool:
        if not self._started:
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.1)
        if self._queue.unfinished_tasks:
            pending = self.pending_count()
            self.writer.append_event(
                {
                    "type": "graph_worker.stop_timeout",
                    "unfinished_tasks": self._queue.unfinished_tasks,
                    "pending_tasks": pending,
                }
            )
            self._publish_queue_status()
            show_status(
                f"Graph queue unfinished: {pending} markdown update"
                + ("s" if pending != 1 else "")
                + " will resume next time."
            )
            return False
        self._queue.put(None)
        self._thread.join(timeout=max(1.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            pending = self.pending_count()
            self.writer.append_event({"type": "graph_worker.stop_timeout", "pending_tasks": pending})
            self._publish_queue_status()
            show_status(
                f"Graph queue unfinished: {pending} markdown update"
                + ("s" if pending != 1 else "")
                + " will resume next time."
            )
            return False
        self._publish_queue_status()
        return True

    def pending_count(self) -> int:
        return self.log.pending_count()

    def process_transcript_turn(self, text: str, evidence: Evidence) -> None:
        show_action_busy("Queued markdown update...")
        self._enqueue("meeting", text, evidence)

    def process_manual_note(self, text: str, evidence: Evidence) -> None:
        show_action_busy("Queued manual-note markdown update...")
        self._enqueue("manual", text, evidence)

    def _enqueue(self, source: str, text: str, evidence: Evidence) -> None:
        task = GraphTask(
            task_id=source + ":" + evidence.block_id,
            source=source,
            text=text,
            evidence=evidence,
        )
        if self.log.enqueue(task):
            self._queue.put(task)
            self._publish_queue_status()

    def _publish_queue_status(self) -> None:
        show_graph_queue_status(self.pending_count())

    def _run(self) -> None:
        while True:
            item = self._get_next_item()
            if item is None:
                self._queue.task_done()
                break
            if item.source == "meeting":
                self._process_meeting_batches(item)
                continue
            self._process_task(item)
            self._queue.task_done()

    def _get_next_item(self) -> Optional[GraphTask]:
        if self._deferred:
            return self._deferred.pop(0)
        return self._queue.get()

    def _try_get_next_item(self) -> tuple[bool, Optional[GraphTask]]:
        if self._deferred:
            return True, self._deferred.pop(0)
        try:
            return True, self._queue.get_nowait()
        except queue.Empty:
            return False, None

    def _wait_for_next_item(self, timeout: float) -> tuple[bool, Optional[GraphTask]]:
        if self._deferred:
            return True, self._deferred.pop(0)
        try:
            return True, self._queue.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def _defer_item(self, item: Optional[GraphTask]) -> None:
        self._deferred.append(item)

    def _collect_meeting_batch(self, first: GraphTask, *, wait: bool) -> list[GraphTask]:
        batch = [first]
        deadline = time.monotonic() + self._batch_wait_seconds() if wait else time.monotonic()
        while len(batch) < self._batch_max_items():
            if wait:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                found, item = self._wait_for_next_item(timeout)
            else:
                found, item = self._try_get_next_item()
            if not found:
                break
            if item is None:
                self._defer_item(item)
                break
            if item.source != "meeting":
                self._defer_item(item)
                break
            batch.append(item)
        return batch

    def _collect_parallel_meeting_batches(self, first: GraphTask) -> list[list[GraphTask]]:
        batches = [self._collect_meeting_batch(first, wait=True)]
        while len(batches) < self._max_parallel_extractions:
            found, item = self._try_get_next_item()
            if not found:
                break
            if item is None:
                self._defer_item(item)
                break
            if item.source != "meeting":
                self._defer_item(item)
                break
            batches.append(self._collect_meeting_batch(item, wait=False))
        return batches

    def _process_meeting_batches(self, first: GraphTask) -> None:
        batches = self._collect_parallel_meeting_batches(first)

        try:
            if len(batches) > 1:
                show_action_busy(
                    self.agent.model + " extracting "
                    + str(len(batches))
                    + " transcript batches in parallel..."
                )
            else:
                show_action_busy(self.agent.model + " editing markdown from transcript batch...")
            self._publish_queue_status()
            jobs = [(batch, self._start_extraction_job(batch)) for batch in batches]
            for batch, result_queue in jobs:
                try:
                    ok, result = result_queue.get()
                    if not ok:
                        raise result
                    extracted = result
                    show_action_busy(self.agent.model + " applying markdown update...")
                    self.agent.apply_extracted_update(extracted)
                    self.log.mark_done(task.task_id for task in batch)
                except Exception as exc:
                    self._append_batch_error(batch, exc)
                finally:
                    for _ in batch:
                        self._queue.task_done()
                    self._publish_queue_status()
        finally:
            if self._queue.empty() and self.pending_count() == 0:
                show_action_busy(None)
            else:
                show_action_busy("Graph updates queued...")

    def _start_extraction_job(self, batch: list[GraphTask]) -> "queue.Queue[tuple[bool, Any]]":
        result_queue: "queue.Queue[tuple[bool, Any]]" = queue.Queue(maxsize=1)

        def run() -> None:
            try:
                items = [(task.text, task.evidence) for task in batch]
                result_queue.put((True, self.agent.extract_transcript_batch(items)))
            except Exception as exc:
                result_queue.put((False, exc))

        thread = threading.Thread(target=run, name="uttergraph-graph-extract", daemon=True)
        thread.start()
        return result_queue

    def _append_batch_error(self, batch: list[GraphTask], exc: Exception) -> None:
        for task in batch:
            self.writer.append_event(
                {
                    "type": "graph_worker.error",
                    "source": task.source,
                    "evidence": task.evidence.ref,
                    "task_id": task.task_id,
                    "error": str(exc),
                }
            )

    def _process_task(self, task: GraphTask) -> None:
        source = task.source
        text = task.text
        evidence = task.evidence
        try:
            if source == "meeting":
                show_action_busy(self.agent.model + " editing markdown from transcript...")
            else:
                show_action_busy(self.agent.model + " editing markdown from manual note...")
            self._publish_queue_status()
            if source == "meeting":
                self.agent.process_transcript_turn(text, evidence)
            else:
                self.agent.process_manual_note(text, evidence)
            self.log.mark_done([task.task_id])
        except Exception as exc:
            self.writer.append_event(
                {
                    "type": "graph_worker.error",
                    "source": source,
                    "evidence": evidence.ref,
                    "task_id": task.task_id,
                    "error": str(exc),
                }
            )
        finally:
            self._publish_queue_status()
            if self._queue.empty() and self.pending_count() == 0:
                show_action_busy(None)
            else:
                show_action_busy("Graph updates queued...")

    def _batch_wait_seconds(self) -> float:
        elapsed = max(0.0, time.monotonic() - self._started_at)
        if elapsed < 5 * 60:
            return 2.0
        if elapsed < 20 * 60:
            return 8.0
        return 20.0

    def _batch_max_items(self) -> int:
        elapsed = max(0.0, time.monotonic() - self._started_at)
        if elapsed < 5 * 60:
            return 4
        if elapsed < 20 * 60:
            return 8
        return 16


def _evidence_to_dict(evidence: Evidence) -> Dict[str, str]:
    return {
        "source": evidence.source,
        "block_id": evidence.block_id,
        "ref": evidence.ref,
        "summary": evidence.summary,
    }


def _evidence_from_dict(value: Any) -> Evidence:
    if not isinstance(value, dict):
        return Evidence(source="meeting", block_id="", ref="", summary="")
    return Evidence(
        source=str(value.get("source") or "meeting"),
        block_id=str(value.get("block_id") or ""),
        ref=str(value.get("ref") or ""),
        summary=str(value.get("summary") or ""),
    )


def _graph_parallelism() -> int:
    raw_value = os.environ.get("UTTERGRAPH_GRAPH_PARALLELISM", "2")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 2
    return max(1, min(4, value))
