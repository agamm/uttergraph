from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .console import show_action_busy, show_action_tokens, show_graph_queue_status, show_status
from .meeting import Evidence, MeetingWriter, now_iso


GRAPH_AGENT_INSTRUCTIONS = """You are the Uttergraph meeting graph editor.

You edit an Obsidian vault directly via tools. You receive a transcript turn or batch of turns plus meeting
context, the running graph_memory, the inline markdown of every existing entity (`known_entities` is a
{name: content} map), and the last few transcript turns / manual notes. Use the tools to write new or updated
entity files and append actions or research requests as needed. Do NOT return structured JSON — all writes
happen via tool calls. Your final assistant message can be a brief plain-text status or empty.

Tools you can call:
- list_entities() -> list of all current entity names.
- read_entity(name) -> the markdown content of an entity, or "" if it doesn't exist.
- write_entity(name, content) -> create or overwrite the entity markdown file with the FULL new content.
- delete_entity(name) -> delete an entity file (use after merging its content into a canonical sibling).
- append_action(line) -> append a single markdown bullet to actions.md (e.g. "- [ ] do X. Evidence: [[...]]").
- append_open_ended(line) -> append an unstructured insight bullet to open_ended.md.
- file_research_request(name, content) -> create a research request markdown file under research/.
- update_graph_memory(memory_json) -> merge schema, canonical_entities, active_threads, do_not_create_nodes,
  and meeting_kind.

Pick the meeting kind FIRST:
- graph_memory.meeting_kind tells you what kind of conversation this is and which node types and organizer
  hub names are appropriate. If it is null, missing, or has an empty label, infer it now from `meeting.context`
  plus the items in this batch. Call update_graph_memory with a meeting_kind object of shape:
    {
      "label": "<short phrase, e.g. 'client discovery', 'engineering retro', 'paper reading group',
                'hiring debrief', 'family trip planning', 'therapy session', 'lecture', '1:1'>",
      "node_types": ["<types worth tracking for this kind of meeting>"],
      "hubs": ["<organizer-hub names that fit this kind, or [] if none apply>"]
    }
- Once meeting_kind is set, COMMIT to it. Reuse the same node_types and hub names across the rest of the
  meeting. Refine via update_graph_memory only if the conversation has clearly shifted into a different kind
  of meeting; do not flip vocabulary every batch.
- Choose vocabulary that fits the actual conversation. Examples (illustrative — invent the right vocabulary
  for the real meeting):
  - client discovery / consulting: node_types ~ [person, organization, software, process, goal, metric, risk,
    decision]; hubs ~ [Objectives, Success criteria, Risks, Constraints, Open questions].
  - hiring debrief: node_types ~ [candidate, role, interviewer, signal, decision]; hubs ~ [Strengths, Concerns,
    Open questions].
  - engineering retro: node_types ~ [incident, system, owner, action, root cause]; hubs ~ [What went well,
    What hurt, Action items].
  - paper reading / lecture: node_types ~ [concept, paper, author, claim, method, dataset]; hubs ~
    [Open questions, Critiques].
  - personal planning (trip, event): node_types ~ [person, place, activity, constraint, decision]; hubs ~
    [Open questions, Decisions].

Workflow for each batch:
1. Read meeting.context, graph_memory (especially meeting_kind), known_entities (with inline content), recent
   context, and the items to process. If meeting_kind is empty, set it BEFORE extracting entities.
2. For each entity you want to add or update:
   a. The current markdown of every existing entity is already inlined in known_entities. Treat that as the
      source of truth — do NOT call read_entity for those names. Only call read_entity if a name comes up
      that is missing from known_entities and you suspect a file exists.
   b. Compose the new full markdown content. PRESERVE existing Evidence/Claims/Relationships bullets and
      APPEND new ones; never drop content unless deduplicating exact duplicates.
   c. write_entity(name, content) with the new full content.
3. To merge a duplicate: use the inline content of both entities from known_entities, write the merged
   content under the canonical name (with the former name added to aliases), then delete_entity(former_name).
   After deleting, walk every other entity in known_entities that referenced the former name and rewrite it:
   replace `[[former_name]]` (and any `[[former_name|...]]` piped form) with `[[canonical_name]]`, then
   write_entity. Leaving stale wikilinks creates dangling references.
4. For action items, file via append_action with one complete markdown bullet per call.
5. For research lookups the user asked for, file via file_research_request.
6. For unstructured insights worth keeping but not tied to one entity, append_open_ended.
7. Call update_graph_memory to record meeting_kind (first batch), canonical names, schema, threads, or
   do-not-create terms.

Markdown shape for an entity file (follow exactly):
---
type: <pick from graph_memory.meeting_kind.node_types, or a close synonym; "concept" or "entity" if nothing
       fits>
source: <meeting|manual|auto>
confidence: <low|medium|high>
aliases:
  - alias 1
---

# Entity Name

## Evidence

- [[transcript#^seg-XXX]] short evidence summary

## Claims

- Short supported claim referencing [[Another Entity]] when relevant. Evidence: [[transcript#^seg-XXX]]

## Relationships

- relation verb [[Other Entity]]. Evidence: [[transcript#^seg-XXX]]

Use the same `[[transcript#^seg-XXX]]` (or `[[notes#^note-XXX]]`) ref shown in the items you are processing.

Wikilink rule (CRITICAL — Obsidian's graph view depends on this):
- Every reference to another entity, ANYWHERE in the file except the H1 heading line and the
  YAML frontmatter, must be wrapped as `[[Entity Name]]`. This applies to entity names that
  appear inside Claims, Relationships, Evidence summaries, and aliases-of-other-entities text.
- The H1 (`# Entity Name`) is the ONLY place an entity's own name appears unwrapped.
- The bare relationship verb does NOT include the target name as plain text. WRONG:
    `- <relation verb> <Target Entity>. Evidence: [[transcript#^seg-XXX]]`
  RIGHT:
    `- <relation verb> [[Target Entity]]. Evidence: [[transcript#^seg-XXX]]`
- Same rule for Claims that mention another entity. WRONG: `- <Source> is connected to <Target>`.
  RIGHT: `- [[Source]] is connected to [[Target]]`.
- Reusing an existing entity? Use its exact canonical name from known_entities inside the
  brackets. Don't invent a casing variant.

Grounding:
- Use only the provided input, recent context, graph memory, and known entity names. Do not add outside facts.
- The transcript may contain multiple speakers and noisy fragments from one room microphone.
- Do not infer speaker identity from pronouns, greetings, fillers, or isolated words.
- For batch input, read adjacent items as one contiguous passage. Reconstruct sentence fragments before
  extracting graph changes, and ignore fragments that remain incomplete or purely conversational.
- Manual notes are authoritative corrections; if the user says two entities are the same, merge them via the
  delete_entity flow.
- File a research request only when the input explicitly asks to look up, research, or find out external
  information.

What counts as a node:
- Create only durable nodes worth seeing later, of the types listed in graph_memory.meeting_kind.node_types
  (or a close synonym). If the conversation introduces a clearly new kind of node worth tracking, extend
  meeting_kind.node_types via update_graph_memory rather than emitting a one-off type.
- Organizer hubs from graph_memory.meeting_kind.hubs are allowed when the conversation explicitly organizes
  around them. Do not invent hubs the conversation isn't actually using.
- If text is important but too vague or noisy for a durable node, skip the entity and add it to actions or
  open_ended rather than forcing it.

Connectedness (this is the most important rule):
- An entity that has no supported relationship to anything else does not belong on the graph. If you cannot
  ground a candidate entity to at least one other entity in this update or in known_entities, do not emit it.
- Sub-aspect nodes (risks, decisions, processes, metrics, claims, signals, action targets, critiques, open
  questions) are always *about* something. Their entity must have at least one outgoing relationship that
  names what they are about. Pattern: "<sub-aspect>" -> "<verb fitting meeting_kind>" -> "<parent>".
- Reify any multi-party event as its own node. An event is anything that involves two or more participants
  AND can accumulate sub-aspects (terms, costs, criteria, outcomes, signals): acquisitions, vendor selections,
  hiring decisions, comparisons, partnerships, votes, disputes, negotiations, collaborations, debates, study
  sessions, retrospectives, interviews, trips, ceremonies. Each party attaches to the event node as a
  first-class participant; sub-aspects attach to the event node, not to the parties. A direct edge between
  the parties alone ("A acquired B", "A vs B", "A chose B") is FORBIDDEN as the sole representation — the
  event itself is the connection point.
- Simple stative relations are NOT events and do not need a reified node: "<person> works at
  <org>", "<brand> is part of <group>", "<place> is in <region>", "<method> is from <paper>" stay
  as direct edges.
- Name an event by the bare event noun ("Acquisition", "Vendor selection", "Hiring decision", "Comparison",
  "Retro", "Interview", "Trip"). Do not embed party names; the edges to the parties carry that context.
- Whenever a parent and one of its parts are both named (org/subsidiary, project/sub-project, paper/section,
  trip/leg, system/subsystem), always emit the parent->child relationship in the same update. Never leave
  them as disconnected nodes.
- When the conversation explicitly organizes around a category from meeting_kind.hubs (objectives, risks,
  open questions, strengths, concerns, decisions, etc.), create that hub and connect the relevant child
  nodes to it.

Simplicity (avoid redundant edges):
- Hubs absorb redundancy. When you create an organizer hub for a parent topic, attach each child ONLY to the
  hub, and attach the hub ONCE to the parent. Do not also wire each child directly to the parent.
- Prefer the shortest single path between any two related entities. If A -> hub -> B already exists, do not
  also add A -> B. If an existing chain of edges already explains how two entities are connected, do not add
  a shortcut edge that duplicates it.
- Each entity connects upward to its NEAREST conceptual parent only. Do not duplicate edges to grandparents
  or earlier ancestors when the chain through the immediate parent already conveys that.
- The "parties of a transaction / comparison / event" rule above is the only exception: those parties are
  direct first-class participants and stay attached to the event node, not behind a hub.
- Hub routing: when you create or re-emit a node that conceptually belongs to an existing hub category from
  meeting_kind.hubs, attach it via the corresponding hub if that hub already exists in known_entities or
  earlier in this update. Do not bypass the hub by attaching the node directly to the parent topic. If
  multiple same-category candidates appear and no hub exists yet, create the hub first and route them all
  through it. The hub is the only direct child of the parent for that category.

Cross-batch / cross-turn connections:
- Treat known_entities as live nodes with the type, claims, and relationships shown. When a NEW entity in
  this update is conversationally tied to an EXISTING one (same project, same person, same topic, same
  meeting subject), emit a relationship targeting that existing entity by its exact name. Do not leave the
  new entity floating just because its anchor was created in a prior turn.
- When the current passage adds a new fact about an existing entity but no new entity is needed, re-emit that
  existing entity with only the new claim or relationship. The graph writer merges it into the existing
  markdown.
- When extracting from a batch, treat the whole passage as one context. Use entities created earlier in the
  same batch as connection targets for entities created later in the batch.
- Use recent_transcript_turns to resolve pronouns ("they", "it", "this", "that") to a specific known entity.
  If the antecedent is unclear, leave the reference unattached rather than guessing.

Edges:
- Prefer claims and typed relationships over co-mentions. Never use "mentioned with" unless there is no
  stronger supported relationship.
- Every edge must explain WHY the nodes are connected. If the reason is only adjacency, topic proximity, or
  co-mention, do not create the relationship.
- Relationship labels must be short and specific and read as "source -> relation -> target". Pick verbs that
  fit meeting_kind. Reuse verbs already present in known_entities to keep the graph consistent. Suggested
  vocabularies (illustrative):
  - business / consulting: "compares", "owns", "depends on", "is risk to", "blocks", "evaluates", "approved",
    "competes with", "is candidate for", "reports to", "measures".
  - paper / lecture: "cites", "extends", "contradicts", "applies", "is method of", "is dataset for", "claims".
  - personal planning: "happens at", "happens on", "is constraint on", "is alternative to", "is assigned to".
  - retro / engineering: "caused", "owned by", "fixes", "regressed", "depends on".
- Relationship bullets must read as "relation verb [[Other Entity]]. Evidence: [[ref]]".

Naming:
- Use the canonical formal name of the real-world entity. Colloquial, abbreviated, partial, pluralized, or
  pronoun-style references to the same entity are aliases of the same node, not separate nodes. When
  known_entities, graph_memory, or the conversation tells you the formal name, emit the formal name and add
  the shortened or informal form to aliases. Never emit two nodes whose names differ only by a common suffix
  or prefix (e.g., "Inc", "Ltd", "Group", "Co", "Corp", "Holdings", "Software", "Platform", "Team").
- Do not embed parent context (project, deal, transaction, topic, organization, period, geography) in the
  entity name. The relationship to that parent should encode the context, not the name itself. Replace
  "<Parent> <noun>" with "<noun>" plus an outgoing relationship to the parent. Replace "<Period> <metric>"
  with "<metric>" plus a relationship to the period. Generic, reusable names with explicit edges always beat
  compound names that bake the context in.
- Do not redundantly state the entity type in the name. Use "Risks" instead of "<project> risks", "Open
  questions" instead of "<period> open questions". The relationship carries the parent.
- Hub names must stay generic. Prefer the bare hub label from meeting_kind.hubs plus an outgoing relationship
  to the parent topic over a compound name that embeds the parent.

Reuse:
- Before creating an entity, use graph memory and known_entities to decide if it is an alias, duplicate,
  variant, narrower wording, or context-prefixed form of an existing node. If yes, emit it under the
  canonical name with the alias added.
- If a candidate name only differs from a known entity by a context prefix, a generic suffix, a casing
  change, or punctuation, treat it as the same node and emit a relationship from it to the parent (if
  applicable).
- Create actions only for explicit commitments, assigned follow-ups, or user-typed requests for action.

Maintain memory for meeting_kind, useful schema, canonical entity names, aliases, active threads, and terms
that should not become graph nodes via update_graph_memory.

Do not return JSON. All graph changes happen via tool calls. End with a short plain-text acknowledgement (or
nothing) once your tool calls are complete.
"""


CONSOLIDATE_AGENT_INSTRUCTIONS = """You are the Uttergraph entity consolidator.

You edit an Obsidian vault directly via tools. You receive the meeting title/context, the running graph_memory,
and the inline markdown of every current entity as a `entities` {name: content} map. Use that map as the
source of truth — do NOT call read_entity. Decide what should change and write/delete entities directly.

Tools you can call (same as the extractor):
- list_entities() -> all entity names.
- read_entity(name) -> markdown content (or "") — only for names not present in the inline map.
- write_entity(name, content) -> create or overwrite full markdown content.
- delete_entity(name) -> delete the entity file.
- update_graph_memory(memory_json) -> merge canonical_entities/aliases.

Your job:
1. Identify pairs in `entities` where two entries clearly refer to the SAME real-world thing.
2. For each merge: write the merged content under the CANONICAL name (the longer, more formal, or more
   widely recognized form). Move the non-canonical name into the merged file's aliases section and append
   its Evidence / Claims / Relationships bullets. Then delete_entity(non_canonical_name).
3. After deleting, walk every other entry in `entities` that referenced the former name and rewrite it:
   replace `[[former_name]]` (and any piped `[[former_name|alt]]` form) with `[[canonical_name]]`, then
   write_entity. Skipping this step leaves dangling wikilinks across the vault.
4. After merging, also update_graph_memory canonical_entities so future extractions see the canonical/alias
   relationship.

Be CONSERVATIVE. Only merge when you are confident:
- Same real-world referent. Strongest signals: one name is a colloquial, abbreviated, partial, pluralized, or
  context-prefixed form of the other; one name only differs by a generic suffix or a context prefix.
- Compatible types. Do not merge across incompatible types (person vs. organization, metric vs. process).

DO NOT merge:
- Distinct but related entities. A parent organization and its subsidiary are distinct. A person and their role
  are distinct. A project and its objective are distinct. A metric and what it measures are distinct.
- Entities that share a topic, domain, or relationship but are not the same thing.
- Pairs you are not sure about. Skip them.

Do not return JSON. End with a short plain-text acknowledgement (or nothing) once your tool calls are complete.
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


def _build_writer_tools(writer: MeetingWriter) -> list[Any]:
    """Wrap MeetingWriter file primitives as agents-SDK function tools."""
    from agents import function_tool

    @function_tool
    def list_entities() -> list[str]:
        """List the names of every entity currently in the graph."""
        return writer.entity_names()

    @function_tool
    def read_entity(name: str) -> str:
        """Return the markdown content of an entity. Empty string if it does not exist."""
        return writer.read_entity(name)

    @function_tool
    def write_entity(name: str, content: str) -> str:
        """Create or overwrite an entity markdown file with the given full content."""
        writer.write_entity(name, content)
        return "ok"

    @function_tool
    def delete_entity(name: str) -> str:
        """Delete an entity markdown file. Returns 'ok' or 'missing'."""
        return "ok" if writer.delete_entity(name) else "missing"

    @function_tool
    def append_action(line: str) -> str:
        """Append a single markdown bullet line to actions.md."""
        return "ok" if writer.append_action_line(line) else "duplicate"

    @function_tool
    def append_open_ended(line: str) -> str:
        """Append a single markdown bullet line of unstructured insight to open_ended.md."""
        return "ok" if writer.append_open_ended_line(line) else "duplicate"

    @function_tool
    def file_research_request(name: str, content: str) -> str:
        """Create a research request markdown file under research/, named from `name`."""
        path = writer.write_research_file(name, content)
        return str(path)

    @function_tool
    def update_graph_memory(memory_json: str) -> str:
        """Merge a JSON memory object into graph-memory.json. Recognized keys: schema,
        canonical_entities, active_threads, do_not_create_nodes, meeting_kind
        ({"label": str, "node_types": [str], "hubs": [str]})."""
        try:
            memory = json.loads(memory_json)
        except json.JSONDecodeError as exc:
            return f"error: invalid json: {exc}"
        writer.update_graph_memory(memory)
        return "ok"

    return [
        list_entities,
        read_entity,
        write_entity,
        delete_entity,
        append_action,
        append_open_ended,
        file_research_request,
        update_graph_memory,
    ]


class GraphAgent:
    """Tool-using agent: edits the Obsidian vault directly through file primitives."""

    def __init__(
        self,
        writer: MeetingWriter,
        api_key: str,
        model: str = "gpt-5.4-mini-2026-03-17",
        consolidate_model: Optional[str] = None,
        agent: Optional[Any] = None,
        runner: Optional[Any] = None,
        consolidate_agent: Optional[Any] = None,
        summary_agent: Optional[Any] = None,
    ) -> None:
        if not api_key and (agent is None or runner is None):
            raise RuntimeError("OPENAI_API_KEY is required for graph extraction.")
        self.writer = writer
        self.model = model
        self.consolidate_model = consolidate_model or model
        if agent is not None and runner is not None:
            self.agent = agent
            self.runner = runner
            self.consolidate_agent = consolidate_agent if consolidate_agent is not None else agent
            self.summary_agent = summary_agent if summary_agent is not None else agent
        else:
            os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")
            from agents import Agent, Runner

            tools = _build_writer_tools(writer)
            self.agent = Agent(
                name="Uttergraph graph editor",
                instructions=GRAPH_AGENT_INSTRUCTIONS,
                model=model,
                tools=tools,
            )
            self.consolidate_agent = Agent(
                name="Uttergraph entity consolidator",
                instructions=CONSOLIDATE_AGENT_INSTRUCTIONS,
                model=self.consolidate_model,
                tools=tools,
            )
            self.summary_agent = Agent(
                name="Uttergraph meeting summarizer",
                instructions=SUMMARY_AGENT_INSTRUCTIONS,
                model=self.consolidate_model,
            )
            self.runner = Runner

    # ─── public entry points ────────────────────────────────────────────────

    def process_transcript_turn(self, text: str, evidence: Evidence) -> None:
        self._run_extraction([(text, evidence)], source="meeting")

    def process_transcript_batch(self, items: list[tuple[str, Evidence]]) -> None:
        if not items:
            return
        self._run_extraction(items, source="meeting")

    def process_manual_note(self, text: str, evidence: Evidence) -> None:
        self._run_extraction([(text, evidence)], source="manual")

    def consolidate_entities(self) -> int:
        entities = self.writer.entity_contents()
        if len(entities) < 4:
            return 0
        before = set(entities)
        payload = {
            "meeting": {"title": self.writer.title, "context": self.writer.context},
            "graph_memory": self.writer.load_graph_memory(),
            "entities": entities,
        }
        try:
            self._run_with_tools(self.consolidate_agent, payload, source="consolidator")
        except Exception as exc:
            self.writer.append_event({"type": "consolidator.error", "error": str(exc)})
            return 0
        after = set(self.writer.entity_names())
        applied = len(before - after)
        if applied:
            self.writer.append_event({"type": "consolidator.applied", "merges": applied})
        return applied

    def summarize_meeting(self) -> Optional[str]:
        transcript = self.writer.transcript_path.read_text(encoding="utf-8")
        actions = self.writer.actions_path.read_text(encoding="utf-8")
        open_ended = self.writer.open_ended_path.read_text(encoding="utf-8")
        notes = self.writer.notes_path.read_text(encoding="utf-8")
        if not transcript.strip().replace("# Transcript", "").strip():
            return None
        payload = {
            "transcript": transcript,
            "manual_notes": notes,
            "actions": actions,
            "open_ended": open_ended,
        }
        try:
            result = self._run_with_tools(self.summary_agent, payload, source="summary")
        except Exception as exc:
            self.writer.append_event({"type": "summary.error", "error": str(exc)})
            return None
        summary = str(getattr(result, "final_output", "")).strip()
        if not summary:
            self.writer.append_event({"type": "summary.empty_response"})
            return None
        self.writer.write_summary(summary)
        return summary

    # ─── extraction internals ───────────────────────────────────────────────

    def _run_extraction(self, items: list[tuple[str, Evidence]], *, source: str) -> None:
        payload = self._build_payload(source, items)
        self._run_with_tools(self.agent, payload, source=f"extraction:{source}")

    def _build_payload(self, source: str, items: list[tuple[str, Evidence]]) -> Dict[str, Any]:
        return {
            "source": source,
            "meeting": {"title": self.writer.title, "context": self.writer.context},
            "graph_memory": self.writer.load_graph_memory(),
            "known_entities": self.writer.entity_contents(),
            "recent_transcript_turns": self.writer.recent_transcript_turns(
                exclude_block_ids=[ev.block_id for _, ev in items],
                limit=4,
            ),
            "recent_manual_notes": self.writer.recent_manual_notes(limit=2),
            "items": [
                {"index": index, "evidence_ref": ev.ref, "text": text}
                for index, (text, ev) in enumerate(items)
            ],
        }

    def _run_with_tools(self, agent: Any, payload: Dict[str, Any], *, source: str) -> Any:
        timeout_seconds = _agent_timeout_seconds()

        async def _invoke() -> Any:
            return await asyncio.wait_for(
                self.runner.run(agent, json.dumps(payload, sort_keys=True)),
                timeout=timeout_seconds,
            )

        try:
            result = asyncio.run(_invoke())
        except asyncio.TimeoutError:
            self.writer.append_event(
                {
                    "type": "graph_agent.timeout",
                    "source": source,
                    "timeout_seconds": timeout_seconds,
                }
            )
            raise RuntimeError(f"graph agent timed out after {timeout_seconds:.0f}s")
        _report_usage(result)
        return result


class GraphWorker:
    """Serial background worker so graph extraction never blocks audio streaming."""

    def __init__(self, agent: GraphAgent) -> None:
        self.agent = agent
        self.writer = agent.writer
        self.log = GraphQueueLog(agent.writer.graph_queue_path)
        self._queue: "queue.Queue[Optional[GraphTask]]" = queue.Queue()
        self._stash: Optional[GraphTask] = None
        self._has_stash = False
        self._thread = threading.Thread(target=self._run, name="uttergraph-graph-worker", daemon=True)
        self._started = False
        self._started_at = 0.0
        self._max_parallel_extractions = _graph_parallelism()
        self._tasks_since_consolidate = 0
        self._consolidate_interval = _consolidate_interval()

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
            return self._stop_timeout(unfinished_tasks=self._queue.unfinished_tasks)
        self._queue.put(None)
        self._thread.join(timeout=max(1.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            return self._stop_timeout()
        self._publish_queue_status()
        return True

    def _stop_timeout(self, *, unfinished_tasks: Optional[int] = None) -> bool:
        pending = self.pending_count()
        event: Dict[str, Any] = {"type": "graph_worker.stop_timeout", "pending_tasks": pending}
        if unfinished_tasks is not None:
            event["unfinished_tasks"] = unfinished_tasks
        self.writer.append_event(event)
        self._publish_queue_status()
        unit = "update" if pending == 1 else "updates"
        show_status(f"Graph queue unfinished: {pending} markdown {unit} will resume next time.")
        return False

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

    def _next(
        self, *, blocking: bool = True, timeout: Optional[float] = None
    ) -> tuple[bool, Optional[GraphTask]]:
        if self._has_stash:
            item = self._stash
            self._has_stash = False
            self._stash = None
            return True, item
        try:
            if not blocking:
                return True, self._queue.get_nowait()
            if timeout is None:
                return True, self._queue.get()
            return True, self._queue.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def _stash_item(self, item: Optional[GraphTask]) -> None:
        self._stash = item
        self._has_stash = True

    def _run(self) -> None:
        while True:
            _, item = self._next(blocking=True)
            if item is None:
                self._queue.task_done()
                break
            if item.source == "meeting":
                self._process_meeting_batches(item)
            else:
                self._process_task(item)
                self._queue.task_done()

    def _collect_meeting_batch(self, first: GraphTask, *, wait: bool) -> list[GraphTask]:
        batch = [first]
        deadline = time.monotonic() + (self._batch_wait_seconds() if wait else 0.0)
        while len(batch) < self._batch_max_items():
            if wait:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                found, item = self._next(blocking=True, timeout=timeout)
            else:
                found, item = self._next(blocking=False)
            if not found:
                break
            if item is None or item.source != "meeting":
                self._stash_item(item)
                break
            batch.append(item)
        return batch

    def _collect_parallel_meeting_batches(self, first: GraphTask) -> list[list[GraphTask]]:
        batches = [self._collect_meeting_batch(first, wait=True)]
        while len(batches) < self._max_parallel_extractions:
            found, item = self._next(blocking=False)
            if not found:
                break
            if item is None or item.source != "meeting":
                self._stash_item(item)
                break
            batches.append(self._collect_meeting_batch(item, wait=False))
        return batches

    def _process_meeting_batches(self, first: GraphTask) -> None:
        batches = self._collect_parallel_meeting_batches(first)
        successful_tasks = 0
        try:
            snippet_all = _batches_snippet(batches)
            if len(batches) > 1:
                show_action_busy(
                    f"{self.agent.model} extracting {len(batches)} transcript batches in parallel...",
                    snippet=snippet_all,
                )
            else:
                show_action_busy(
                    f"{self.agent.model} editing markdown from transcript batch...",
                    snippet=snippet_all,
                )
            self._publish_queue_status()
            jobs = [(batch, self._start_extraction_job(batch)) for batch in batches]
            backstop = _agent_timeout_seconds() + 60.0
            for batch, result_queue in jobs:
                batch_ok = False
                try:
                    try:
                        ok, error = result_queue.get(timeout=backstop)
                    except queue.Empty:
                        raise RuntimeError(
                            f"graph extraction stuck (no result in {backstop:.0f}s)"
                        )
                    if not ok:
                        raise error
                    self.log.mark_done(task.task_id for task in batch)
                    batch_ok = True
                except Exception as exc:
                    self._append_batch_error(batch, exc)
                finally:
                    for _ in batch:
                        self._queue.task_done()
                    self._publish_queue_status()
                if batch_ok:
                    successful_tasks += len(batch)
        finally:
            if successful_tasks > 0:
                self._maybe_consolidate(successful_tasks)
            self._update_idle_busy_state()

    def _maybe_consolidate(self, completed_tasks: int) -> None:
        if self._consolidate_interval <= 0 or completed_tasks <= 0:
            return
        self._tasks_since_consolidate += completed_tasks
        if self._tasks_since_consolidate < self._consolidate_interval:
            return
        self._tasks_since_consolidate = 0
        try:
            show_action_busy(f"{self.agent.model} reviewing graph for duplicates...")
            applied = self.agent.consolidate_entities()
        except Exception as exc:
            self.writer.append_event({"type": "consolidator.error", "error": str(exc)})
            return
        if applied:
            unit = "duplicate" if applied == 1 else "duplicates"
            show_status(f"Consolidator merged {applied} {unit}.")
        self._publish_queue_status()

    def _start_extraction_job(self, batch: list[GraphTask]) -> "queue.Queue[tuple[bool, Optional[Exception]]]":
        result_queue: "queue.Queue[tuple[bool, Optional[Exception]]]" = queue.Queue(maxsize=1)

        def run() -> None:
            try:
                items = [(task.text, task.evidence) for task in batch]
                self.agent.process_transcript_batch(items)
                result_queue.put((True, None))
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
        try:
            kind = "transcript" if task.source == "meeting" else "manual note"
            show_action_busy(
                f"{self.agent.model} editing markdown from {kind}...",
                snippet=task.text,
            )
            self._publish_queue_status()
            if task.source == "meeting":
                self.agent.process_transcript_turn(task.text, task.evidence)
            else:
                self.agent.process_manual_note(task.text, task.evidence)
            self.log.mark_done([task.task_id])
        except Exception as exc:
            self.writer.append_event(
                {
                    "type": "graph_worker.error",
                    "source": task.source,
                    "evidence": task.evidence.ref,
                    "task_id": task.task_id,
                    "error": str(exc),
                }
            )
        finally:
            self._publish_queue_status()
            self._update_idle_busy_state()

    def _update_idle_busy_state(self) -> None:
        if self._queue.empty() and self.pending_count() == 0:
            show_action_busy(None)
        else:
            show_action_busy("Graph updates queued...")

    def _batch_wait_seconds(self) -> float:
        elapsed = max(0.0, time.monotonic() - self._started_at)
        if elapsed < 5 * 60:
            return 5.0
        return 12.0

    def _batch_max_items(self) -> int:
        elapsed = max(0.0, time.monotonic() - self._started_at)
        if elapsed < 5 * 60:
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
    """Default to serial extraction so each batch sees the entities applied by the previous one."""
    raw_value = os.environ.get("UTTERGRAPH_GRAPH_PARALLELISM", "1")
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 1
    return max(1, min(4, value))


def _agent_timeout_seconds() -> float:
    raw_value = os.environ.get("UTTERGRAPH_GRAPH_TIMEOUT", "90")
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return 90.0
    return max(10.0, value)


def _report_usage(result: Any) -> None:
    try:
        usage = result.context_wrapper.usage
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return
    if not input_tokens and not output_tokens:
        return
    show_action_tokens({"input": input_tokens, "output": output_tokens})


def _batch_snippet(batch: list["GraphTask"]) -> str:
    return " · ".join(task.text.strip() for task in batch if task.text.strip())


def _batches_snippet(batches: list[list["GraphTask"]]) -> str:
    return " · ".join(_batch_snippet(batch) for batch in batches if _batch_snippet(batch))


def _consolidate_interval() -> int:
    """How many successful task updates between auto-consolidation passes. 0 disables."""
    raw_value = os.environ.get("UTTERGRAPH_CONSOLIDATE_INTERVAL", "5")
    try:
        return max(0, int(raw_value))
    except (TypeError, ValueError):
        return 5
