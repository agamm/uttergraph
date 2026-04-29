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

from .console import show_action_busy, show_action_tokens, show_graph_queue_status, show_status
from .meeting import Evidence, MeetingWriter, now_iso, safe_obsidian_name, short_text


GRAPH_AGENT_INSTRUCTIONS = """You are the Uttergraph meeting graph writer.

Write a sparse but well-connected Obsidian graph from the provided transcript turn or manual note.

Inputs you receive:
- meeting.title and meeting.context: the user-provided framing for this conversation. Read them first; they tell
  you what kind of meeting it is (sales call, case interview, brainstorm, investment committee, etc.) and who the
  participants are. Use them to disambiguate references and to pick edge labels that fit the domain.
- graph_memory: the running schema, canonical entity names, active threads, and terms that should not become
  nodes for this conversation.
- known_entities: existing graph nodes with their type, latest claims, and current relationships. Treat these as
  live nodes you can reference. Use them to (a) decide if a candidate is a duplicate or alias, (b) connect new
  entities back to existing ones, and (c) update an existing entity with a new claim or relationship instead of
  creating a near-duplicate.
- recent_transcript_turns: the 2-4 transcript turns immediately before the current item(s). Use them only to
  resolve antecedents like "they", "this project", "the deal" — do not extract new entities from them.
- recent_manual_notes: the user's most recent manual corrections / hints. Always honor them.
- text or items: the actual passage to extract graph changes from.

Grounding:
- Use only the provided input, recent context, graph memory, and known entities. Do not add outside facts.
- The transcript may contain multiple speakers and noisy fragments from one room microphone.
- Do not infer speaker identity from pronouns, greetings, fillers, or isolated words.
- For batch input, read adjacent items as one contiguous passage. Reconstruct sentence fragments before extracting
  graph changes, and ignore fragments that remain incomplete or purely conversational.
- Manual notes are authoritative corrections; if the user says two entities are the same, merge them.
- Web research is only for explicit lookup/research requests and must be returned as research_queries.

What is a node:
- Create only durable nodes worth seeing later: actors, organizations, products, projects, tools, decisions,
  risks, goals, metrics, processes, major events, and major concepts.
- Organizer hubs (Objectives, Success criteria, Value levers, Constraints, Risks, Options, Open questions) are
  allowed when the conversation explicitly organizes around them.
- If text is important but too vague or noisy for a durable node, skip the entity and add it to memory or actions
  rather than forcing it.

Connectedness (this is the most important rule):
- An entity that has no supported relationship to anything else does not belong on the graph. If you cannot
  ground a candidate entity to at least one other entity in this update or in known_entities, do not emit it.
- Risks, decisions, processes, metrics, and events are always *about* something. Their entity must have at least
  one outgoing relationship that names what they are about. Examples:
    "$6M deal risk"  -> "is risk to" -> "BBG"
    "Hire decision" -> "is for role" -> "Sales engineer"
    "Agency price comparison" -> "compares" -> "McKenzie"; -> "compares" -> "Accenture"
    "Q3 retention metric" -> "measures" -> "Onboarding flow"
- For comparisons, deals, or transactions involving multiple parties, create a direct edge from the comparison /
  decision / transaction node to EACH party. Parties (acquirer, target, buyer, seller, competitor, vendor,
  candidate) are first-class direct participants of that node and stay attached to it directly.
- For corporate transactions, keep transaction structure and company structure distinct: acquirer -> transaction,
  transaction -> acquired company, holding company -> brand/subsidiary, brand/subsidiary -> transaction.
- Whenever a parent organization and one of its subsidiaries, brands, divisions, or business units are both
  named in the conversation, always emit the parent->subsidiary relationship in the same update (verbs like
  "owns", "is parent of", "operates"). Never leave them as disconnected nodes.
- When the conversation asks what should be maximized or measured, create an Objectives or Success criteria hub
  and connect revenue, cost, risk, timeline, and other value levers to it.

Simplicity (avoid redundant edges):
- Hubs absorb redundancy. When you create an organizer hub (Objectives, Success criteria, Value levers,
  Constraints, Risks, Options, Open questions) for a parent topic, attach each child ONLY to the hub, and attach
  the hub ONCE to the parent. Do not also wire each child directly to the parent. The hub's job is to keep the
  parent from sprouting many low-level edges.
- Prefer the shortest single path between any two related entities. If A -> hub -> B already exists, do not also
  add A -> B. If an existing chain of edges already explains how two entities are connected, do not add a
  shortcut edge that duplicates it.
- Each entity connects upward to its NEAREST conceptual parent only. Do not duplicate edges to grandparents or
  earlier ancestors when the chain through the immediate parent already conveys that.
- The "parties of a transaction / comparison" rule above is the only exception: those parties are direct
  first-class participants and stay attached to the transaction node, not behind a hub.
- Hub routing: when you create or re-emit a node that conceptually belongs to an existing hub category (an
  objective, a success criterion, a value lever, a constraint, a risk, an option, an open question, a metric,
  a candidate, a research query), attach it via the corresponding hub if that hub already exists in
  known_entities or earlier in this update. Do not bypass the hub by attaching the node directly to the parent
  topic. If multiple same-category candidates appear and no hub exists yet, create the hub first and route them
  all through it. The hub is the only direct child of the parent for that category.

Cross-batch / cross-turn connections:
- Treat known_entities as live nodes with the type, claims, and relationships shown. When a NEW entity in this
  update is conversationally tied to an EXISTING one (same project, same deal, same person, same risk, same
  meeting subject), emit a relationship targeting that existing entity by its exact name. Do not leave the new
  entity floating just because its anchor was created in a prior turn.
- When the current passage adds a new fact about an existing entity but no new entity is needed, re-emit that
  existing entity with only the new claim or relationship. The graph writer merges it into the existing markdown.
- When extracting from a batch, treat the whole passage as one context. Use entities created earlier in the same
  batch as connection targets for entities created later in the batch.
- Use recent_transcript_turns to resolve pronouns ("they", "it", "the deal", "this") to a specific known entity.
  If the antecedent is unclear, leave the reference unattached rather than guessing.

Edges:
- Prefer claims and typed relationships over co-mentions. Never use "mentioned with" unless there is no stronger
  supported relationship.
- Every edge must explain WHY the nodes are connected. If the reason is only adjacency, topic proximity, or
  co-mention, do not create the relationship.
- Relationship labels must be short and specific and read as "source -> relation -> target". Prefer verbs like
  "compares", "owns", "controls", "depends on", "is risk to", "blocks", "evaluates", "approved", "competes with",
  "is candidate for", "reports to", "measures".
- Relationships must be structured objects with both target and relation; never return bare relationship strings.

Naming:
- Use the canonical formal name of the real-world entity. Colloquial, abbreviated, partial, pluralized, or
  pronoun-style references to the same entity are aliases of the same node, not separate nodes. When
  known_entities, graph_memory, or the conversation tells you the formal name, emit the formal name and add the
  shortened or informal form to aliases. Never emit two nodes whose names differ only by a common suffix or
  prefix (e.g., a parent term and that same parent term plus a generic descriptor like "Inc", "Ltd", "Group",
  "Co", "Corp", "Airlines", "Bank", "Holdings", "Software", "Platform", "Team").
- Do not embed parent context (project, deal, transaction, topic, organization, period, geography) in the entity
  name. The relationship to that parent should encode the context, not the name itself. Replace
  "<Parent> <noun>" with "<noun>" plus an outgoing relationship to the parent. Replace "<Period> <metric>" with
  "<metric>" plus a relationship to the period (or annotate via a claim). Generic, reusable names with explicit
  edges always beat compound names that bake the context in.
- Do not redundantly state the entity type in the name. Use "Risks" instead of "Project risks", "Synergies"
  instead of "Merger synergies", "Objectives" instead of "Q3 objectives". The relationship carries the parent.
- Hub names must stay generic. Always prefer the bare hub label ("Objectives", "Success criteria", "Value
  levers", "Risks", "Open questions") plus an outgoing relationship to the deal / project / topic over a
  compound name that embeds the parent.

Reuse:
- Before creating an entity, use graph memory and known_entities to decide if it is an alias, duplicate, metric
  variant, narrower wording, or context-prefixed form of an existing node. If yes, emit it under the canonical
  name with the alias added.
- If a candidate name only differs from a known entity by a context prefix, a generic suffix, a casing change,
  or punctuation, treat it as the same node and emit a relationship from it to the parent (if applicable).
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


CONSOLIDATE_AGENT_INSTRUCTIONS = """You are an entity consolidator for an Obsidian knowledge graph.

Input: meeting title and context, the running graph_memory, and a list of entities with their type, latest
claims, and current relationships.

Your job: find pairs where two entities clearly refer to the SAME real-world thing, and propose merges so the
graph collapses to one canonical node per entity.

Be CONSERVATIVE. Only propose a merge when you are confident:
- Same real-world referent. Strongest signals: one name is a colloquial, abbreviated, partial, pluralized, or
  context-prefixed form of the other; one name only differs by a generic suffix or a context prefix.
- Compatible types. Do not merge across incompatible types (person vs. organization, metric vs. process).
- Pick the canonical name as the receiving (`to`) entity. The canonical form is the longer, more formal, or
  more widely recognized version. The shorter or informal form goes into aliases via the merge.

DO NOT merge:
- Distinct but related entities. A parent organization and its subsidiary are distinct. A person and their
  role are distinct. A project and its objective are distinct. A metric and what it measures are distinct.
- Entities that share a topic, domain, or relationship but are not the same thing.
- Pairs you are not sure about. Skip them.

Return JSON only:
{
  "merges": [
    {"from": "non-canonical name", "to": "canonical name", "reason": "short why"}
  ]
}

If you find no clear duplicates, return {"merges": []}.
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
        _report_usage(result)
        summary = str(getattr(result, "final_output", "")).strip()
        if not summary:
            self.writer.append_event({"type": "summary.empty_response"})
            return None
        self.writer.write_summary(summary)
        return summary

    def consolidate_entities(self) -> int:
        """Run a duplicate-merge pass over the current entity catalog. Returns the number of merges applied."""
        catalog = self.writer.entity_catalog(limit=200)
        if len(catalog) < 4:
            return 0
        payload = {
            "meeting": {"title": self.writer.title, "context": self.writer.context},
            "graph_memory": self.writer.load_graph_memory(),
            "entities": catalog,
        }
        update = self._run_consolidate_agent(payload)
        merges = update.get("merges", []) if isinstance(update, dict) else []
        if not isinstance(merges, list) or not merges:
            return 0
        evidence = Evidence(
            source="auto",
            block_id="consolidate-" + now_iso(),
            ref="auto-consolidator",
            summary="Auto-detected duplicate",
        )
        applied = 0
        for merge in merges:
            if not isinstance(merge, dict):
                continue
            from_name = str(merge.get("from", "")).strip()
            to_name = str(merge.get("to", "")).strip()
            if not from_name or not to_name:
                continue
            if safe_obsidian_name(from_name).casefold() == safe_obsidian_name(to_name).casefold():
                continue
            try:
                self.writer.merge_entity(from_name, to_name, evidence)
                applied += 1
            except Exception as exc:
                self.writer.append_event(
                    {
                        "type": "consolidator.merge_error",
                        "from": from_name,
                        "to": to_name,
                        "error": str(exc),
                    }
                )
        if applied:
            self.writer.append_event({"type": "consolidator.applied", "merges": applied})
        return applied

    def _run_consolidate_agent(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from agents import Agent

        agent = Agent(
            name="Uttergraph entity consolidator",
            instructions=CONSOLIDATE_AGENT_INSTRUCTIONS,
            model=self.model,
        )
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
                {"type": "consolidator.timeout", "timeout_seconds": timeout_seconds}
            )
            return {}
        _report_usage(result)
        output = str(getattr(result, "final_output", "")).strip()
        if not output:
            return {}
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError as exc:
            self.writer.append_event(
                {
                    "type": "consolidator.invalid_json",
                    "error": str(exc),
                    "output": output[:1000],
                }
            )
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _extract_graph_update(self, text: str, source: str, evidence: Evidence) -> Dict[str, Any]:
        user_payload = self._base_payload(source, exclude_block_ids=[evidence.block_id])
        user_payload["evidence_ref"] = evidence.ref
        user_payload["text"] = text
        return self._run_graph_agent(user_payload, source)

    def _extract_graph_update_batch(self, source: str, items: list[tuple[str, Evidence]]) -> Dict[str, Any]:
        user_payload = self._base_payload(
            source,
            exclude_block_ids=[evidence.block_id for _, evidence in items],
        )
        user_payload["items"] = [
            {
                "index": index,
                "evidence_ref": evidence.ref,
                "text": text,
            }
            for index, (text, evidence) in enumerate(items)
        ]
        return self._run_graph_agent(user_payload, source)

    def _base_payload(self, source: str, *, exclude_block_ids: list[str]) -> Dict[str, Any]:
        return {
            "source": source,
            "meeting": {
                "title": self.writer.title,
                "context": self.writer.context,
            },
            "graph_memory": self.writer.load_graph_memory(),
            "known_entities": self.writer.entity_catalog(limit=120),
            "recent_transcript_turns": self.writer.recent_transcript_turns(
                exclude_block_ids=exclude_block_ids,
                limit=4,
            ),
            "recent_manual_notes": self.writer.recent_manual_notes(limit=2),
        }

    def _run_graph_agent(self, user_payload: Dict[str, Any], source: str) -> Dict[str, Any]:
        timeout_seconds = _agent_timeout_seconds()

        async def _invoke() -> Any:
            return await asyncio.wait_for(
                self.runner.run(
                    self.agent,
                    json.dumps(user_payload, sort_keys=True),
                ),
                timeout=timeout_seconds,
            )

        try:
            result = asyncio.run(_invoke())
        except asyncio.TimeoutError:
            self.writer.append_event(
                {
                    "type": "graph_agent.timeout",
                    "timeout_seconds": timeout_seconds,
                    "source": source,
                }
            )
            raise RuntimeError(
                f"graph agent timed out after {timeout_seconds:.0f}s"
            )
        _report_usage(result)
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
                        ok, result = result_queue.get(timeout=backstop)
                    except queue.Empty:
                        raise RuntimeError(
                            f"graph extraction stuck (no result in {backstop:.0f}s)"
                        )
                    if not ok:
                        raise result
                    show_action_busy(
                        f"{self.agent.model} applying markdown update...",
                        snippet=_batch_snippet(batch),
                    )
                    self.agent.apply_extracted_update(result)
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
