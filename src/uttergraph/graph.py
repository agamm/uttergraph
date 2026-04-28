from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

from .console import show_action_busy
from .meeting import Evidence, MeetingWriter, safe_obsidian_name, short_text


GRAPH_AGENT_INSTRUCTIONS = """You are the Uttergraph meeting graph writer.

Extract only claims supported by the provided transcript or manual note.
Do not add outside facts.
The transcript may come from a physical room microphone with multiple speakers in one turn.
Do not assume every transcript turn is spoken by the user or by a single person.
When speaker identity is unclear, keep claims speaker-neutral and avoid creating people from pronouns alone.
Noisy public-room audio may produce short ambient fragments. Do not create entities from a bare name,
greeting, filler word, or isolated noun unless there is surrounding meeting context.
Manual notes are authoritative corrections. If the user says one entity is another entity, merge them.
Only create entities for durable, named things worth seeing in an Obsidian graph:
- named people, organizations, products, projects, tools, decisions, risks, goals, metrics
- specific roles only when they identify a person, not as standalone role nodes
Do not create entity nodes for vague nouns like "situation", "things", "actions", "next steps", or a bare "project".
If the text is important but too vague for a durable entity, do not force an entity.
Return JSON only with this shape:
{
  "entities": [
    {
      "name": "Entity name",
      "type": "person|organization|software|process|goal|metric|risk|decision|entity",
      "aliases": ["optional alias"],
      "relationships": ["other entity names"],
      "evidence_summary": "short supported claim"
    }
  ],
  "merges": [
    {"from": "incorrect or duplicate entity", "to": "canonical entity"}
  ],
  "actions": ["task text"],
  "research_queries": ["external lookup requested by the user"]
}

Use research_queries only when the input explicitly asks to look up, research, or find out external information.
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


GENERIC_ENTITY_NAMES = {
    "action",
    "actions",
    "ceo role",
    "issue",
    "next step",
    "next steps",
    "piece",
    "pieces",
    "plan",
    "project",
    "situation",
    "thing",
    "things",
    "topic",
}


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

    def process_manual_note(self, text: str, evidence: Evidence) -> None:
        self._process(text, evidence, source="manual")

    def _process(self, text: str, evidence: Evidence, source: str) -> None:
        if source == "manual" and self._apply_manual_merge_note(text, evidence):
            return
        update = self._extract_graph_update(text=text, source=source, evidence=evidence)
        specific_project = self._specific_project_name(text)
        for merge in update.get("merges", []):
            if not isinstance(merge, dict):
                continue
            from_name = str(merge.get("from", "")).strip()
            to_name = str(merge.get("to", "")).strip()
            if from_name and to_name:
                self.writer.merge_entity(from_name, to_name, evidence)

        for entity in update.get("entities", []):
            raw_name = str(entity.get("name", "")).strip()
            if not raw_name:
                continue
            raw_aliases = self._clean_string_list(entity.get("aliases"))
            name = self._canonical_entity_name(raw_name, text, specific_project)
            if not name:
                summary = str(entity.get("evidence_summary") or short_text(text))
                self.writer.append_open_ended(summary, evidence)
                continue
            aliases = list(raw_aliases)
            if safe_obsidian_name(raw_name) != name:
                aliases.append(raw_name)
            relationships = [
                relationship
                for relationship in self._clean_string_list(entity.get("relationships"))
                if self._canonical_entity_name(relationship, text, specific_project)
                and self._canonical_entity_name(relationship, text, specific_project) != name
            ]
            self.writer.upsert_entity_markdown(
                name=name,
                entity_type=self._clean_type(entity.get("type")),
                evidence=evidence,
                evidence_summary=str(entity.get("evidence_summary") or short_text(text)),
                source=source,
                aliases=aliases,
                relationships=relationships,
            )

        for action in self._clean_string_list(update.get("actions")):
            self.writer.append_action(action, evidence)

        for query in self._clean_string_list(update.get("research_queries")):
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
            "text": text,
        }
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

    def _canonical_entity_name(self, raw_name: str, text: str, specific_project: Optional[str]) -> str:
        name = safe_obsidian_name(raw_name)
        lowered = name.lower()
        if lowered in GENERIC_ENTITY_NAMES:
            if lowered == "project" and specific_project:
                return specific_project
            return ""
        if lowered == "leetcode 2027" and specific_project:
            return specific_project
        if lowered.endswith(" project"):
            return name
        if any(char.isdigit() for char in name):
            return name
        if name[:1].isupper():
            return name
        if self._looks_like_named_phrase(name):
            return name
        return ""

    def _specific_project_name(self, text: str) -> Optional[str]:
        patterns = [
            r"\bproject\s+(?:about|called|named|for)\s+([A-Z][A-Za-z0-9]*(?:\s+[A-Za-z0-9]+){0,4})",
            r"\b([A-Z][A-Za-z0-9]*(?:\s+[A-Za-z0-9]+){0,4})\s+project\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                value = safe_obsidian_name(match.group(1))
                if value.lower().endswith(" project"):
                    return value
                return value + " project"
        existing_projects = [
            path.stem
            for path in self.writer.entities_dir.glob("*.md")
            if path.stem.lower().endswith(" project")
        ]
        if len(existing_projects) == 1 and re.search(r"\b(project|it|that)\b", text, re.IGNORECASE):
            return existing_projects[0]
        return None

    def _looks_like_named_phrase(self, name: str) -> bool:
        tokens = name.split()
        if len(tokens) < 2:
            return False
        meaningful = [token for token in tokens if token.lower() not in GENERIC_ENTITY_NAMES]
        return bool(meaningful) and any(token[:1].isupper() for token in meaningful)


class GraphWorker:
    """Serial background worker so graph extraction never blocks audio streaming."""

    def __init__(self, agent: GraphAgent) -> None:
        self.agent = agent
        self.writer = agent.writer
        self._queue: "queue.Queue[Optional[tuple[str, str, Evidence]]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="uttergraph-graph-worker", daemon=True)
        self._started = False

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def stop(self, timeout: float = 300.0) -> bool:
        if not self._started:
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.1)
        if self._queue.unfinished_tasks:
            self.writer.append_event(
                {
                    "type": "graph_worker.stop_timeout",
                    "unfinished_tasks": self._queue.unfinished_tasks,
                }
            )
            return False
        self._queue.put(None)
        self._thread.join(timeout=max(1.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            self.writer.append_event({"type": "graph_worker.stop_timeout"})
            return False
        return True

    def process_transcript_turn(self, text: str, evidence: Evidence) -> None:
        show_action_busy("Queued markdown update...")
        self._queue.put(("meeting", text, evidence))

    def process_manual_note(self, text: str, evidence: Evidence) -> None:
        show_action_busy("Queued manual-note markdown update...")
        self._queue.put(("manual", text, evidence))

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            source, text, evidence = item
            try:
                if source == "meeting":
                    show_action_busy(self.agent.model + " editing markdown from transcript...")
                else:
                    show_action_busy(self.agent.model + " editing markdown from manual note...")
                if source == "meeting":
                    self.agent.process_transcript_turn(text, evidence)
                else:
                    self.agent.process_manual_note(text, evidence)
            except Exception as exc:
                self.writer.append_event(
                    {
                        "type": "graph_worker.error",
                        "source": source,
                        "evidence": evidence.ref,
                        "error": str(exc),
                    }
                )
            finally:
                if self._queue.empty():
                    show_action_busy(None)
                else:
                    show_action_busy("Graph updates queued...")
                self._queue.task_done()
