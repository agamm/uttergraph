from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import uttergraph.meeting as meeting_module
from uttergraph.cli import _choose_resume_or_new
from uttergraph.graph import GraphAgent, GraphQueueLog, GraphTask, GraphWorker
from uttergraph.meeting import Evidence
from uttergraph.meeting import MeetingWriter, safe_obsidian_name, slugify


@dataclass
class FakeAgentResult:
    final_output: str


class FakeRunner:
    @staticmethod
    async def run(agent, prompt):  # type: ignore[no-untyped-def]
        return FakeAgentResult(
            json.dumps(
                {
                    "entities": [
                        {
                            "name": "Sarah",
                            "type": "person",
                            "aliases": [],
                            "relationships": ["Slack"],
                            "evidence_summary": "Sarah was identified as a speaker.",
                        },
                        {
                            "name": "Slack",
                            "type": "software",
                            "aliases": [],
                            "relationships": ["Sarah"],
                            "evidence_summary": "Slack approvals were mentioned.",
                        },
                    ],
                    "actions": ["follow up with Sarah about Slack approvals"],
                    "research_queries": ["Acme product lines"],
                }
            )
        )


def test_slugify_and_safe_obsidian_name() -> None:
    assert slugify("Acme Discovery #1") == "acme-discovery-1"
    assert safe_obsidian_name("HubSpot: CRM [[bad]]") == "HubSpot CRM bad"


def test_meeting_writer_creates_vault_shape(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "Acme uses Slack.")

    assert (writer.root / "transcript.md").exists()
    assert (writer.root / "notes.md").exists()
    assert (writer.root / "entities").is_dir()
    assert (writer.root / ".uttergraph" / "audio-queue.jsonl").exists()
    assert (writer.root / ".uttergraph" / "graph-queue.jsonl").exists()
    assert (writer.root / ".uttergraph" / "graph-memory.json").exists()
    graph_config = json.loads((writer.root / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
    assert "-path:transcript" in graph_config["search"]
    assert graph_config["showOrphans"] is False

    evidence = writer.write_transcript_turn("We use HubSpot for intake.")
    writer.upsert_entity_markdown("HubSpot", "software", evidence, "Used for intake.", "meeting")

    entity = writer.root / "entities" / "HubSpot.md"
    assert "[[transcript#^seg-000001]]" in entity.read_text(encoding="utf-8")
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "write_transcript_turn" for event in events)


def test_graph_agent_writes_entities_actions_and_research_stub(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    graph = GraphAgent(writer, api_key="", agent=object(), runner=FakeRunner)

    evidence = writer.write_manual_note("other speaker is Sarah. follow up with Sarah about Slack approvals. look up Acme product lines")
    graph.process_manual_note(evidence.summary, evidence)

    assert (writer.entities_dir / "Sarah.md").exists()
    assert (writer.entities_dir / "Slack.md").exists()
    sarah = (writer.entities_dir / "Sarah.md").read_text(encoding="utf-8")
    assert "[[Slack]]" in sarah
    assert "follow up with Sarah" in writer.actions_path.read_text(encoding="utf-8")
    assert list(writer.research_dir.glob("*.md"))


class GenericEntityRunner:
    @staticmethod
    async def run(agent, prompt):  # type: ignore[no-untyped-def]
        return FakeAgentResult(
            json.dumps(
                {
                    "entities": [
                        {
                            "name": "situation",
                            "type": "entity",
                            "aliases": [],
                            "relationships": [],
                            "evidence_summary": "The speaker is thinking about an unnamed situation.",
                        },
                        {
                            "name": "Project",
                            "type": "entity",
                            "aliases": [],
                            "relationships": [],
                            "evidence_summary": "The project is not going the way the speaker wanted.",
                        },
                        {
                            "name": "Leetcode 2027",
                            "type": "entity",
                            "aliases": [],
                            "relationships": ["Project"],
                            "evidence_summary": "Leetcode 2027 is the project being discussed.",
                        },
                    ],
                    "actions": [],
                    "research_queries": [],
                }
            )
        )


class FailingRunner:
    @staticmethod
    async def run(agent, prompt):  # type: ignore[no-untyped-def]
        raise AssertionError("manual merge corrections should not call the model")


class GhostRelationshipRunner:
    @staticmethod
    async def run(agent, prompt):  # type: ignore[no-untyped-def]
        return FakeAgentResult(
            json.dumps(
                {
                    "entities": [
                        {
                            "name": "Alaska Air Group",
                            "type": "organization",
                            "aliases": [],
                            "relationships": ["Alaska Air Group acquisition of Hawaiian Holdings"],
                            "claims": ["Alaska Air Group acquired Hawaiian Holdings"],
                            "evidence_summary": "Alaska Air Group acquired Hawaiian Holdings.",
                        }
                    ],
                    "actions": [],
                    "research_queries": [],
                }
            )
        )


def test_graph_agent_does_not_create_ghost_relationship_links(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Mock Interview", "")
    graph = GraphAgent(writer, api_key="", agent=object(), runner=GhostRelationshipRunner)

    evidence = writer.write_transcript_turn("Alaska Air Group acquired Hawaiian Holdings.")
    graph.process_transcript_turn(evidence.summary, evidence)

    entity = (writer.entities_dir / "Alaska Air Group.md").read_text(encoding="utf-8")
    assert "[[Alaska Air Group acquisition of Hawaiian Holdings]]" not in entity
    assert not (writer.entities_dir / "Alaska Air Group acquisition of Hawaiian Holdings.md").exists()


class ClaimMemoryRunner:
    prompts: list[dict] = []

    @classmethod
    async def run(cls, agent, prompt):  # type: ignore[no-untyped-def]
        cls.prompts.append(json.loads(prompt))
        return FakeAgentResult(
            json.dumps(
                {
                    "memory": {
                        "conversation_type": "case_interview",
                        "schema": ["Client", "Objective", "Metric", "Value lever"],
                        "canonical_entities": [
                            {"name": "Alaska Air Group", "aliases": ["Air Group", "Alaska"]}
                        ],
                        "active_threads": ["post merger value"],
                        "do_not_create_nodes": ["generic value"],
                    },
                    "entities": [
                        {
                            "name": "Alaska Air Group",
                            "type": "organization",
                            "aliases": ["Air Group"],
                            "relationships": [],
                            "claims": ["Alaska Air Group acquired Hawaiian Holdings"],
                            "evidence_summary": "Alaska Air Group acquired Hawaiian Holdings.",
                        }
                    ],
                    "actions": [],
                    "research_queries": [],
                }
            )
        )


def test_graph_agent_writes_claims_and_memory(tmp_path) -> None:
    ClaimMemoryRunner.prompts = []
    writer = MeetingWriter.create(tmp_path, "Mock Interview", "")
    graph = GraphAgent(writer, api_key="", agent=object(), runner=ClaimMemoryRunner)

    evidence = writer.write_transcript_turn("Air Group has acquired Hawaiian Holdings.")
    graph.process_transcript_turn(evidence.summary, evidence)

    entity = (writer.entities_dir / "Alaska Air Group.md").read_text(encoding="utf-8")
    assert "## Claims" in entity
    assert "Alaska Air Group acquired Hawaiian Holdings. Evidence: [[transcript#^seg-000001]]" in entity
    memory = writer.load_graph_memory()
    assert memory["conversation_type"] == "case_interview"
    assert "post merger value" in memory["active_threads"]
    assert memory["canonical_entities"][0]["aliases"] == ["Air Group", "Alaska"]
    assert ClaimMemoryRunner.prompts[0]["graph_memory"]["conversation_type"] == "unknown"
    assert ClaimMemoryRunner.prompts[0]["known_entities"] == []


def test_graph_index_has_one_line_per_entity(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Graph Dedupe", "")

    first = writer.write_transcript_turn("We use HubSpot for intake.")
    second = writer.write_transcript_turn("HubSpot also supports renewals.")
    writer.upsert_entity_markdown("HubSpot", "software", first, "Used for intake.", "meeting")
    writer.upsert_entity_markdown("HubSpot", "software", second, "Supports renewals.", "meeting")

    graph = writer.graph_path.read_text(encoding="utf-8")
    assert graph.count("[[HubSpot]]") == 1


def test_graph_agent_filters_generic_entities_to_open_ended(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    graph = GraphAgent(writer, api_key="", agent=object(), runner=GenericEntityRunner)

    evidence = writer.write_transcript_turn("Yeah, the project about Leetcode 2027.")
    graph.process_transcript_turn(evidence.summary, evidence)

    assert not (writer.entities_dir / "situation.md").exists()
    assert not (writer.entities_dir / "Project.md").exists()
    assert not (writer.entities_dir / "Leetcode 2027.md").exists()
    assert (writer.entities_dir / "Leetcode 2027 project.md").exists()
    entity = (writer.entities_dir / "Leetcode 2027 project.md").read_text(encoding="utf-8")
    assert "[[Project]]" not in entity
    open_ended = writer.open_ended_path.read_text(encoding="utf-8")
    assert "unnamed situation" in open_ended


class BatchRunner:
    def __init__(self) -> None:
        self.calls = []

    async def run(self, agent, prompt):  # type: ignore[no-untyped-def]
        self.calls.append(json.loads(prompt))
        return FakeAgentResult(json.dumps({"entities": [], "actions": [], "research_queries": []}))


class ParallelBatchRunner:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.lock = threading.Lock()

    async def run(self, agent, prompt):  # type: ignore[no-untyped-def]
        with self.lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.05)
            return FakeAgentResult(json.dumps({"entities": [], "actions": [], "research_queries": []}))
        finally:
            with self.lock:
                self.active -= 1


def test_graph_worker_batches_transcript_turns_and_marks_queue_done(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Batch Test", "")
    runner = BatchRunner()
    agent = GraphAgent(writer, api_key="", agent=object(), runner=runner)
    worker = GraphWorker(agent)
    monkeypatch.setattr(worker, "_batch_wait_seconds", lambda: 0.05)
    monkeypatch.setattr(worker, "_batch_max_items", lambda: 10)
    worker.start()

    first = writer.write_transcript_turn("First topic.")
    second = writer.write_transcript_turn("Second topic.")
    worker.process_transcript_turn("First topic.", first)
    worker.process_transcript_turn("Second topic.", second)

    assert worker.stop(timeout=2.0) is True
    assert len(runner.calls) == 1
    assert len(runner.calls[0]["items"]) == 2
    assert worker.log.pending_tasks() == []


def test_graph_worker_extracts_backlog_batches_in_parallel(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Parallel Batch Test", "")
    runner = ParallelBatchRunner()
    agent = GraphAgent(writer, api_key="", agent=object(), runner=runner)
    worker = GraphWorker(agent)
    worker._max_parallel_extractions = 2
    monkeypatch.setattr(worker, "_batch_wait_seconds", lambda: 0.0)
    monkeypatch.setattr(worker, "_batch_max_items", lambda: 1)

    first_evidence = writer.write_transcript_turn("First topic.")
    second_evidence = writer.write_transcript_turn("Second topic.")
    first = GraphTask("meeting:seg-000001", "meeting", "First topic.", first_evidence)
    second = GraphTask("meeting:seg-000002", "meeting", "Second topic.", second_evidence)
    worker.log.enqueue(first)
    worker.log.enqueue(second)
    worker._queue.put(first)
    worker._queue.put(second)

    worker._started_at = 0.0
    item = worker._queue.get()
    assert item == first
    worker._process_meeting_batches(item)

    assert runner.calls == 2
    assert runner.max_active == 2
    assert worker.log.pending_tasks() == []


def test_graph_queue_skips_malformed_jsonl_lines(tmp_path) -> None:
    queue_path = tmp_path / "graph-queue.jsonl"
    evidence = Evidence(source="meeting", block_id="seg-000001", ref="[[transcript#^seg-000001]]", summary="hello")
    task = GraphTask(task_id="meeting:seg-000001", source="meeting", text="hello", evidence=evidence)
    queue_path.write_text("{not json}\n", encoding="utf-8")
    log = GraphQueueLog(queue_path)

    assert log.enqueue(task) is True

    loaded = GraphQueueLog(queue_path)
    pending = loaded.pending_tasks()
    assert [item.task_id for item in pending] == ["meeting:seg-000001"]


def test_graph_queue_pending_count_tracks_unfinished_tasks(tmp_path) -> None:
    queue_path = tmp_path / "graph-queue.jsonl"
    first = GraphTask(
        task_id="meeting:seg-000001",
        source="meeting",
        text="first",
        evidence=Evidence(source="meeting", block_id="seg-000001", ref="[[transcript#^seg-000001]]", summary="first"),
    )
    second = GraphTask(
        task_id="meeting:seg-000002",
        source="meeting",
        text="second",
        evidence=Evidence(source="meeting", block_id="seg-000002", ref="[[transcript#^seg-000002]]", summary="second"),
    )
    log = GraphQueueLog(queue_path)

    log.enqueue(first)
    log.enqueue(second)
    assert log.pending_count() == 2

    log.mark_done([first.task_id])
    loaded = GraphQueueLog(queue_path)
    assert loaded.pending_count() == 1


def test_manual_note_can_merge_entities(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    first = writer.write_transcript_turn("Anthony was mentioned.")
    second = writer.write_transcript_turn("Bob was mentioned.")
    writer.upsert_entity_markdown("Anthony", "person", first, "Anthony was mentioned.", "meeting")
    writer.upsert_entity_markdown("Bob", "person", second, "Bob was mentioned.", "meeting")

    graph = GraphAgent(writer, api_key="", agent=object(), runner=FailingRunner)
    evidence = writer.write_manual_note("merge anthony with bob, only bob real")
    graph.process_manual_note(evidence.summary, evidence)

    assert not (writer.entities_dir / "Anthony.md").exists()
    bob = (writer.entities_dir / "Bob.md").read_text(encoding="utf-8")
    assert "Anthony" in bob
    assert "[[notes#^note-000001]]" in bob
    graph = writer.graph_path.read_text(encoding="utf-8")
    assert "[[Anthony]]" not in graph
    assert "(entity)" not in graph


def test_meeting_resume_continues_counters(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    writer.write_transcript_turn("First segment.")
    writer.pause()

    assert MeetingWriter.find_latest_resumable(tmp_path) == writer.root

    resumed = MeetingWriter.resume(writer.root)
    resumed.write_transcript_turn("Second segment.")
    transcript = resumed.transcript_path.read_text(encoding="utf-8")
    assert "^seg-000001" in transcript
    assert "^seg-000002" in transcript

    resumed.finish()
    assert MeetingWriter.find_latest_resumable(tmp_path) is None


def test_choose_resume_or_new_prompts(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    writer.pause()

    monkeypatch.setattr("builtins.input", lambda prompt: "3")
    decision = _choose_resume_or_new(writer.root)
    assert decision.resume_root is None
    assert decision.suggested_title is None
    assert writer.root.exists()

    monkeypatch.setattr("builtins.input", lambda prompt: "")
    decision = _choose_resume_or_new(writer.root)
    assert decision.resume_root == writer.root


def test_choose_resume_or_new_can_delete_paused_meeting(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Delete Me", "")
    writer.pause()

    monkeypatch.setattr("builtins.input", lambda prompt: "2")
    decision = _choose_resume_or_new(writer.root)
    assert decision.resume_root is None
    assert decision.suggested_title == "Delete Me"
    assert not writer.root.exists()


def test_choose_resume_or_new_selector_options_and_delete_title(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Selector Delete", "")
    writer.pause()
    seen = {}

    def selector(prompt, **kwargs):  # type: ignore[no-untyped-def]
        seen["prompt"] = prompt
        seen["options"] = kwargs["options"]
        return "2"

    decision = _choose_resume_or_new(writer.root, selector=selector)

    assert decision.resume_root is None
    assert decision.suggested_title == "Selector Delete"
    assert seen["prompt"] == "Choose meeting action"
    assert seen["options"][0][1] == "Resume paused meeting"
    assert seen["options"][1][1] == "Delete and start new"
    assert not writer.root.exists()


def test_try_open_obsidian_opens_meeting_vault_uri(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"
    commands = []

    class FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        commands.append(command)
        return FakeResult()

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    assert writer.try_open_obsidian() is True
    assert commands[0] == ["open", "-a", "Obsidian", str(writer.root)]
    assert commands[1][0] == "open"
    parsed = urlparse(commands[1][1])
    assert parsed.scheme == "obsidian"
    assert parsed.netloc == "open"
    query = parse_qs(parsed.query)
    assert query["vault"] == [writer.root.name]
    assert query["file"] == [writer.graph_path.name]

    config = json.loads((home / "Library" / "Application Support" / "obsidian" / "obsidian.json").read_text())
    assert list(config["vaults"].values())[0]["path"] == str(writer.root)
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    open_event = next(event for event in events if event["type"] == "obsidian.open_attempted")
    assert open_event["command"] == "open obsidian://open?vault=<meeting>&file=graph.md"
    assert open_event["uri_target"] == str(writer.graph_path)


def test_try_open_obsidian_reports_uri_switch_failure(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"
    calls = 0

    class FakeResult:
        def __init__(self, returncode: int, stderr: str = "") -> None:
            self.returncode = returncode
            self.stderr = stderr

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeResult(0)
        return FakeResult(1, "vault not found")

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    assert writer.try_open_obsidian() is False

    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    failed = next(event for event in events if event["type"] == "obsidian.open_failed")
    assert failed["uri_target"] == str(writer.graph_path)
    assert failed["uri_open_error"] == "vault not found"
    assert failed["path_uri_open_error"] == "vault not found"


def test_register_obsidian_vault_prunes_old_uttergraph_meetings(monkeypatch, tmp_path) -> None:
    meetings_dir = tmp_path / "meetings"
    old_meeting = meetings_dir / "2026-04-27-old"
    old_meeting.mkdir(parents=True)
    stale_meeting = meetings_dir / "2026-04-27-deleted"
    other_vault = tmp_path / "other-vault"
    other_vault.mkdir()
    writer = MeetingWriter.create(meetings_dir, "Current", "")
    home = tmp_path / "home"
    config_path = home / "Library" / "Application Support" / "obsidian" / "obsidian.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "vaults": {
                    "old": {"path": str(old_meeting), "open": True},
                    "stale": {"path": str(stale_meeting), "open": True},
                    "other": {"path": str(other_vault), "open": True},
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    vault_id = writer._register_obsidian_vault()

    config = json.loads(config_path.read_text(encoding="utf-8"))
    vaults = config["vaults"]
    assert vaults[vault_id]["path"] == str(writer.root)
    assert vaults[vault_id]["open"] is True
    assert vaults["old"]["open"] is False
    assert "stale" not in vaults
    assert vaults["other"]["open"] is True
