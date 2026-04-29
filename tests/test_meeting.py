from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import uttergraph.meeting as meeting_module
from uttergraph.cli import _choose_resume_or_new
from uttergraph.graph import GraphAgent, GraphQueueLog, GraphTask, GraphWorker
from uttergraph.meeting import Evidence
from uttergraph.meeting import MeetingWriter, safe_obsidian_name, slugify


@dataclass
class FakeAgentResult:
    final_output: str


def _entity_md(name: str, *, type_: str, evidence_ref: str, summary: str = "", claims: list[str] | None = None, relationships: list[tuple[str, str]] | None = None, aliases: list[str] | None = None) -> str:
    """Build a minimal entity markdown body for use in fake runners and tests."""
    alias_block = "\n".join("  - " + alias for alias in (aliases or []))
    if alias_block:
        alias_block = "\n" + alias_block
    parts = [
        "---",
        f"type: {type_}",
        "source: meeting",
        "confidence: low",
        "aliases:" + (alias_block or " []"),
        "---",
        "",
        f"# {name}",
        "",
        "## Evidence",
        "",
        f"- {evidence_ref} {summary or 'evidence summary'}",
        "",
        "## Claims",
        "",
    ]
    parts.extend(f"- {claim}. Evidence: {evidence_ref}" for claim in (claims or []))
    parts.extend(["", "## Relationships", ""])
    parts.extend(f"- {relation} [[{target}]]. Evidence: {evidence_ref}" for target, relation in (relationships or []))
    parts.append("")
    return "\n".join(parts)


class FakeToolRunner:
    """Stand-in Runner that drives writer side-effects via a per-test callback.

    The callback receives `(writer, prompt_dict)` and is expected to perform the
    same writes the real tool-using agent would do: write_entity, append_action_line,
    delete_entity, write_research_file, update_graph_memory, etc.
    """

    def __init__(self, writer, on_run, *, sleep_before_return: float = 0.0):
        self.writer = writer
        self.on_run = on_run
        self.prompts: list[dict] = []
        self.sleep_before_return = sleep_before_return
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    async def run(self, agent, prompt):  # type: ignore[no-untyped-def]
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            data = json.loads(prompt)
            self.prompts.append(data)
            self.on_run(self.writer, data)
            if self.sleep_before_return:
                await asyncio.sleep(self.sleep_before_return)
            return FakeAgentResult("")
        finally:
            with self._lock:
                self.active -= 1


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
    writer.write_entity(
        "HubSpot",
        _entity_md("HubSpot", type_="software", evidence_ref=evidence.ref, summary="Used for intake."),
    )

    entity = writer.root / "entities" / "HubSpot.md"
    assert "[[transcript#^seg-000001]]" in entity.read_text(encoding="utf-8")
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "write_transcript_turn" for event in events)


def _write_sarah_slack_research(writer, data):
    """Tool simulation: write Sarah + Slack entities, append action, file research."""
    items = data.get("items", [])
    if not items:
        return
    ref = items[0]["evidence_ref"]
    writer.write_entity(
        "Sarah",
        _entity_md(
            "Sarah",
            type_="person",
            evidence_ref=ref,
            summary="Sarah was identified as a speaker.",
            relationships=[("Slack", "Uses approvals in")],
        ),
    )
    writer.write_entity(
        "Slack",
        _entity_md(
            "Slack",
            type_="software",
            evidence_ref=ref,
            summary="Slack approvals were mentioned.",
            relationships=[("Sarah", "Supports approvals for")],
        ),
    )
    writer.append_action_line(f"- [ ] follow up with Sarah about Slack approvals. Evidence: {ref}")
    writer.write_research_file(
        "Acme product lines",
        "---\nsource: web\nstatus: pending\n---\n\n# Acme product lines\n",
    )


def test_graph_agent_writes_entities_actions_and_research_stub(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    runner = FakeToolRunner(writer, _write_sarah_slack_research)
    graph = GraphAgent(writer, api_key="", agent=object(), runner=runner)

    evidence = writer.write_manual_note(
        "other speaker is Sarah. follow up with Sarah about Slack approvals. look up Acme product lines"
    )
    graph.process_manual_note(evidence.summary, evidence)

    assert (writer.entities_dir / "Sarah.md").exists()
    assert (writer.entities_dir / "Slack.md").exists()
    sarah = (writer.entities_dir / "Sarah.md").read_text(encoding="utf-8")
    assert "[[Slack]]" in sarah
    assert "follow up with Sarah" in writer.actions_path.read_text(encoding="utf-8")
    assert list(writer.research_dir.glob("*.md"))


def _write_alaska_with_memory(writer, data):
    items = data.get("items", [])
    ref = items[0]["evidence_ref"] if items else ""
    writer.write_entity(
        "Alaska Air Group",
        _entity_md(
            "Alaska Air Group",
            type_="organization",
            evidence_ref=ref,
            summary="Alaska Air Group acquired Hawaiian Holdings.",
            claims=["Alaska Air Group acquired Hawaiian Holdings"],
            aliases=["Air Group"],
        ),
    )
    writer.update_graph_memory(
        {
            "schema": ["Client", "Objective", "Metric", "Value lever"],
            "canonical_entities": [{"name": "Alaska Air Group", "aliases": ["Air Group", "Alaska"]}],
            "active_threads": ["post merger value"],
            "do_not_create_nodes": ["generic value"],
        }
    )


def test_graph_agent_writes_claims_and_memory(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Mock Interview", "")
    runner = FakeToolRunner(writer, _write_alaska_with_memory)
    graph = GraphAgent(writer, api_key="", agent=object(), runner=runner)

    evidence = writer.write_transcript_turn("Air Group has acquired Hawaiian Holdings.")
    graph.process_transcript_turn(evidence.summary, evidence)

    entity = (writer.entities_dir / "Alaska Air Group.md").read_text(encoding="utf-8")
    assert "## Claims" in entity
    assert "Alaska Air Group acquired Hawaiian Holdings. Evidence: [[transcript#^seg-000001]]" in entity
    memory = writer.load_graph_memory()
    assert "post merger value" in memory["active_threads"]
    assert memory["canonical_entities"][0]["aliases"] == ["Air Group", "Alaska"]
    assert runner.prompts[0]["known_entity_names"] == []


def test_graph_index_has_one_line_per_entity(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Graph Dedupe", "")

    first = writer.write_transcript_turn("We use HubSpot for intake.")
    second = writer.write_transcript_turn("HubSpot also supports renewals.")
    writer.write_entity(
        "HubSpot",
        _entity_md("HubSpot", type_="software", evidence_ref=first.ref, summary="Used for intake."),
    )
    writer.write_entity(
        "HubSpot",
        _entity_md("HubSpot", type_="software", evidence_ref=second.ref, summary="Supports renewals."),
    )

    graph = writer.graph_path.read_text(encoding="utf-8")
    assert graph.count("[[HubSpot]]") == 1


def _noop_tool_run(writer, data):
    return None


class BatchRunner(FakeToolRunner):
    """Empty runner used by worker tests that only check queue mechanics."""

    def __init__(self, writer):
        super().__init__(writer, _noop_tool_run)

    @property
    def calls(self):
        return self.prompts


class ParallelBatchRunner(FakeToolRunner):
    """Like BatchRunner but introduces a sleep so concurrent calls overlap."""

    def __init__(self, writer):
        super().__init__(writer, _noop_tool_run, sleep_before_return=0.05)

    @property
    def calls(self):
        return len(self.prompts)


def test_graph_worker_batches_transcript_turns_and_marks_queue_done(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Batch Test", "")
    runner = BatchRunner(writer)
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
    runner = ParallelBatchRunner(writer)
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


def test_consolidator_merges_duplicate_via_tools(tmp_path) -> None:
    """The consolidator agent merges duplicates entirely through write/delete tool calls."""
    writer = MeetingWriter.create(tmp_path, "Consolidate", "")
    e = writer.write_transcript_turn("seed")
    writer.write_entity("Hawaiian", _entity_md("Hawaiian", type_="organization", evidence_ref=e.ref))
    writer.write_entity("Hawaiian Airlines", _entity_md("Hawaiian Airlines", type_="organization", evidence_ref=e.ref))
    writer.write_entity("Alaska Air Group", _entity_md("Alaska Air Group", type_="organization", evidence_ref=e.ref))
    writer.write_entity("Acquisition", _entity_md("Acquisition", type_="event", evidence_ref=e.ref))

    def consolidate_via_tools(writer, data):
        # Merge "Hawaiian" -> "Hawaiian Airlines" by writing the canonical entity
        # with the alias, then deleting the duplicate.
        writer.write_entity(
            "Hawaiian Airlines",
            _entity_md(
                "Hawaiian Airlines",
                type_="organization",
                evidence_ref="auto-consolidator",
                aliases=["Hawaiian"],
            ),
        )
        writer.delete_entity("Hawaiian")

    runner = FakeToolRunner(writer, consolidate_via_tools)
    agent = GraphAgent(writer, api_key="", agent=object(), runner=runner)

    applied = agent.consolidate_entities()
    assert applied == 1
    assert not (writer.entities_dir / "Hawaiian.md").exists()
    assert (writer.entities_dir / "Hawaiian Airlines.md").exists()
    graph_md = writer.graph_path.read_text(encoding="utf-8")
    assert "[[Hawaiian]]" not in graph_md
    assert "[[Hawaiian Airlines]]" in graph_md
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "consolidator.applied" for event in events)


def test_entity_path_traversal_is_blocked(tmp_path) -> None:
    """Crafted entity names with path separators should not escape the entities directory."""
    writer = MeetingWriter.create(tmp_path, "Safety", "")
    writer.write_entity("../etc/passwd", "owned\n")
    assert (writer.entities_dir / "etc passwd.md").exists()
    assert not (Path("/etc") / "passwd.md").exists() or "owned" not in (Path("/etc") / "passwd.md").read_text(encoding="utf-8")


def test_manual_note_merge_runs_through_agent_tools(tmp_path) -> None:
    """Manual merges happen via the agent's read/write/delete tool calls, not a Python regex."""
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    first = writer.write_transcript_turn("Anthony was mentioned.")
    second = writer.write_transcript_turn("Bob was mentioned.")
    writer.write_entity("Anthony", _entity_md("Anthony", type_="person", evidence_ref=first.ref, summary="Anthony was mentioned."))
    writer.write_entity("Bob", _entity_md("Bob", type_="person", evidence_ref=second.ref, summary="Bob was mentioned."))

    def merge_via_tools(writer, data):
        items = data.get("items", [])
        ref = items[0]["evidence_ref"] if items else ""
        writer.write_entity(
            "Bob",
            _entity_md(
                "Bob",
                type_="person",
                evidence_ref=ref,
                summary="Manual correction: Anthony is Bob.",
                aliases=["Anthony"],
            ),
        )
        writer.delete_entity("Anthony")

    runner = FakeToolRunner(writer, merge_via_tools)
    graph = GraphAgent(writer, api_key="", agent=object(), runner=runner)
    evidence = writer.write_manual_note("merge anthony with bob, only bob real")
    graph.process_manual_note(evidence.summary, evidence)

    assert not (writer.entities_dir / "Anthony.md").exists()
    bob = (writer.entities_dir / "Bob.md").read_text(encoding="utf-8")
    assert "Anthony" in bob
    graph_md = writer.graph_path.read_text(encoding="utf-8")
    assert "[[Anthony]]" not in graph_md
    assert "[[Bob]]" in graph_md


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
        stdout = "false"

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        commands.append(command)
        return FakeResult()

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    assert writer.try_open_obsidian() is True
    assert commands[0][0] == "osascript"
    assert commands[1] == ["open", "-a", "Obsidian", str(writer.root)]
    assert commands[2][0] == "open"
    parsed = urlparse(commands[2][1])
    assert parsed.scheme == "obsidian"
    assert parsed.netloc == "open"
    query = parse_qs(parsed.query)
    assert query["file"] == [writer.graph_path.name]

    config = json.loads((home / "Library" / "Application Support" / "obsidian" / "obsidian.json").read_text())
    vault_id = next(iter(config["vaults"].keys()))
    assert config["vaults"][vault_id]["path"] == str(writer.root)
    assert query["vault"] == [vault_id]
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    open_event = next(event for event in events if event["type"] == "obsidian.open_attempted")
    assert open_event["command"] == "open obsidian://open?vault=<vault-id>&file=graph.md"
    assert open_event["uri_target"] == str(writer.graph_path)


def test_try_open_obsidian_reports_uri_switch_failure(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"

    class FakeResult:
        def __init__(self, returncode: int, stderr: str = "", stdout: str = "") -> None:
            self.returncode = returncode
            self.stderr = stderr
            self.stdout = stdout

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        if command[0] == "osascript":
            return FakeResult(0, stdout="false")
        if command[:3] == ["open", "-a", "Obsidian"]:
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
    assert failed["vault_uri_open_error"] == "vault not found"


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
