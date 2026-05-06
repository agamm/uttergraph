from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import uttergraph.meeting as meeting_module
from uttergraph.cli import _choose_resume_or_new
from uttergraph.dictation import _looks_like_diarize_unavailable
from uttergraph.graph import GraphAgent, GraphQueueLog, GraphTask, GraphWorker
from uttergraph.meeting import Evidence
from uttergraph.meeting import MeetingWriter, safe_obsidian_name, slugify
from uttergraph.tui import _is_stop_intent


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
    assert runner.prompts[0]["known_entities"] == {}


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


def test_try_open_obsidian_no_register_skips_obsidian_json(monkeypatch, tmp_path) -> None:
    """With register_vault=False the launcher must NOT touch obsidian.json or hit the URI scheme."""
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"
    commands = []

    class FakeResult:
        returncode = 0
        stderr = ""
        stdout = ""

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        commands.append(command)
        return FakeResult()

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    assert writer.try_open_obsidian(register_vault=False) is True

    # Only `open -a Obsidian <path>`. No osascript poll, no obsidian:// URI scheme.
    assert commands == [["open", "-a", "Obsidian", str(writer.root)]]
    assert not (home / "Library" / "Application Support" / "obsidian" / "obsidian.json").exists()
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    open_event = next(event for event in events if event["type"] == "obsidian.open_attempted")
    assert open_event["registered"] is False
    assert open_event["uri_target"] == str(writer.graph_path)


def test_try_open_obsidian_default_registers_and_switches(monkeypatch, tmp_path) -> None:
    """Default flow registers the new vault and switches focus via the obsidian:// URI."""
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"
    commands = []

    class FakeResult:
        def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        commands.append(command)
        if command and command[0] == "osascript":
            return FakeResult(stdout="true")
        return FakeResult()

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    # Default call (no register_vault kwarg) should register and switch.
    assert writer.try_open_obsidian() is True

    open_calls = [c for c in commands if c[:1] == ["open"]]
    assert open_calls[0] == ["open", "-a", "Obsidian", str(writer.root)]
    parsed = urlparse(open_calls[1][1])
    assert parsed.scheme == "obsidian"
    config = json.loads((home / "Library" / "Application Support" / "obsidian" / "obsidian.json").read_text())
    vault_id = next(iter(config["vaults"].keys()))
    assert config["vaults"][vault_id]["path"] == str(writer.root)
    query = parse_qs(parsed.query)
    assert query["vault"] == [vault_id]


def test_try_open_obsidian_register_vault_uses_uri_scheme(monkeypatch, tmp_path) -> None:
    """Opt-in vault registration writes obsidian.json and switches via the obsidian:// scheme."""
    writer = MeetingWriter.create(tmp_path / "meetings", "Acme Discovery", "")
    home = tmp_path / "home"
    commands = []

    class FakeResult:
        def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        commands.append(command)
        # Simulate Obsidian already running so the readiness poll returns immediately.
        if command and command[0] == "osascript":
            return FakeResult(stdout="true")
        return FakeResult()

    monkeypatch.setattr(meeting_module.sys, "platform", "darwin")
    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meeting_module.subprocess, "run", fake_run)
    monkeypatch.setattr(meeting_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(meeting_module, "show_action_busy", lambda message: None)
    monkeypatch.setattr(meeting_module, "show_action", lambda message: None)

    assert writer.try_open_obsidian(register_vault=True) is True

    # `open -a Obsidian /path` happens first; readiness poll runs `osascript`; URI open follows.
    open_calls = [c for c in commands if c[:1] == ["open"]]
    osascript_calls = [c for c in commands if c[:1] == ["osascript"]]
    assert open_calls[0] == ["open", "-a", "Obsidian", str(writer.root)]
    assert len(osascript_calls) >= 1
    assert open_calls[1][0] == "open"
    parsed = urlparse(open_calls[1][1])
    assert parsed.scheme == "obsidian"
    assert parsed.netloc == "open"
    query = parse_qs(parsed.query)
    assert query["file"] == [writer.graph_path.name]

    config = json.loads((home / "Library" / "Application Support" / "obsidian" / "obsidian.json").read_text())
    vault_id = next(iter(config["vaults"].keys()))
    assert config["vaults"][vault_id]["path"] == str(writer.root)
    assert query["vault"] == [vault_id]


def test_register_obsidian_vault_leaves_other_entries_untouched(monkeypatch, tmp_path) -> None:
    """Registration must add this vault without modifying or deleting unrelated entries."""
    meetings_dir = tmp_path / "meetings"
    other_meeting = meetings_dir / "2026-04-27-other"
    other_meeting.mkdir(parents=True)
    stale_meeting = meetings_dir / "2026-04-27-deleted"  # Doesn't exist on disk.
    other_vault = tmp_path / "other-vault"
    other_vault.mkdir()
    writer = MeetingWriter.create(meetings_dir, "Current", "")
    home = tmp_path / "home"
    config_path = home / "Library" / "Application Support" / "obsidian" / "obsidian.json"
    config_path.parent.mkdir(parents=True)
    original_vaults = {
        "other_meeting": {"path": str(other_meeting), "open": True},
        "stale": {"path": str(stale_meeting), "open": True},
        "other_vault": {"path": str(other_vault), "open": True},
    }
    config_path.write_text(json.dumps({"vaults": dict(original_vaults)}), encoding="utf-8")

    monkeypatch.setattr(meeting_module.Path, "home", classmethod(lambda cls: home))
    vault_id = writer._register_obsidian_vault()

    config = json.loads(config_path.read_text(encoding="utf-8"))
    vaults = config["vaults"]
    assert vaults[vault_id]["path"] == str(writer.root)
    assert vaults[vault_id]["open"] is True
    # All pre-existing entries must remain exactly as they were.
    for key, value in original_vaults.items():
        assert vaults[key] == value


def test_slash_stop_commands_match_with_extra_text() -> None:
    phrases = {"quit", "exit", "stop recording"}
    # Exact phrase still works.
    assert _is_stop_intent("quit", phrases)
    assert _is_stop_intent("Stop Recording", phrases)
    # /end and /stop with trailing text trigger stop.
    assert _is_stop_intent("/end", phrases)
    assert _is_stop_intent("/end the meeting please", phrases)
    assert _is_stop_intent("/stop", phrases)
    assert _is_stop_intent("/stop now", phrases)
    # Substrings of stop words inside ordinary speech do not match.
    assert not _is_stop_intent("the API will exit cleanly when done", phrases)
    assert not _is_stop_intent("we'll quit the project", phrases)
    assert not _is_stop_intent("/endpoint analysis", phrases)


def test_write_entity_wikifies_plain_text_references_to_known_entities(tmp_path) -> None:
    """Reproduces the bug from 2026-05-06-untitled-meeting: agent writes plain-text targets
    in relationship lines, breaking Obsidian's graph view. Writer must wrap them mechanically.
    """
    writer = MeetingWriter.create(tmp_path / "meetings", "Test", "")
    # Pretend AI Build-out and Budget were created earlier in this meeting.
    writer.write_entity(
        "AI Build-out",
        "---\ntype: process\nsource: meeting\nconfidence: medium\naliases: []\n---\n\n# AI Build-out\n",
    )
    writer.write_entity(
        "Budget",
        "---\ntype: objective\nsource: meeting\nconfidence: medium\naliases: []\n---\n\n# Budget\n",
    )
    # Now write Bill with the same shape the broken agent emitted: plain-text targets.
    writer.write_entity(
        "Bill",
        (
            "---\ntype: person\nsource: meeting\nconfidence: medium\naliases: []\n---\n\n"
            "# Bill\n\n"
            "## Claims\n\n"
            "- Bill is connected to the budget for the AI Build-out. Evidence: [[notes#^note-000002]]\n\n"
            "## Relationships\n\n"
            "- consultant for AI Build-out. Evidence: [[transcript#^seg-000005]]\n"
            "- associated with Budget. Evidence: [[notes#^note-000002]]\n"
        ),
    )
    bill_md = (writer.entities_dir / "Bill.md").read_text(encoding="utf-8")
    # Plain-text references to peers must now be wikilinks.
    assert "[[AI Build-out]]" in bill_md
    assert "[[Budget]]" in bill_md
    # The bug was that these were unbracketed; assert no unbracketed remnants survive.
    assert "consultant for AI Build-out." not in bill_md.replace("[[AI Build-out]]", "<L>")
    assert "associated with Budget." not in bill_md.replace("[[Budget]]", "<L>")
    # The H1 stays unwrapped (Bill is the entity's own name in its heading).
    assert "# Bill\n" in bill_md
    # Pre-existing wikilinks (evidence refs) remain intact and not double-wrapped.
    assert "[[transcript#^seg-000005]]" in bill_md
    assert "[[[[" not in bill_md


def test_safe_obsidian_name_collapses_spelled_letter_sequences() -> None:
    """Diarization model emits 'K_K_R_' for spelled-out letters; we collapse to 'KKR'."""
    assert safe_obsidian_name("K_K_R_") == "KKR"
    assert safe_obsidian_name("A.B.C.") == "ABC"
    assert safe_obsidian_name("I-B-M") == "IBM"
    # Multi-letter-token names with underscores must NOT be collapsed.
    assert safe_obsidian_name("node_modules") == "node_modules"
    assert safe_obsidian_name("gpt-4o-transcribe") == "gpt-4o-transcribe"
    assert safe_obsidian_name("Acme Inc") == "Acme Inc"


def test_write_entity_canonicalizes_alias_wikilinks(tmp_path) -> None:
    """If [[Alias]] points at an entity that has Alias in its frontmatter, rewrite to canonical."""
    writer = MeetingWriter.create(tmp_path / "meetings", "Test", "")
    # KKR is canonical; "K_K_R_" is one of its aliases.
    writer.write_entity(
        "KKR",
        (
            "---\ntype: organization\nsource: meeting\nconfidence: medium\naliases:\n"
            "  - K_K_R_\n  - KKR Inc\n---\n\n# KKR\n"
        ),
    )
    # Now an entity that the agent wrote referring to [[K_K_R_]] should get canonicalized.
    writer.write_entity(
        "Josh",
        (
            "---\ntype: person\nsource: meeting\nconfidence: medium\naliases: []\n---\n\n# Josh\n\n"
            "## Relationships\n\n"
            "- works at [[K_K_R_]]. Evidence: [[transcript#^seg-000001]]\n"
        ),
    )
    josh = (writer.entities_dir / "Josh.md").read_text(encoding="utf-8")
    assert "[[KKR|K_K_R_]]" in josh or "[[KKR]]" in josh
    assert "[[K_K_R_]]" not in josh
    # Transclusion targets must be left alone.
    assert "[[transcript#^seg-000001]]" in josh


def test_write_entity_strips_self_wikilinks_in_own_body(tmp_path) -> None:
    """[[Budget|budget]] inside Budget.md must be unwrapped (no self-loop clutter)."""
    writer = MeetingWriter.create(tmp_path / "meetings", "Test", "")
    writer.write_entity(
        "Budget",
        (
            "---\ntype: concept\nsource: meeting\nconfidence: medium\naliases: []\n---\n\n"
            "# Budget\n\n"
            "## Claims\n\n"
            "- The [[Budget|budget]] is $200k. Evidence: [[transcript#^seg-000014]]\n"
            "- [[Budget]] covers travel and consultants. Evidence: [[transcript#^seg-000015]]\n"
        ),
    )
    body = (writer.entities_dir / "Budget.md").read_text(encoding="utf-8")
    assert "[[Budget|budget]]" not in body
    assert "[[Budget]]" not in body
    assert "The budget is $200k" in body
    assert "Budget covers travel" in body
    # Evidence wikilinks are not self-references; must remain.
    assert "[[transcript#^seg-000014]]" in body


def test_wikify_is_idempotent_and_preserves_frontmatter_and_code(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path / "meetings", "Test", "")
    writer.write_entity(
        "Sarah",
        "---\ntype: person\nsource: meeting\nconfidence: medium\naliases:\n  - Sarah Smith\n---\n\n# Sarah\n",
    )
    initial = (
        "---\ntype: process\nsource: meeting\nconfidence: medium\naliases:\n  - Sarah\n---\n\n"
        "# Onboarding\n\n"
        "```\n"
        "Sarah-CLI\n"  # inside fenced code; must NOT be wikified
        "```\n\n"
        "## Relationships\n\n"
        "- owned by [[Sarah]]. Evidence: [[transcript#^seg-000001]]\n"
    )
    writer.write_entity("Onboarding", initial)
    written = (writer.entities_dir / "Onboarding.md").read_text(encoding="utf-8")
    # The aliases entry "Sarah" inside frontmatter must remain plain.
    assert "  - Sarah\n" in written
    # The fenced code line must remain plain.
    assert "Sarah-CLI" in written
    assert "[[Sarah-CLI" not in written
    # Already-wikified [[Sarah]] in relationships must not be double-wrapped.
    assert written.count("[[Sarah]]") == 1
    # Idempotent: writing the produced output again should not change it.
    writer.write_entity("Onboarding", written)
    second = (writer.entities_dir / "Onboarding.md").read_text(encoding="utf-8")
    assert second == written


def test_diarize_fallback_only_on_auth_or_404() -> None:
    class FakeApiError(Exception):
        def __init__(self, message: str, status_code: int) -> None:
            super().__init__(message)
            self.status_code = status_code

    # 404 + diarize-flavored message → fall back.
    exc_404 = FakeApiError("Model gpt-4o-transcribe-diarize not found", 404)
    assert _looks_like_diarize_unavailable(exc_404, str(exc_404))

    # 401 + diarize-flavored message → fall back.
    exc_401 = FakeApiError("Invalid API key for diarized model", 401)
    assert _looks_like_diarize_unavailable(exc_401, str(exc_401))

    # 500 with diarized_json mentioned → do NOT fall back; that's a transient.
    exc_500 = FakeApiError("Internal server error processing diarized_json", 500)
    assert not _looks_like_diarize_unavailable(exc_500, str(exc_500))

    # Connection timeout → do NOT fall back.
    exc_timeout = Exception("Read timed out")
    assert not _looks_like_diarize_unavailable(exc_timeout, str(exc_timeout))

    # Strong textual signal without status code (older SDK wrappers).
    exc_text = Exception("model_not_found: gpt-4o-transcribe-diarize")
    assert _looks_like_diarize_unavailable(exc_text, str(exc_text))
