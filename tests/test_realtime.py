from __future__ import annotations

import json
import queue

from uttergraph.audio import AudioQueueLog, QueuedAudioChunk
from uttergraph.meeting import MeetingWriter
from uttergraph.realtime import RealtimeConfig, RealtimeTranscriber


class FakeGraph:
    def __init__(self) -> None:
        self.turns: list[str] = []

    def process_transcript_turn(self, text, evidence):  # type: ignore[no-untyped-def]
        self.turns.append(text)


class FakeWebSocket:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []

    def send(self, message: str) -> None:
        self.messages.append(json.loads(message))


def test_pending_audio_replay_drains_past_first_batch(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Replay Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    for index in range(120):
        chunk_id = "chunk-" + str(index + 1).zfill(8)
        path = writer.chunks_dir / (chunk_id + ".pcm")
        path.write_bytes(b"\0\0")
        log.mark_queued(
            QueuedAudioChunk(
                chunk_id=chunk_id,
                path=path,
                queued_at="2026-04-27T10:00:00",
                duration_ms=1,
                bytes_count=2,
            ),
            source_sample_rate=24000,
        )

    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=RealtimeConfig(api_key="test", stream_commit_ms=0),
    )
    ws = FakeWebSocket()
    sent: set[str] = set()

    transcriber._send_pending(ws, sent, max_batch=50)
    transcriber._send_pending(ws, sent, max_batch=50)
    transcriber._send_pending(ws, sent, max_batch=50)

    append_messages = [message for message in ws.messages if message["type"] == "input_audio_buffer.append"]
    assert len(append_messages) == 120


def test_streaming_transcripts_are_coalesced_before_markdown(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Coalesce Test", "")
    graph = FakeGraph()
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=AudioQueueLog(writer.audio_queue_path),
        writer=writer,
        graph=graph,
        config=RealtimeConfig(
            api_key="test",
            stream_commit_ms=1000,
            transcript_flush_words=100,
            transcript_flush_seconds=999,
        ),
    )

    transcriber._handle_completed_transcript("Hello", "item_1")
    transcriber._handle_completed_transcript("world.", "item_2")

    assert "Hello" not in writer.transcript_path.read_text(encoding="utf-8")
    assert graph.turns == []

    transcriber._flush_transcript_buffer(force=True)

    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert "Hello world." in transcript
    assert graph.turns == ["Hello world."]


def test_default_realtime_session_uses_server_vad(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "VAD Test", "")
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=AudioQueueLog(writer.audio_queue_path),
        writer=writer,
        graph=FakeGraph(),
        config=RealtimeConfig(api_key="test"),
    )
    transcriber._wait_for_session_update = lambda ws: None  # type: ignore[method-assign]
    ws = FakeWebSocket()

    transcriber._configure_session(ws)

    session = ws.messages[0]["session"]
    turn_detection = session["audio"]["input"]["turn_detection"]
    assert turn_detection["type"] == "server_vad"
    assert session["audio"]["input"]["noise_reduction"] == {"type": "far_field"}
    assert session["include"] == ["item.input_audio_transcription.logprobs"]


def test_manual_stream_commit_disables_server_vad(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Manual Commit Test", "")
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=AudioQueueLog(writer.audio_queue_path),
        writer=writer,
        graph=FakeGraph(),
        config=RealtimeConfig(api_key="test", stream_commit_ms=1000),
    )
    transcriber._wait_for_session_update = lambda ws: None  # type: ignore[method-assign]
    ws = FakeWebSocket()

    transcriber._configure_session(ws)

    session = ws.messages[0]["session"]
    assert session["audio"]["input"]["turn_detection"] is None


def test_vad_no_speech_shutdown_clears_pending_chunks_without_commit(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Silence Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk_path = writer.chunks_dir / "chunk-00000001.pcm"
    chunk_path.write_bytes(b"\0\0" * 12000)
    chunk = QueuedAudioChunk(
        chunk_id="chunk-00000001",
        path=chunk_path,
        queued_at="2026-04-27T10:00:00",
        duration_ms=500,
        bytes_count=24000,
    )
    log.mark_queued(chunk, source_sample_rate=24000)
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=RealtimeConfig(api_key="test"),
    )
    ws = FakeWebSocket()

    transcriber._send_chunk(ws, chunk)
    transcriber._mark_open_buffer_no_speech("vad_no_speech_shutdown")

    assert [message["type"] for message in ws.messages] == ["input_audio_buffer.append"]
    assert log.pending_chunks() == []
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "realtime.no_speech_audio_skipped" for event in events)


def test_low_confidence_transcript_is_not_written_to_graph(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Confidence Test", "")
    graph = FakeGraph()
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=AudioQueueLog(writer.audio_queue_path),
        writer=writer,
        graph=graph,
        config=RealtimeConfig(api_key="test", min_transcript_logprob=-2.0),
    )

    transcriber._handle_completed_transcript("The sky is clear.", "item_1", average_logprob=-3.5)

    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert "The sky is clear." not in transcript
    assert graph.turns == []
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "realtime.transcript_dropped_low_confidence" for event in events)


def test_average_logprob_reads_nested_realtime_shape(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Logprob Test", "")
    transcriber = RealtimeTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=AudioQueueLog(writer.audio_queue_path),
        writer=writer,
        graph=FakeGraph(),
        config=RealtimeConfig(api_key="test"),
    )

    average = transcriber._average_logprob(
        {
            "logprobs": [
                {"token": "hello", "logprob": -0.5},
                {"token": "world", "logprob": -1.5},
            ]
        }
    )

    assert average == -1.0
