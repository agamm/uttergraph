from __future__ import annotations

import json
import queue

from uttergraph.audio import AudioQueueLog, QueuedAudioChunk, write_wav
from uttergraph.dictation import DictationConfig, DictationTranscriber
from uttergraph.meeting import MeetingWriter


class FakeGraph:
    def __init__(self) -> None:
        self.turns: list[str] = []

    def process_transcript_turn(self, text, evidence):  # type: ignore[no-untyped-def]
        self.turns.append(text)


class FakeTranscriptions:
    def __init__(self, response) -> None:  # type: ignore[no-untyped-def]
        self.response = response
        self.requests: list[dict] = []

    def create(self, file, **request):  # type: ignore[no-untyped-def]
        self.requests.append(dict(request))
        if isinstance(self.response, BaseException):
            raise self.response
        return iter(self.response)


class FakeAudio:
    def __init__(self, response) -> None:  # type: ignore[no-untyped-def]
        self.transcriptions = FakeTranscriptions(response)


class FakeClient:
    def __init__(self, response) -> None:  # type: ignore[no-untyped-def]
        self.audio = FakeAudio(response)


class FailingAfterSegment:
    def __iter__(self):  # type: ignore[no-untyped-def]
        yield {
            "type": "transcript.text.segment",
            "id": "seg_0",
            "speaker": "A",
            "start": 0.0,
            "end": 1.0,
            "text": "Partial text before failure.",
        }
        raise RuntimeError("stream failed")


def make_chunk(
    writer: MeetingWriter,
    log: AudioQueueLog,
    chunk_id: str = "chunk-00000001",
    *,
    sample_value: int = 1000,
) -> QueuedAudioChunk:
    path = writer.chunks_dir / (chunk_id + ".wav")
    sample = int(sample_value).to_bytes(2, "little", signed=True)
    write_wav(path, sample * 2400, 24000)
    chunk = QueuedAudioChunk(
        chunk_id=chunk_id,
        path=path,
        queued_at="2026-04-27T10:00:00",
        duration_ms=100,
        bytes_count=path.stat().st_size,
    )
    log.mark_queued(chunk, source_sample_rate=24000)
    return chunk


def test_streaming_diarized_segments_write_transcript_and_graph(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Dictation Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    graph = FakeGraph()
    client = FakeClient(
        [
            {"type": "transcript.text.delta", "delta": "Hello"},
            {
                "type": "transcript.text.segment",
                "speaker": "A",
                "start": 0.0,
                "end": 1.2,
                "text": "Hello from Sarah.",
            },
            {"type": "transcript.text.done", "text": "Hello from Sarah."},
        ]
    )
    transcriber = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=graph,
        config=DictationConfig(api_key="", stream=True),
        client=client,
    )

    transcriber._process_chunk(chunk)

    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert "**Speaker A**" in transcript
    assert "Hello from Sarah." in transcript
    assert graph.turns == ["Hello from Sarah."]
    assert log.pending_chunks() == []
    request = client.audio.transcriptions.requests[0]
    assert request["model"] == "gpt-4o-transcribe-diarize"
    assert request["response_format"] == "diarized_json"
    assert request["chunking_strategy"] == "auto"
    assert request["stream"] is True


def test_silent_dictation_chunk_is_marked_done_without_graph_write(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Silence Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log, sample_value=0)
    graph = FakeGraph()
    client = FakeClient([{"type": "transcript.text.done", "text": ""}])
    transcriber = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=graph,
        config=DictationConfig(api_key="", stream=True),
        client=client,
    )

    transcriber._process_chunk(chunk)

    assert graph.turns == []
    assert log.pending_chunks() == []
    assert client.audio.transcriptions.requests == []
    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert "Unknown speaker" not in transcript
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "dictation.chunk_skipped_local_silence" for event in events)


def test_dictation_error_leaves_chunk_pending_for_resume(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Retry Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    client = FakeClient(RuntimeError("network down"))
    monkeypatch.setattr("uttergraph.dictation.time.sleep", lambda seconds: None)
    transcriber = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=DictationConfig(api_key="", stream=True),
        client=client,
    )

    transcriber._process_chunk(chunk)

    assert [item.chunk_id for item in log.pending_chunks()] == [chunk.chunk_id]
    events = [json.loads(line) for line in writer.events_path.read_text(encoding="utf-8").splitlines()]
    assert any(event["type"] == "dictation.error" for event in events)


def test_replayed_partial_chunk_does_not_duplicate_written_segment(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Replay Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    monkeypatch.setattr("uttergraph.dictation.time.sleep", lambda seconds: None)
    first = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient(FailingAfterSegment()),
    )

    first._process_chunk(chunk)

    assert [item.chunk_id for item in log.pending_chunks()] == [chunk.chunk_id]
    retry_graph = FakeGraph()
    retry = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=retry_graph,
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient(
            [
                {
                    "type": "transcript.text.segment",
                    "id": "seg_0",
                    "speaker": "A",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Partial text before failure.",
                }
            ]
        ),
    )

    retry._process_chunk(chunk)

    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert transcript.count("Partial text before failure.") == 1
    assert retry_graph.turns == []
    assert log.pending_chunks() == []


def test_replayed_done_text_does_not_duplicate_prior_segment(monkeypatch, tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Replay Done Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    monkeypatch.setattr("uttergraph.dictation.time.sleep", lambda seconds: None)
    first = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient(FailingAfterSegment()),
    )

    first._process_chunk(chunk)

    retry_graph = FakeGraph()
    retry = DictationTranscriber(
        incoming_chunks=queue.Queue(),
        queue_log=log,
        writer=writer,
        graph=retry_graph,
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient([{"type": "transcript.text.done", "text": "Partial text before failure."}]),
    )

    retry._process_chunk(chunk)

    transcript = writer.transcript_path.read_text(encoding="utf-8")
    assert transcript.count("Partial text before failure.") == 1
    assert retry_graph.turns == []
    assert log.pending_chunks() == []


def test_incoming_chunk_is_skipped_after_pending_log_already_transcribed(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Duplicate Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    log.mark_transcribed([chunk.chunk_id], item_id="dictation:" + chunk.chunk_id)
    incoming: "queue.Queue[QueuedAudioChunk]" = queue.Queue()
    incoming.put(chunk)
    transcriber = DictationTranscriber(
        incoming_chunks=incoming,
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient([]),
    )

    assert transcriber._next_chunk() is None


def test_stop_without_drain_leaves_pending_chunks_for_resume(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Pause Test", "")
    log = AudioQueueLog(writer.audio_queue_path)
    chunk = make_chunk(writer, log)
    incoming: "queue.Queue[QueuedAudioChunk]" = queue.Queue()
    incoming.put(chunk)
    transcriber = DictationTranscriber(
        incoming_chunks=incoming,
        queue_log=log,
        writer=writer,
        graph=FakeGraph(),
        config=DictationConfig(api_key="", stream=True),
        client=FakeClient([]),
    )

    assert transcriber.stop(timeout=0.1, drain=False) is True

    assert [item.chunk_id for item in log.pending_chunks()] == [chunk.chunk_id]
