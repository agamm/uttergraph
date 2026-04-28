from __future__ import annotations

from uttergraph.audio import AudioQueueLog, AudioRecorder, InputDevice, QueuedAudioChunk, choose_input_device
from uttergraph.meeting import MeetingWriter


def test_audio_queue_pending_chunks(tmp_path) -> None:
    queue_path = tmp_path / "audio-queue.jsonl"
    chunk_path = tmp_path / "chunk-00000001.pcm"
    chunk_path.write_bytes(b"1234")
    log = AudioQueueLog(queue_path)
    chunk = QueuedAudioChunk(
        chunk_id="chunk-00000001",
        path=chunk_path,
        queued_at="2026-04-27T10:00:00",
        duration_ms=1,
        bytes_count=4,
    )

    log.mark_queued(chunk, source_sample_rate=48000)
    assert [item.chunk_id for item in log.pending_chunks()] == ["chunk-00000001"]

    log.mark_sent(chunk.chunk_id)
    assert [item.chunk_id for item in log.pending_chunks()] == ["chunk-00000001"]

    log.mark_transcribed([chunk.chunk_id], item_id="item_1")
    assert log.pending_chunks() == []


def test_audio_recorder_resume_uses_new_files(tmp_path) -> None:
    writer = MeetingWriter.create(tmp_path, "Acme Discovery", "")
    (writer.audio_dir / "raw-audio.wav").write_bytes(b"existing")
    (writer.chunks_dir / "chunk-00000003.pcm").write_bytes(b"old")
    device = InputDevice(index=1, name="Test Mic", default_samplerate=24000, max_input_channels=1)

    recorder = AudioRecorder(writer=writer, device=device)
    assert recorder.raw_wav_path.name == "raw-audio-0002.wav"

    recorder._write_chunk(b"\0\0" * 10, source_rate=24000)
    assert (writer.chunks_dir / "chunk-00000004.pcm").exists()


def test_prompted_audio_choice_uses_visible_position(monkeypatch) -> None:
    devices = [
        InputDevice(index=7, name="Conference Mic", default_samplerate=48000, max_input_channels=1),
        InputDevice(index=1, name="Laptop Mic", default_samplerate=48000, max_input_channels=1),
    ]
    monkeypatch.setattr("uttergraph.audio.list_input_devices", lambda: devices)
    monkeypatch.setattr("uttergraph.audio._default_input_device_index", lambda: None)

    chosen = choose_input_device(prompt=lambda *args, **kwargs: "1")
    assert chosen.name == "Conference Mic"

    preselected = choose_input_device("1")
    assert preselected.name == "Laptop Mic"
