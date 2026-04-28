# Uttergraph

Uttergraph is a local CLI meeting tool. The first product surface is:

```sh
uttergraph start
```

For local development:

```sh
uv run uttergraph start
```

Set `OPENAI_API_KEY` in `.env` or the shell before starting. Uttergraph fails before recording if the key is missing.

Meeting output defaults to `./meetings/<date-title>/` and is Obsidian-compatible markdown plus raw WAV audio, rolling WAV transcription chunks, and `.uttergraph` event logs.

Useful options:

```sh
uv run uttergraph start --title "Acme Discovery" --context "ERP evaluation"
uv run uttergraph start --input-device 2 --no-obsidian
```

During a meeting, the CLI shows a Rich terminal UI with a sliding live dictation window, a note input line, and actions when there is something useful to show. Type natural-language notes such as `other speaker is Sarah` or `that software is NetSuite, not QuickBooks`. Every line is saved to `notes.md`. Type `stop recording` to finish, or press Ctrl+C to pause.

Ctrl+C pauses the meeting. Running `uv run uttergraph start` again asks whether to resume the latest paused meeting, delete it and reuse the same meeting name, or start a different new meeting. Use `--new` to force a fresh meeting.

Transcription uses OpenAI `gpt-4o-transcribe-diarize` through the Speech to text Transcriptions API. It uploads short local WAV chunks from the durable queue, so speaker-labeled transcript segments appear after each chunk is captured and processed rather than at true word-by-word latency.

At the end of recording, Uttergraph writes `summary.md` and shows a short recap with what was discussed, action items, and insights.

## Privacy

Raw audio, transcripts, notes, graph files, and event logs are stored locally in the meeting vault. Uttergraph sends audio and graph/summary prompts to the OpenAI API for transcription and agent processing.

OpenAI states that API inputs and outputs are not used to train or improve OpenAI models by default unless you explicitly opt in to share data. Uttergraph also disables OpenAI Agents SDK tracing by default to avoid storing extra meeting traces. Current OpenAI docs list `/v1/audio/transcriptions` as no training use, no abuse-monitoring retention, no application-state retention, and Zero Data Retention eligible. See:

- https://developers.openai.com/api/docs/guides/your-data
- https://developers.openai.com/api/docs/guides/speech-to-text
