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

Meeting output defaults to `./meetings/<date-title>/` and is Obsidian-compatible markdown plus raw WAV audio and `.uttergraph` event logs.

Useful options:

```sh
uv run uttergraph start --title "Acme Discovery" --context "ERP evaluation"
uv run uttergraph start --input-device 2 --no-obsidian
```

During a meeting, the CLI shows a Rich terminal UI with a sliding transcript window, a note input line, and actions/insights when there is something useful to show. Type natural-language notes such as `other speaker is Sarah` or `that software is NetSuite, not QuickBooks`. Every line is saved to `notes.md`. Type `stop recording` or press Ctrl+C to end the capture.

Ctrl+C pauses the meeting. Running `uv run uttergraph start` again asks whether to resume the latest paused meeting or start a new one. Use `--new` to force a fresh meeting.

At the end of recording, Uttergraph writes `summary.md` and shows a short recap with what was discussed, action items, and insights.

## Privacy

Raw audio, transcripts, notes, graph files, and event logs are stored locally in the meeting vault. Uttergraph sends audio and graph/summary prompts to the OpenAI API for transcription and agent processing.

OpenAI states that API inputs and outputs are not used to train or improve OpenAI models by default unless you explicitly opt in to share data. Uttergraph also disables OpenAI Agents SDK tracing by default to avoid storing extra meeting traces. OpenAI may still retain API abuse-monitoring logs by default. See:

- https://platform.openai.com/docs/models/how-we-use-your-data
- https://openai.com/policies/api-data-usage-policies/
