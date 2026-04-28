# Uttergraph

Local-first meeting memory for Obsidian.

`uttergraph start` records a live meeting, saves raw audio locally, turns speech into diarized transcript chunks, and writes an Obsidian vault with transcript, notes, entities, action items, and a final summary.

## Quick Start

```sh
uv sync
echo "OPENAI_API_KEY=..." > .env
uv run uttergraph start
```

During the meeting, type natural-language notes or corrections directly into the TUI:

```text
other speaker is Sarah
that product is NetSuite, not QuickBooks
look up Acme's product lines
```

Press `Ctrl+C` to pause safely. Run `uttergraph start` again to resume, delete and restart, or create a new meeting.

## What It Writes

Each meeting becomes its own Obsidian-compatible vault under `meetings/`:

- `transcript.md` with evidence block IDs
- `notes.md` for manual interventions
- `entities/` with flat wikilinked markdown files
- `actions.md`, `open_ended.md`, and `summary.md`
- `audio/` with raw WAV capture and queued chunks
- `.uttergraph/` append-only event queues and a small graph memory file

## Why It Works In Real Meetings

Recording is the source of truth. Network and model work consume the local audio queue, so API failures do not stop capture. Graph updates are queued too: fast near the start, then batched more over time to reduce model calls in longer meetings.

## Privacy

Meeting files and audio stay local by default. Uttergraph sends audio and graph/summary prompts to the OpenAI API only for transcription and agent processing. The app requires `OPENAI_API_KEY` and does not hardcode credentials.
