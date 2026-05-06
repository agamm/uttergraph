# Uttergraph

> **Status: proof of concept.** This is an experimental tool. Expect rough edges, breaking changes, and bugs. The audio and graph pipelines have been driven by hand on macOS only; Linux is best-effort and Windows is untested. Use it on real meetings at your own risk and keep a backup recorder running if the meeting matters.

Local-first meeting memory for Obsidian.

`uttergraph start` records a live meeting, transcribes it with diarized speaker labels, and writes a per-meeting Obsidian vault: transcript, manual notes, an entity graph, action items, and a final summary. The graph agent picks node types and organizer hubs that fit the *kind* of meeting it's listening to — discovery call, retro, paper reading, hiring debrief, or just a planning chat — instead of forcing one taxonomy.

## How it works

```text
                ┌─────────────────────┐
                │     microphone      │
                └──────────┬──────────┘
                           │ 16-bit PCM, 24 kHz mono
                           ▼
       ┌────────────────────────────────────────┐
       │ AudioRecorder                          │
       │  · writes raw-audio.wav (source of     │
       │    truth, never deleted)               │
       │  · slices ~5s WAV chunks               │
       │  · enqueues each chunk (durable JSONL) │
       └────────────────────────────┬───────────┘
                                    │
                                    ▼
       ┌────────────────────────────────────────┐
       │ DictationTranscriber                   │
       │  · sends chunks to OpenAI              │
       │    `gpt-4o-transcribe-diarize`         │
       │  · falls back to plain transcribe      │
       │    if diarized model is unavailable    │
       │  · retries with exponential backoff    │
       │  · skips silent chunks locally (RMS)   │
       └────────────────────────────┬───────────┘
                                    │  (speaker, text, evidence_ref)
                                    ▼
       ┌────────────────────────────────────────┐                ┌───────────────────────┐
       │ MeetingWriter                          │ ◀──────────────│ Manual notes (TUI)    │
       │  · transcript.md (block IDs)           │  user input    │ "other speaker is     │
       │  · notes.md, actions.md, summary.md    │                │  Sarah"               │
       │  · entities/<Name>.md (atomic writes)  │                └───────────────────────┘
       │  · graph.md (derived index)            │
       │  · .uttergraph/ event log + queues     │
       └────────────────────────────┬───────────┘
                                    │  (transcript turn / manual note)
                                    ▼
       ┌────────────────────────────────────────┐
       │ GraphWorker (durable serial queue)     │
       │  · batches transcript turns over time  │
       │  · invokes the graph agent             │
       │  · runs a consolidator every N turns   │
       │  · runs the summarizer at meeting end  │
       └────────────────────────────┬───────────┘
                                    │
                                    ▼
       ┌────────────────────────────────────────┐
       │ Graph agent (OpenAI Agents SDK)        │
       │  1. Picks meeting_kind on first batch  │
       │     (label, node_types, hubs) and      │
       │     commits it to graph-memory.json    │
       │  2. Edits Obsidian markdown via tools: │
       │       write_entity / delete_entity     │
       │       append_action / append_open_…    │
       │       file_research_request            │
       │       update_graph_memory              │
       │  3. Re-emits existing entities to add  │
       │     claims/relationships, never drops  │
       │     prior evidence                     │
       └────────────────────────────────────────┘
                                    │
                                    ▼
                ┌───────────────────────────────┐
                │  Obsidian vault on disk       │
                │  → graph view, backlinks,     │
                │    block references, search   │
                └───────────────────────────────┘
```

The local recorder is the source of truth. If the OpenAI API is unreachable, recording keeps going and chunks stay queued in `.uttergraph/audio-queue.jsonl`. Transcription and graph extraction resume from the queue when connectivity returns or the next time you run `uttergraph start`.

## Quick start

```sh
uv sync
echo "OPENAI_API_KEY=sk-..." > .env
uv run uttergraph start
```

You'll be asked for a meeting title and an audio input device on first run. Then type natural-language notes or corrections directly into the TUI as the meeting unfolds:

```text
other speaker is Sarah
that product is NetSuite, not QuickBooks
look up Acme's product lines
```

End the meeting by typing a `/end` slash command (e.g. `/end`, `/stop`, `/end this meeting`) or one of the English phrases `quit`, `exit`, `stop recording`, `end meeting`, etc. Press `Ctrl+C` to pause without finishing. Run `uttergraph start` again to resume the paused meeting, delete it, or start a new one.

## What gets written per meeting

Each meeting becomes its own Obsidian-compatible vault under your meetings directory (default: `~/Documents/Uttergraph/meetings/`):

```text
2026-04-27-acme-discovery/
├── transcript.md          # Speaker-labeled turns with ^seg-NNNNNN block IDs
├── notes.md               # Your manual interventions
├── actions.md             # Task-list checkboxes with evidence
├── open_ended.md          # Insights that don't belong on a single entity
├── summary.md             # Final summary (written at meeting end)
├── graph.md               # Derived list of every entity (auto-regenerated)
├── entities/              # One markdown file per entity, flat
│   ├── Sarah.md
│   ├── NetSuite.md
│   └── …
├── research/              # Web research requests the agent filed
├── audio/
│   ├── raw-audio.wav      # Lossless full-meeting capture
│   └── chunks/            # Rolling chunks fed to transcription
└── .uttergraph/
    ├── state.json         # Resume metadata
    ├── events.jsonl       # Append-only event log
    ├── audio-queue.jsonl  # Durable transcription queue
    ├── graph-queue.jsonl  # Durable graph extraction queue
    └── graph-memory.json  # meeting_kind + canonical entities + threads
```

## Privacy & cost

- **What stays local:** all meeting files (transcripts, notes, entities, graph, raw WAV).
- **What goes to OpenAI:** audio chunks (for transcription), and per-batch prompts containing the recent transcript + entity catalog (for graph extraction, consolidation, summary).
- **Cost:** depends heavily on conversation density and your model choices. A rough rule of thumb at default models is single-digit dollars per hour. Run a 10-minute test meeting first if cost matters to you, then check the per-call token counts in `.uttergraph/events.jsonl`. Tune via `UTTERGRAPH_AGENT_MODEL` / `UTTERGRAPH_CONSOLIDATE_MODEL` / `UTTERGRAPH_DICTATION_MODEL`.
- Uttergraph requires `OPENAI_API_KEY` and does not hardcode credentials anywhere. There is no telemetry.

## Configuration

`uttergraph` reads `.env` from, in order: the current directory → `$XDG_CONFIG_HOME/uttergraph/.env` → `~/.config/uttergraph/.env` → process environment.

| Variable                          | Default                          | Purpose                                                |
| --------------------------------- | -------------------------------- | ------------------------------------------------------ |
| `OPENAI_API_KEY`                  | *(required)*                     | OpenAI API access.                                     |
| `UTTERGRAPH_AGENT_MODEL`          | `gpt-4.1-mini`                   | Graph extraction agent.                                |
| `UTTERGRAPH_CONSOLIDATE_MODEL`    | `gpt-4.1`                        | Entity consolidator + summarizer.                      |
| `UTTERGRAPH_DICTATION_MODEL`      | `gpt-4o-transcribe-diarize`      | Transcription model. Falls back to `gpt-4o-transcribe` if diarization isn't available. |
| `UTTERGRAPH_LANGUAGE`             | `en`                             | ISO-639-1 transcription language hint.                 |
| `UTTERGRAPH_MEETINGS_DIR`         | `~/Documents/Uttergraph/meetings` | Where meeting vaults are created.                      |
| `UTTERGRAPH_CHUNK_MS`             | `5000`                           | Audio chunk length in milliseconds.                    |
| `UTTERGRAPH_GRAPH_TIMEOUT`        | `90`                             | Per-batch agent call timeout (seconds).                |
| `UTTERGRAPH_GRAPH_PARALLELISM`    | `1`                              | Parallel graph extraction batches (1–4).               |
| `UTTERGRAPH_CONSOLIDATE_INTERVAL` | `5`                              | Run consolidator every N successful task updates.      |
| `UTTERGRAPH_SILENCE_RMS_THRESHOLD`| `80`                             | Skip chunks below this RMS as silence.                 |
| `UTTERGRAPH_SKIP_KEY_CHECK`       | *(unset)*                        | Set to `1` to bypass the startup `models.list()` ping. |
| `UTTERGRAPH_QUIET`                | *(unset)*                        | Set to `1` to suppress the cost/privacy startup banner.|

CLI flags: `--title`, `--context`, `--meetings-dir`, `--input-device`, `--new`, `--no-obsidian`, `--no-register-obsidian-vault`.

## Why it works in real meetings

Recording is the source of truth. Network and model work consume the local audio queue, so API failures do not stop capture. Graph updates are queued too: fast and small near the start, then batched larger and longer over time to reduce model calls in long meetings. Markdown writes are atomic, so Obsidian readers never see a torn entity file.

## Adapting to your meeting type

On the first batch, the graph agent classifies the conversation (`client discovery`, `engineering retro`, `paper reading group`, `hiring debrief`, `family trip planning`, etc.) and writes a `meeting_kind` object into `.uttergraph/graph-memory.json`:

```json
{
  "meeting_kind": {
    "label": "engineering retro",
    "node_types": ["incident", "system", "owner", "action", "root cause"],
    "hubs": ["What went well", "What hurt", "Action items"]
  }
}
```

Every subsequent batch reuses that vocabulary, so a single meeting stays internally consistent. You can override the agent's choice by editing `graph-memory.json` directly between batches; the next call will pick it up.

## Support matrix

- **macOS:** primary target. The Obsidian launcher uses `open -a Obsidian`.
- **Linux:** the recording, transcription, and graph pipeline work; the Obsidian auto-launch is a no-op (open the meeting directory yourself).
- **Windows:** untested. PortAudio (`sounddevice`) supports it, but the launcher is mac-only.

By default Uttergraph adds one entry for the new meeting to `~/Library/Application Support/obsidian/obsidian.json` and uses the `obsidian://` URL scheme to focus it. Without that registration Obsidian would just bring whatever vault was last open to the front, ignoring the new meeting. Uttergraph never quits a running Obsidian and never modifies or removes other vault entries. Pass `--no-register-obsidian-vault` to skip the registration step (the URI switch will then likely fail and you'll have to switch vaults manually).

## Troubleshooting

- **"OPENAI_API_KEY is required"** — `uttergraph start` looks at CWD `.env`, then `$XDG_CONFIG_HOME/uttergraph/.env`, then `~/.config/uttergraph/.env`, then the process environment. Pick one and set the key.
- **"OpenAI rejected the API key (401)" / "OpenAI key probe failed (likely offline)"** — startup pings `models.list()` once. A 401 keeps the meeting going but transcription/extraction will fail until you fix the key. A network error is logged as offline; recording still starts and queued chunks process when connectivity returns. Set `UTTERGRAPH_SKIP_KEY_CHECK=1` to skip the ping entirely.
- **No audio devices found** — macOS needs Microphone permission for your terminal/IDE under System Settings → Privacy & Security → Microphone.
- **Every chunk is "silent"** — Uttergraph auto-calibrates the silence floor from the first few chunks (clamped between 30 and 200 RMS), so this should self-correct after ~20 seconds. If it's still wrong, override with `UTTERGRAPH_SILENCE_RMS_THRESHOLD=30` or check input gain. Look for `dictation.silence_calibrated` in `.uttergraph/events.jsonl` to see what was picked.
- **Diarization not available on your account** — Uttergraph automatically falls back to plain `gpt-4o-transcribe` and labels everyone `Unknown speaker` on the first 401/404. You can force it with `UTTERGRAPH_DICTATION_MODEL=gpt-4o-transcribe`.
- **Obsidian opened the wrong vault (an older meeting)** — Uttergraph registers the new meeting in `obsidian.json` and uses `obsidian://open?vault=…` to switch focus. If you passed `--no-register-obsidian-vault`, drop it. If registration succeeded but the URI switch failed, the launcher prints the meeting path so you can click it in Obsidian's vault picker.
- **Pending audio after Ctrl+C** — that's expected. Run `uttergraph start` again to resume; the queue will drain before new chunks arrive.

## Project layout

```text
src/uttergraph/
├── cli.py        # `uttergraph start` entry point, env loading, banner
├── audio.py      # Local recorder + durable chunk queue
├── dictation.py  # OpenAI transcription with diarization + fallback
├── meeting.py    # MeetingWriter, atomic file writes, graph memory
├── graph.py      # GraphAgent, GraphWorker, prompts (extract/consolidate/summarize)
├── tui.py        # Textual TUI
└── console.py    # Worker-thread → TUI thunks + setup prompts
```

Every claim in the graph is traceable to either `[[transcript#^seg-NNNNNN]]` (audio evidence), `[[notes#^note-NNNNNN]]` (manual correction), or a `research/<name>.md` file (web). Web-derived facts are never silently merged with meeting-derived facts.

## License

MIT — see [LICENSE](./LICENSE).
