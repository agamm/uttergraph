# Uttergraph Plan

## Idea

Uttergraph helps turn a live client meeting into an Obsidian knowledge graph while the meeting is happening.

The user records a physical meeting from their computer, watches rolling diarized dictation in a CLI, types natural-language corrections or notes when needed, and opens the generated meeting directory in Obsidian to see entities and relationships emerge.

The core client-discovery use case is understanding:

- people
- job roles
- companies
- software
- processes
- problems
- goals
- metrics
- decisions
- action items
- risks
- relationships between all of the above

## MVP Command Flow

```sh
uttergraph start
```

Expected flow:

1. Ask for meeting title/client and optional background context.
2. Create a new meeting directory.
3. Let the user choose an audio input source.
4. Start local raw audio recording.
5. Start diarized dictation from queued local WAV chunks.
6. Show streaming partial text and completed speaker-labeled segments as they arrive.
7. Keep CLI input open for natural-language notes/corrections.
8. Auto-write Obsidian markdown files as transcript turns arrive.
9. Try to open Obsidian on the meeting directory.

Example natural-language CLI inputs:

- `other speaker is Sarah`
- `that software is NetSuite, not QuickBooks`
- `note that approvals happen outside the ERP`
- `look up Acme's product lines`

## Meeting Directory Shape

First version:

```text
2026-04-27-acme-discovery/
├── transcript.md
├── notes.md
├── graph.md
├── actions.md
├── entities/
├── research/
├── audio/
└── .uttergraph/
    ├── state.json
    ├── events.jsonl
    ├── audio-queue.jsonl
    ├── graph-queue.jsonl
    └── graph-memory.json
```

`transcript.md` contains speech transcript with block IDs.

`notes.md` contains user-typed manual notes and corrections with block IDs.

`graph.md` can contain a human-readable meeting map and optional Mermaid diagram.

`actions.md` contains action items as Obsidian task lists.

`entities/` contains flat markdown files for all entities.

`research/` contains web research artifacts and citations.

`audio/` contains raw local meeting audio and any chunk files needed for queue/recovery.

`.uttergraph/` contains implementation state, append-only logs for audio and graph work, and the graph agent's small rolling memory.

## Live Pipeline

The live pipeline should be:

```text
audio input
  -> local recorder
  -> durable audio queue
  -> diarized dictation
  -> transcript writer
  -> graph agent
  -> Obsidian markdown files
```

The local recorder should not depend on network/API availability.

The graph agent should process completed transcript turns rather than noisy partial deltas whenever possible.

Graph updates should use a durable queue so Ctrl+C or API failures do not drop markdown work. Early in a meeting,
batch only briefly for responsiveness; as the meeting gets longer, accumulate larger transcript batches to reduce
model calls and cost.

## Offline / Failure Behavior

If network or OpenAI API access fails:

1. Keep recording local audio.
2. Keep writing queued audio chunk metadata.
3. Show `offline, recording... transcription behind`.
4. Resume transcription from pending queued chunks when possible.

This is the simple robustness model: capture first, process when possible.

## Audio Format Plan

Use WAV/PCM for MVP because it is simple, lossless, and appropriate as a recovery source.

Outbound audio to OpenAI should be rolling local WAV chunks sent to the Transcriptions API with `gpt-4o-transcribe-diarize`, `response_format="diarized_json"`, `stream=true`, and `chunking_strategy="auto"`.

The Transcriptions API has upload-size constraints, so keep live chunks short and durable. This gives live-ish diarized segments while preserving a complete raw WAV as the source of truth.

## Graph Writing Model

Entity files should be simple markdown documents with frontmatter and evidence.

Example:

```md
---
type: software
source: meeting
confidence: medium
aliases:
  - Hubspot
---

# HubSpot

## Evidence

- [[transcript#^seg-00042]] Used for intake.

## Relationships

- Supports [[Intake Process]]
- Used by [[Operations Team]]
```

Every claim should be traceable to transcript, manual note, or web source.

## Web Research

The agent can decide to do web research when useful, especially when background context would improve understanding of a client or product.

Caveat: web research must be labeled as `source: web` and visibly separated from meeting-derived facts.

## MVP Non-Goals

Do not implement these in MVP:

- a second live transcription or diarization path
- post-meeting proposed-fixes workflow
- human approval workflow before every graph write
- global cross-meeting graph
- nested entity folder taxonomy
- complex slash-command grammar
- database-backed state unless local files become clearly insufficient

## Caveats

The diarized Transcriptions API is the right current shape when speaker labels matter. It is less instant than socket-level transcription because the app uploads rolling chunks and speaker labels finalize per segment.

Speaker labels in MVP are best-effort and should be corrected through natural-language user input. Labels may reset across chunks.

Saved raw audio exists for robustness and future recovery, not as a duplicate live transcription path.

The graph may be slightly delayed because it should generally react to completed transcript turns rather than partial transcript deltas.

Opening Obsidian is convenience only. The CLI must continue even if Obsidian is not installed or fails to open.
