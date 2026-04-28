# Uttergraph Plan

## Idea

Uttergraph helps turn a live client meeting into an Obsidian knowledge graph while the meeting is happening.

The user records a physical meeting from their computer, watches live transcription in a CLI, types natural-language corrections or notes when needed, and opens the generated meeting directory in Obsidian to see entities and relationships emerge.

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
5. Start Realtime transcription.
6. Show live spoken text.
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
    └── audio-queue.jsonl
```

`transcript.md` contains speech transcript with block IDs.

`notes.md` contains user-typed manual notes and corrections with block IDs.

`graph.md` can contain a human-readable meeting map and optional Mermaid diagram.

`actions.md` contains action items as Obsidian task lists.

`entities/` contains flat markdown files for all entities.

`research/` contains web research artifacts and citations.

`audio/` contains raw local meeting audio and any chunk files needed for queue/recovery.

`.uttergraph/` contains implementation state and append-only logs.

## Live Pipeline

The live pipeline should be:

```text
audio input
  -> local recorder
  -> durable audio queue
  -> realtime transcription
  -> transcript writer
  -> graph agent
  -> Obsidian markdown files
```

The local recorder should not depend on network/API availability.

The graph agent should process completed transcript turns rather than noisy partial deltas whenever possible.

## Offline / Failure Behavior

If network or OpenAI API access fails:

1. Keep recording local audio.
2. Keep writing queued audio chunk metadata.
3. Show `offline, recording... transcription behind`.
4. Resume transcription from pending queued chunks when possible.

This is the simple robustness model: capture first, process when possible.

## Audio Format Plan

Use WAV/PCM for MVP because it is simple, lossless, and appropriate as a recovery source.

Outbound audio to Realtime should be converted/resampled to the current documented Realtime transcription format, currently PCM at 24 kHz mono.

The regular Transcriptions API has upload-size constraints, so it is not the live path. A future recovery pass can chunk saved audio below API limits and avoid splitting mid-sentence where possible.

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

- live diarization as a second transcription path
- post-meeting proposed-fixes workflow
- human approval workflow before every graph write
- global cross-meeting graph
- nested entity folder taxonomy
- complex slash-command grammar
- database-backed state unless local files become clearly insufficient

## Caveats

Realtime transcription is the right live shape, but it does not give strong speaker truth from a single physical room microphone.

Speaker labels in MVP are best-effort and should be corrected through natural-language user input.

Saved raw audio exists for robustness and future recovery, not as a duplicate live transcription path.

The graph may be slightly delayed because it should generally react to completed transcript turns rather than partial transcript deltas.

Opening Obsidian is convenience only. The CLI must continue even if Obsidian is not installed or fails to open.
