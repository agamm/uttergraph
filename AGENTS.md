# Uttergraph Development Instructions

These notes are the standing development rules for this repository. Keep them current when product decisions change so future work does not repeat old debates.

## Product Contract

Uttergraph is a local CLI meeting tool. The first product surface is:

```sh
uttergraph start
```

The tool records a live physical meeting, uploads rolling local audio chunks for diarized dictation, and writes an Obsidian-compatible knowledge graph inside a new directory for that meeting.

Each meeting is its own Obsidian vault/directory. Do not build global cross-meeting graph behavior for MVP.

## MVP Decisions

- Use OpenAI Speech to text diarized transcription as the live transcription path.
- Save raw audio separately from the transcript.
- Do not run a second live transcription path in MVP.
- Do not build a post-meeting proposed-fixes/todo workflow in MVP.
- Auto-write graph files. Do not require user approval before every entity/relationship write.
- Keep entity files flat under `entities/`.
- Keep CLI input natural language. Do not require slash commands.
- Treat every user-typed CLI input as a manual intervention and write it to `notes.md`.
- The agent may decide to do web research, but web facts must be marked as external.
- Try to open the meeting directory in Obsidian on macOS, but never make recording depend on Obsidian.

## Simplicity Bias

Prefer the simplest durable design that can survive a real meeting:

- local files over a database
- append-only event logs over complex mutable state
- flat entity files over nested taxonomies
- one live dictation path over redundant live pipelines
- natural-language CLI input over command grammar

Avoid adding abstractions until a repeated implementation pain is visible.

## Audio Reliability Rules

Recording is the source of truth. Network/API work is a consumer of local capture.

Implementation rules:

- Start local audio recording before connecting model services.
- Capture local audio continuously to lossless WAV/PCM unless there is a strong reason to change.
- Maintain a durable audio queue in `.uttergraph/audio-queue.jsonl`.
- If network/API fails, keep recording and mark chunks pending.
- Show a clear status such as `offline, recording... transcription behind`.
- Resume from pending queued chunks when possible.
- Do not stop meeting capture because transcription or agent processing is unavailable.
- Treat meeting data as private by default. Do not add code paths that opt API data into provider training or sharing.

Current docs-sensitive choices:

- For diarized transcription, use `gpt-4o-transcribe-diarize` through `/v1/audio/transcriptions`.
- Request `response_format="diarized_json"`, `stream=true`, and `chunking_strategy="auto"`.
- Upload rolling local WAV chunks from the durable audio queue; keep chunks short enough for latency and well below file limits.
- Speaker-aware streaming emits completed `transcript.text.segment` events; partial deltas do not have final speaker labels.
- `gpt-4o-transcribe-diarize` is only available through the Transcriptions API.

## Speaker Handling

Speaker identity is conservative in MVP.

- Initial labels may be `Unknown speaker`, `Speaker A`, `Speaker B`, or similar model labels.
- The agent can update names from natural-language user input such as `other speaker is Sarah`.
- Do not imply strong speaker truth from a single physical-room microphone.
- Do not add a second live diarization path in MVP.

## Agent Rules

Keep the agent tool surface small. Prefer a few broad tools with clear side effects over many narrow tools. Add a new tool only when the current tools make the implementation awkward or unsafe.

MVP tool set:

- `write_transcript_turn`: append one completed transcript turn to `transcript.md` and event logs.
- `write_manual_note`: append one user-typed note/correction to `notes.md` and event logs.
- `upsert_entity_markdown`: create or edit one flat markdown entity file, including relationships, evidence, aliases, and action references when relevant.
- `web_research`: gather background context and write marked external research under `research/`.

Do not create separate MVP tools for relationships, action items, speaker updates, or entity merges unless needed. Represent those changes through `upsert_entity_markdown` and `write_manual_note` first.

Every graph claim needs source evidence:

- `meeting`: transcript audio evidence
- `manual`: user-typed CLI note/correction
- `web`: researched external source

Web-derived facts must never be silently merged with meeting-derived facts.

Web research may be implemented as a helper/subagent later, but keep the external interface as one `web_research` tool. The calling agent should not need to know whether research is done inline or delegated.

Prefer OpenAI Responses/Agents patterns for the graph agent because the application owns orchestration, tools, state, and side effects.

## Obsidian Markdown Rules

Obsidian compatibility is a product requirement.

Use wikilinks by default:

```md
[[HubSpot]]
```

Use block IDs for evidence:

```md
**Unknown speaker** 10:14:22
We use HubSpot for intake but approvals happen in Slack. ^seg-00042
```

Link graph claims back to evidence:

```md
- Uses [[HubSpot]] for intake. Evidence: [[transcript#^seg-00042]]
- Sarah owns approvals. Evidence: [[notes#^note-0007]]
```

Use task lists for action items:

```md
- [ ] Follow up with Sarah about Slack approvals. Evidence: [[transcript#^seg-00051]]
```

Avoid fragile note names and link targets containing characters Obsidian warns may not work well in links:

```text
# | ^ : %% [[ ]]
```

Mermaid diagrams are optional for `graph.md`, but do not rely on Mermaid for Obsidian Graph View. Real graph connectivity must come from `[[wikilinks]]` in markdown files.

## Obsidian Launch

On macOS, make the meeting directory a vault by creating `.obsidian/`, register it in Obsidian's local vault list when possible, then try:

```sh
open -a Obsidian /path/to/meeting-dir
```

If launch fails, print the meeting directory path and continue. Obsidian is convenience only.

## Docs To Recheck

Recheck current docs when implementing API-sensitive behavior:

- OpenAI Speech to text: https://developers.openai.com/api/docs/guides/speech-to-text
- OpenAI gpt-4o-transcribe-diarize model: https://developers.openai.com/api/docs/models/gpt-4o-transcribe-diarize
- OpenAI Agents SDK: https://developers.openai.com/api/docs/guides/agents
- OpenAI Web search tool: https://developers.openai.com/api/docs/guides/tools-web-search
- Obsidian basic syntax: https://obsidian.md/help/syntax
- Obsidian internal links: https://obsidian.md/help/Linking%20notes%20and%20files/Internal%20links
- Obsidian advanced syntax: https://obsidian.md/help/advanced-syntax
