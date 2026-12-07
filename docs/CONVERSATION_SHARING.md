# Conversation sharing between the browser console and Strata

Status: implemented in 1.5.3. The console and CUDA engine share the release version; `GET /health` reports the bridge version and `inkling2-engine.exe --version` reports the engine version. Scope: one Windows PC, loopback bridge only.

## Research findings (checked 2026-11-30)

Primary sources consulted:

- OpenAI Chat Completions API reference: <https://platform.openai.com/docs/api-reference/chat/create>
- OpenAI Responses API reference: <https://platform.openai.com/docs/api-reference/responses/create>
- zapabob/Strata README and install guide: <https://github.com/zapabob/Strata> and
  <https://github.com/zapabob/Strata/blob/main/docs/HAKUA_INSTALL.md>
- Hakua local memory contract: <https://github.com/zapabob/Strata/blob/main/terminal/serve/MEMORY_HARNESS.md>
- Open WebUI backend-controlled API flow: <https://docs.openwebui.com/reference/api-flow/>

What those sources establish:

1. Chat Completions carries the whole history in `messages` and has no conversation
   identifier. Its optional `store` field is for distillation and evals, not for
   reading a thread back. The newer Responses API adds an explicit `conversation`
   object, which confirms that a durable thread needs state outside the completion
   request.
2. Strata connects to this bridge as a custom OpenAI Chat Completions provider at
   `http://127.0.0.1:18083/v1`. Chats and memory live in separate app data
   locations. Strata's Hakua memory uses a separate profile key and per-message
   read/save consent; it does not share a thread with an arbitrary second client.
3. Open WebUI demonstrates the server-owned pattern: chats have IDs and REST
   endpoints (`POST /api/v1/chats/new`, `GET /api/v1/chats/<chatId>`). Inference and
   history are separate concerns.

Conclusion: the bridge is the right owner of the shared history. Requiring a
Strata source change would make the feature depend on a separate release, so the
bridge recognises Strata's existing full-history requests instead.

## How sharing works

The bridge keeps an ordered plain-text history in the bridge state directory at
`conversations.json`. The file is written atomically and loaded at startup.

- Each chat completion records the incoming `messages` array and, after a
  successful generation, the assistant reply.
- The thread key is the optional body field `conversation_id` (1-64 ASCII letters,
  digits, `_` or `-`). When the client does not send one, the bridge derives a
  stable `conv-<hash>` from the model ID and the first user message. Both Strata
  and the browser send the whole history each turn, so both map to the same key
  without any client-side setting.
- A replayed shorter history never truncates a longer stored thread. A longer
  history whose stored messages form a prefix replaces the stored copy.
- Non-text message parts and tool messages are not copied into the shared file.
  At most 128 threads and 512 plain messages per thread are kept.

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/v1/conversations` | List threads with model, count and update time. |
| GET | `/v1/conversations/{id}` | Read the full message array. |
| POST | `/v1/conversations` | Create or reconcile from `{model, messages, conversation_id?}`. |
| DELETE | `/v1/conversations/{id}` | Remove one thread. |

The console keeps the same auth rule as other console endpoints. A client using
the inference bearer token may use these four routes as well, so Strata can read
or delete a thread through a token if it has a way to issue arbitrary requests.

Non-streaming chat responses add a `conversation_id` field. Streaming responses
do not, because the SSE body is produced from a fixed event template.

### Browser console

The chat composer has a thread picker, an editable ID field, Open and Delete
buttons, and a `Memory45 に保存` checkbox. The checkbox sets `remember: true` on
the request. Only a successful reply causes the latest user text to be inserted
into Memory45; this preserves the existing explicit-consent rule documented in
`docs/SECURITY.md`. Memory45's existing `/v1/memory/add`, `/v1/memory/recall`
and `/v1/memory/stats` endpoints remain available to both clients.

### Using a thread from Strata

No Strata configuration is needed for recording: a normal chat through the
Inkling2 CUDA Engine (local) provider writes to the bridge store. To resume that
thread in the browser, open the console, choose the thread in the picker, or
paste the `conv-...` ID into the ID field and select Open. If a future Strata
build can send extra request fields, supplying `conversation_id` in the body
gives an explicit, user-chosen key.

## Security and residual risks

- The store is plain local text. It contains whatever the operator typed into
  either client. Protect the bridge state directory with the OS account controls,
  and do not point tokens or tunnels at an untrusted network.
- A first-user-message fingerprint is not an access boundary. Two threads that
  start with the same text and model merge; treat the ID field as a label, not
  authentication.
- Concurrent clients can still overwrite each other's view when the same thread
  is edited from two places at once. Reconciliation is prefix-based, not a
  three-way merge.
- The live HTTP round trip and a real Strata session were not exercised in this
  change because no model/engine was loaded during verification. Store-level
  unit tests cover reconciliation, validation and persistence.
