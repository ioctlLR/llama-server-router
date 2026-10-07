# Ollama API compatibility

Status: phase 1 implemented (`src/ollama_compat.py`); phase 2 planned.

## Why

Several coding agents (Cline's Ollama provider, Continue, Zed, opencode,
Claude Code's Ollama mode) detect a local model server by probing Ollama's
HTTP API rather than `/v1/models`. Today those probes fall into the
catch-all proxy in `src/api.py`: a `GET /api/tags` has no body, so the
envelope carries no model, the scheduler forwards it to whatever replica is
resident (loading one if nothing is), and llama-server answers 404. The agent
concludes there is no server.

Two phases. Phase 1 is cheap and makes the router *discoverable*. Phase 2 is
only needed if the agent that wins also *chats* through Ollama's native
endpoints instead of `/v1/chat/completions`.

## Phase 1: informational endpoints

All three are explicit FastAPI routes in `src/api.py`, registered before the
catch-all `/{full_path}` so they are served locally and never enter
`router.add_request`. They are synthesized from router state, so they work
with zero replicas loaded and never touch a GPU lock. This mirrors how
`/v1/models` and `/router/models` already behave.

### `GET /api/version`

Many clients hit this first as the liveness check.

```json
{"version": "0.1.0"}
```

Any semver string. Some clients compare against a minimum, so keep it
plausibly modern rather than `0.0.0`.

### `GET /api/tags`

Ollama's "list local models". One entry per id in `config.json`'s `LLM`
section (the same set `/router/models` iterates), never the upstream
llama-server listing, so nothing leaks that the router cannot route.

```json
{
  "models": [
    {
      "name": "Qwen3-Coder-Next",
      "model": "Qwen3-Coder-Next",
      "modified_at": "2026-10-07T00:00:00Z",
      "size": 0,
      "digest": "",
      "details": {
        "parent_model": "",
        "format": "gguf",
        "family": "",
        "families": [],
        "parameter_size": "80B",
        "quantization_level": ""
      }
    }
  ]
}
```

Field sources:

| Field | Source |
|---|---|
| `name`, `model` | model id |
| `modified_at` | router start time, RFC 3339 |
| `size`, `digest` | `0` / `""` (clients only display them) |
| `details.parameter_size` | first entry of `models.json` `param_tags`, else parsed from the id (`27B`), else `""` |
| everything else in `details` | constants above |

Only `name`/`model` affect behavior in the clients surveyed. The rest is
cosmetic but must be present with the right types, since some clients parse
strictly.

### `POST /api/show`

Body `{"model": "<id>"}` (older clients send `"name"`; accept both). Clients
call it per model for context length and capabilities. 404 for an id not in
`LLM`, with the same error body as the catch-all's `model_not_found`.

```json
{
  "modelfile": "",
  "parameters": "",
  "template": "",
  "details": { "...same object as the /api/tags entry..." },
  "model_info": {
    "general.architecture": "llama",
    "llama.context_length": 262144
  },
  "capabilities": ["completion", "tools"]
}
```

Field sources:

| Field | Source |
|---|---|
| `model_info["<arch>.context_length"]` | the same resolution `/v1/models` uses: `models.json` `context_length`, else `model_context_windows()` (preset `c / np`) |
| `general.architecture` | `"llama"` unless a live replica's `/v1/models` row exposes `meta` with a real arch; clients look up `context_length` under `<general.architecture>.context_length`, so the two keys must agree |
| `capabilities` | always `["completion", "tools"]`; add `"vision"` when a live `meta` reports image input, `"thinking"` when `models.json` has `reasoning_effort` |

`capabilities` matters: Cline and Continue disable tool calling when `tools`
is absent, which breaks agent mode silently.

### Implementation notes

- Add a small `src/ollama_compat.py` holding the three response builders
  (pure functions over `router_config`, `models_config`, context windows and
  an optional live `/v1/models` row), and keep the routes in `api.py` thin,
  matching the `api_addon.py` / `build_report` split.
- Reuse `models_report()` for the per-model row rather than re-proxying
  llama-server, so `/api/show` and `/v1/models` cannot disagree on
  `context_length`.
- `modified_at` and `created` should come from one router start timestamp.
- Add the three routes to the README endpoint table.
- Manual check: with nothing loaded, `curl /api/tags` must not spawn a
  replica (watch for `[LOAD` lines in the log).

## Phase 2: native chat translation (only if needed)

Needed only for clients that chat via `POST /api/chat` or `/api/generate`.
Of the agents above, Cline's Ollama provider does; Cline's LM Studio and
OpenAI-compatible providers, and most others, use `/v1/chat/completions`
and need nothing here. Decide after the agent choice settles.

### Scope

- `POST /api/chat` → `/v1/chat/completions`
- `POST /api/generate` → `/v1/completions` (lower priority; agents rarely use it)
- `POST /api/embed` and `/api/embeddings` → `/v1/embeddings` (only if an
  embedding model is ever configured)

### Request mapping (`/api/chat`)

| Ollama | OpenAI |
|---|---|
| `model` | `model` |
| `messages[].role/content` | same |
| `messages[].images` (base64 list) | `content` parts with `image_url` data URIs |
| `messages[].tool_calls` | same shape minus `id`; synthesize ids |
| `tools` | `tools` (same JSON schema shape) |
| `format: "json"` / schema object | `response_format` `json_object` / `json_schema` |
| `options.temperature/top_p/top_k/seed/num_predict/stop/repeat_penalty/min_p` | top-level sampling params (llama.cpp accepts `top_k`, `min_p`, `repeat_penalty` natively) |
| `options.num_ctx` | ignored; context is fixed per replica by the preset |
| `stream` (default **true** in Ollama) | `stream`; note the inverted default |
| `keep_alive` | ignored; residency is the scheduler's call |
| `think` | `reasoning_effort` or `chat_template_kwargs.enable_thinking` per `models.json` |

### Response mapping

Non-streaming:

```json
{
  "model": "<id>",
  "created_at": "<rfc3339>",
  "message": {"role": "assistant", "content": "...", "tool_calls": [...]},
  "done": true,
  "done_reason": "stop" | "length",
  "total_duration": <ns>, "load_duration": 0,
  "prompt_eval_count": <prompt_n + cache_n>, "prompt_eval_duration": <ns>,
  "eval_count": <predicted_n>, "eval_duration": <ns>
}
```

Durations come from llama.cpp `timings` (ms → ns), counts from the same
`_token_counts()` the history DB uses.

Streaming is the hard part. Ollama streams **newline-delimited JSON**, not
SSE: one `{"message": {"role": "assistant", "content": "<delta>"}, "done": false}`
object per line, then a final `done: true` object carrying the stats. Tool
calls arrive in one chunk with the complete arguments object, not
incrementally, so OpenAI tool-call deltas must be buffered until the
`finish_reason` chunk and emitted once.

### Where it hooks in

The translation must stay *inside* the normal request path so scheduling,
per-GPU reader locks, cancellation on disconnect, and history recording all
apply unchanged:

1. Route handler in `api.py` parses the Ollama body, builds the OpenAI body,
   and constructs the usual envelope with `path=/v1/chat/completions`,
   `model`, `is_streaming`.
2. `router.add_request(envelope)` as today.
3. Non-streaming: translate the `httpx.Response` JSON before returning.
   Streaming: wrap the `asyncio.Queue` consumer; parse each SSE `data:` line,
   re-emit as an NDJSON line with `media_type=application/x-ndjson`, and keep
   the existing `finally: router.cancel_request(future)` so a dropped client
   still frees the llama.cpp slot.
4. `ClientGone` → 499 and upstream errors → 502 exactly as the proxy does,
   but with Ollama's `{"error": "<message>"}` body.

Put the pure request/response/chunk translators in `src/ollama_compat.py`
next to the phase 1 builders so they can be unit-tested without a GPU
(fixture SSE transcripts → expected NDJSON lines).

### Known gaps to accept

- `num_ctx` and `keep_alive` are silently ignored; document that.
- Ollama's `prompt_eval_count` includes cached tokens; emit `prompt_n +
  cache_n` to match.
- `/api/pull`, `/api/push`, `/api/create`, `/api/delete`, `/api/copy`,
  `/api/ps` are out of scope. `/api/ps` is tempting (it maps onto
  `_loaded_models()`), add only if a client is seen calling it.
