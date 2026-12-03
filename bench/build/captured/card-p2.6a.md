## P2.6a — The default reasoning effort is applied, not only advertised (decided 2026-10-16)

`[openai].reasoning_effort.default` was only reported in `/v1/models`. A request
that names no effort got the chat template's default, whatever the row said.
Now the router fills it in before forwarding. One mechanism serves both engines
and reads the config per request, so an `[openai]` edit applies on reload with
no unload.

- **Where:** the catch-all in `api.py`, before `add_request`, through
  `request_defaults.fill_reasoning_effort`. A rewritten body drops the client's
  `Content-Length` header, so httpx sizes the new one.
- **Chat Completions** (`/v1/chat/completions`, `/chat/completions`): the
  router sets `reasoning_effort` unless the request names any effort or thinking
  switch of its own: `reasoning_effort`, `reasoning`, or
  `chat_template_kwargs.enable_thinking` / `.reasoning_effort`. That is
  Strata's rule for its own shared default (`serve/server.py`), so the
  translate route's `enable_thinking: false` is left alone.
- **Responses** (`/v1/responses`, `/responses`): sets `reasoning.effort` unless
  the request's `reasoning` already has an `effort`. llama.cpp maps it to
  `reasoning_effort` (`server-chat.cpp`).
- **Not covered:** Anthropic `/v1/messages` (its `thinking` is a budget, not an
  effort level) and any body that isn't a JSON object. Those reach the engine
  untouched.
- **Rejected alternative:** llama-server's `--reasoning-effort` in the generated
  preset is engine-native and covers every endpoint, but Strata has no preset,
  and an `[openai]` edit would then change the spawn and unload the model on
  reload.
- **Not planned:** a session-level default (e.g. carried by a P2.7 lease). The
  OpenAI shape is per request; a client that wants an effort sends it.

