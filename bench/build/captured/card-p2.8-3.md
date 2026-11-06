**P2.8-3 — Router API keys, two scopes; the UI behind a proxy** (decided
2026-10-18; it goes in before autonomous non-Anthropic agents use the router
much). Named keys, several, so one client can be revoked without rotating the
others:

- **The keys file.** `[router] api_keys_file` in `router.toml` names it
  (relative to `router.toml`). Each entry is a name, a scope and the key's
  **SHA-256**, never the key. An agent running as the same user can read any
  file that user can, so a 0600 mode alone protects nothing from it. With
  hashes only, reading the file yields nothing usable. A file readable by group
  or other is still refused at load. A script prints a new key once and
  appends its hash. The file is re-read on `POST /router/reload` / SIGHUP; it
  is not restart-only. No `api_keys_file` means auth is off, which is today's
  behavior, so the deploy changes nothing until a file is configured.
- **Presented as** `Authorization: Bearer <key>` or `X-Api-Key: <key>`. A
  missing or unknown key gets a 401 in OpenAI's error shape. A `client` key on
  an admin route gets a 403. A pure-ASGI middleware does the check (like
  `LeaseHeaderRenewal`), so streaming and the disconnect watcher are untouched.
  The client's key is already never forwarded to a replica.
- **Two scopes.** `client`: inference (the route table), the model discovery
  routes (`/v1/models`, `/props`, `/api/*`), every read (`/status`, `/metrics`,
  `/router`, `/router/models`, `/router/gpu`, `/router/history`,
  `/router/loads`, ...), translate, and the lease API (which has no `force`).
  `admin`: `/router/reload`, `/router/start|stop|restart`,
  `/router/reset_history`, `/models/load` and `/models/unload` (force or not:
  a client that wants a model takes a lease with `load`). **Open:** `/health`,
  and the UI's static pages and assets (`/`, `/dash`, `/chat`, `/translate`,
  `/webui`, `/dash/assets`, `/chat/assets`), which carry no data. A test fails
  on any registered route missing from the classification, so a new route
  cannot ship open by accident.
- **The web UIs authenticate at a reverse proxy.** The router stays bound to
  localhost, and the proxy gives the LAN an HTTPS endpoint (TCP 443 on the same
  machine, given the bind capability). The UIs are API
  clients themselves: `/dash` polls `/status` and has the load/unload,
  start/stop and reset buttons, and `/chat` streams `/v1/chat/completions`.
  Proxied traffic and a local agent's both arrive from 127.0.0.1, so leaving
  the API open to the UI would leave it open to every agent too. Instead, the
  proxy authenticates the person and adds `Authorization: Bearer <ui key>` to
  everything it forwards. The UI key is `admin`, so the dashboard's buttons
  work over the LAN. The proxy's config therefore holds an admin key in
  plaintext and must be unreadable by the user the agents run as (for example
  root:caddy 0640). The proxy must not buffer SSE (Caddy `flush_interval -1`,
  nginx `proxy_buffering off`), and its read timeout must outlast a lease
  long-poll. The README gets a worked Caddy example. There is no login page and
  no session cookie in the router.
- **Identity.** The key's name is recorded with each history row (a migrated
  column, like `cache_n`), and with each load row an explicit load or a lease
  triggered. It is kept on each lease as `key`, beside the client's `holder`.
  The holder stays the client's string, which external-subagents' contract
  defines (`esa:<job>@<session>`); the lease id is still the bearer secret
  for renew and release.
- **Clients to move** (out of this repo, listed so the deploy can switch auth on):
  - external-subagents: its path-limited proxy (`src/proxy.ts`) is what the pi
    agents talk to, so it should hold a `client` key and inject it, keeping the
    key out of the agents' reach;
  - pi's `local-models.json` (`apiKey: "local"` today);
  - fleetd;
  - Prometheus, if it scrapes `/metrics`;
  - `soak-exercise.py`, the GPU harness and the benchmark scripts (in this
    repo: `ROUTER_API_KEY`).

Exit: with a keys file, every non-exempt route answers 401 without a key and
403 for a client key on an admin route; a reload adds and revokes a key
without a restart; history rows, load rows and leases carry the key name;
without a keys file, every existing test passes unchanged. On the box: the
proxy over HTTPS serves `/dash` and `/chat` with their buttons and a stream
working; soak passes with a key.
