# Cheatsheet: API keys and the reverse proxy (P2.8-3)

What changed with P2.8-3, how to set it up on this box, and the commands for
everyday use. The reasons are in the README ("API keys") and `phased-plan.md`
(P2.8-3). Written 2026-10-18 and deployed the same day. The router ran as
its own user (`llama-router`) for a few hours and went back to the operator's user the
same night: see "Who the router runs as".

The box: my-host, `192.0.2.10` on `eth0`; the router on `127.0.0.1:11434`.
The commands assume a LAN name `router.lan`; substitute your own.

## What is different

| Before | Now |
|---|---|
| Every route open to anything that reaches the port | With `[router] api_keys_file` set, every route except `/health`, `/v1/health` and the UI's static pages wants a key: `Authorization: Bearer <key>` or `X-Api-Key: <key>` |
| — | Two scopes. `client`: inference, model discovery, every read, the lease API. `admin`: also `/router/reload`, `/router/start\|stop\|restart`, `/router/reset_history`, `/models/load`, `/models/unload` |
| — | A keyless or unknown key gets 401 `invalid_api_key`; a client key on an admin route gets 403 `insufficient_scope` |
| A browser page elsewhere could drive the router | A browser's cross-site request to any non-open route gets 403 `cross_site_request`, **with or without keys** |
| `GET /router/start`, `/stop`, `/restart`, `/reset_history` | **POST** only. A GET is the catch-all's 404 |
| The UI reached the router directly | Over the LAN, the UI goes through a reverse proxy (HTTPS on 443) that logs you in and adds an admin key |
| History rows and leases did not say who sent them | `key_name` on history rows and on load rows (explicit and lease-triggered loads); `key` on leases, beside the client's `holder` |
| Agents could read and edit the router's files | The router still runs as the operator's user; the agents are kept away from it instead: ESA's sandbox children see none of `/opt`, `/srv` and the other sensitive paths, and fleetd will get its own account |
| Scripts sent no key | `soak-exercise.py` takes `--api-key`, and it, the GPU harness and the benchmarks read `ROUTER_API_KEY` |

**With no keys file, nothing changes except** the cross-site refusal and the
four POSTs. Deploying the code is therefore safe before any of the setup
below.

## Order of setup

Auth goes on last. Every client must hold its key before the router starts
asking for one.

1. Merge and deploy the code as usual. Auth stays off.
2. Create the keys. The file isn't referenced yet, so auth is still off.
3. Give each client its key: external-subagents, pi, fleetd, Prometheus,
   your shell.
4. Set up the proxy.
5. Set `api_keys_file` and reload.
6. Soak, with an admin key.

## Who the router runs as

The router, its checkout, `/opt/llama`, `/opt/strata` and `/srv/ai` all
belong to the operator's user. A dedicated `llama-router` user was tried on 2026-10-18
and reverted the same night:
- every deploy, config edit, start, soak and llama.cpp rebuild needed `sudo`,
  and upstream llama.cpp moves fast;
- the kernel hides page-cache residency (`mincore`, `cachestat`) from a
  process that can't write the file, so a router that doesn't own the weights
  records every load as 100% cached (P3.5's residency column).

The boundary sits around the agents instead:
- ESA hides `/opt/*`, `/srv/*`, its own config and other sensitive paths from
  its sandbox children, so a local-model agent can't read or edit the
  router's config, keys file or weights, or learn which files it loads;
- fleetd will run in its own account, with a `client` key;
- until then, anything that runs unsandboxed as the operator's user is trusted with the
  router. Same-uid processes can read the router's environment and its
  replicas' (`/proc/<pid>/environ` holds the replica key), signal them, and
  edit `configs/`. That covers your shell and Claude Code sessions, never a
  bare pi.

Keep `configs/` and the Strata JSON private anyway (they name every path and
the engine binaries), and the keys file must be mode 0600 or the router
refuses it:

```bash
chmod -R go-rwx /opt/llama-server-router/configs
chmod 600 /opt/strata/strata-swift-iq3_s.json
```

the operator's user is in the `lxd` group. LXD isn't installed, but if it ever is, that
membership is root-equivalent.

### Reverting the router's own user (2026-10-18)

```bash
# 1. stop the router: Ctrl-C in its terminal tab
# 2. hand everything back
sudo chown -R the operator:the operator /opt/llama-server-router /opt/llama /opt/strata
sudo chgrp the operator /srv/ai
# 3. anything else the router's user made or was given (HF cache dirs, group grants)
sudo find / /srv/ai -xdev \( -user llama-router -o -group llama-router \) -print 2>/dev/null
# 4. drop the temporary benchmark key
cd /opt/llama-server-router && .venv/bin/python scripts/router-key.py remove bench --file configs/api-keys.toml && rm -f configs/bench.key
# 5. the account itself, once step 3 lists nothing you still need
sudo userdel llama-router; sudo groupdel llama-router 2>/dev/null
```

Then undo the `HF_HOME`/`LLAMA_CACHE` workaround in `configs/router.toml`'s
engine `env` if it points at directories made for `llama-router` (or leave
it, if those directories now belong to you), and start the router as
yourself (below).

## 3. Keys

Run the script from the `/opt` checkout, so the file is created there with
mode 0600:

```bash
cd /opt/llama-server-router
.venv/bin/python scripts/router-key.py add proxy-ui --scope admin --file configs/api-keys.toml
.venv/bin/python scripts/router-key.py add andrew --scope admin --file configs/api-keys.toml
.venv/bin/python scripts/router-key.py add external-subagents --scope client --file configs/api-keys.toml
.venv/bin/python scripts/router-key.py add fleetd --scope client --file configs/api-keys.toml
.venv/bin/python scripts/router-key.py list --file configs/api-keys.toml
```

- Each `add` prints the key **once**, on stdout. Store it where its client
  reads it; the router keeps only the hash.
- Rotate a key with `remove` then `add`, then reload.
- `remove` rewrites the file and drops its comments; `add` appends.
- Keep admin keys (`andrew`, `proxy-ui`) out of anything an agent can read:
  out of the paths ESA's sandbox children see, and out of fleetd's account.
  A client key in an agent's config is acceptable: that's what the scope is
  for.

## 4. Clients (outside this repo)

| Client | What it needs | State |
|---|---|---|
| external-subagents | send `Authorization: Bearer <key>` on its own router calls (`src/router.ts`: `/router`, `/v1/models`, leases), and have its path-limited proxy (`src/proxy.ts`) inject the key into the pi agents' requests, so the agents never see it | **code change needed**; until then, turning auth on breaks it |
| pi (`~/.pi/agent/local-models.json`, `apiKey: "local"`) | goes through external-subagents' proxy; for direct use, a client key in `apiKey` | after the above |
| fleetd (`~/src/cc-orchestrator-mod`) | a client key on its `/status` and `/router` reads | **to check** |
| Prometheus | `authorization: {credentials: <key>}` in the scrape job, if one exists | only if used |
| Ollama-style apps | the key in their API-key field. One that can't send a key can't use the router once auth is on | check `router.log` for 401s |
| your shell | `export ROUTER_API_KEY=<andrew key>` in a file only you read | — |

Browser-based clients (extensions, Electron renderers) that call the router
directly may now be refused as cross-site (403 `cross_site_request`). After
the deploy, uvicorn's access log in `router.log` shows every refusal:

```bash
grep -E 'HTTP/1.1" (401|403)' /opt/llama-server-router/router.log | tail
```

## 5. The reverse proxy (Caddy, HTTPS on 443)

Neither Caddy nor nginx is installed yet.

```bash
sudo apt install caddy                     # Ubuntu's, or Caddy's own apt repo for a current version
caddy hash-password                        # prompts for your UI password; prints a bcrypt hash
```

`/etc/caddy/Caddyfile`:

```caddy
router.lan {
	bind 192.0.2.10
	tls internal
	basic_auth {
		andrew <the hash from caddy hash-password>
	}
	reverse_proxy 127.0.0.1:11434 {
		header_up Authorization "Bearer {env.ROUTER_UI_KEY}"
		flush_interval -1
		transport http {
			read_timeout 10m
		}
	}
}
```

- `header_up Authorization` replaces whatever the browser sent, so a LAN user
  can't present another key through the proxy. `{env.…}` is read at run time,
  so the key isn't written into Caddy's autosaved config.
- `flush_interval -1` passes SSE through unbuffered (the chat stream).
  `read_timeout 10m` outlasts a lease long-poll and a long generation.
- `bind` keeps 443 on the LAN address only.
- Use `basic_auth` on Caddy 2.8 and later; older versions spell it `basicauth`.

The key, readable by Caddy and root only:

```bash
printf 'ROUTER_UI_KEY=%s\n' '<proxy-ui key>' | sudo tee /etc/caddy/router.env >/dev/null
sudo chown root:caddy /etc/caddy/router.env && sudo chmod 640 /etc/caddy/router.env
sudo chmod 640 /etc/caddy/Caddyfile && sudo chown root:caddy /etc/caddy/Caddyfile
sudo systemctl edit caddy        # add:  [Service]  EnvironmentFile=/etc/caddy/router.env
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl restart caddy
```

Binding 443 needs `CAP_NET_BIND_SERVICE`. The packaged `caddy.service` has it;
a hand-run binary needs `sudo setcap cap_net_bind_service=+ep "$(which caddy)"`.

The name and the certificate:
- **Resolve `router.lan`**: a DNS entry on the LAN's router, or
  `192.0.2.10 router.lan` in `/etc/hosts` on each client.
- **Trust Caddy's local CA once per device.** The packaged service keeps its
  root at `/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt`.
  Import it into each browser or OS. On this box, `sudo caddy trust` installs
  it locally. Alternatively, a real domain with a DNS-challenge certificate
  needs no trust step.
- **Firewall:** open 443/tcp on the LAN only. The router itself stays on
  `127.0.0.1` (`run.sh`'s default).

Anyone past the proxy's password is admin: the dashboard's buttons work. The
cross-site check stops other pages from riding on that login.

## 6. Turning auth on

Add to `configs/router.toml` under `[router]`:

```toml
api_keys_file = "api-keys.toml"
```

Then reload (`POST /router/reload` with no keys file is still open), or start
the router:

```bash
curl -fsS -X POST http://127.0.0.1:11434/router/reload
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:11434/status        # 401 now
```

**Rollback:** remove the line, then reload with an admin key, or restart.

## Everyday commands

Start, in a terminal tab you can watch. Ctrl-C stops it, and so does closing
the tab:

```bash
cd /opt/llama-server-router && ./run.sh # also appends to router.log
```

With `ROUTER_API_KEY` set to an admin key:

```bash
H="Authorization: Bearer $ROUTER_API_KEY"
curl -s -H "$H" http://127.0.0.1:11434/status?stats=0 | jq .
curl -s -X POST -H "$H" http://127.0.0.1:11434/router/reload | jq .
curl -s -X POST -H "$H" -H 'Content-Type: application/json' -d '{"model":"Qwen3.8-27B"}' http://127.0.0.1:11434/models/load
curl -s -X POST -H "$H" http://127.0.0.1:11434/router/stop
curl -s -H "$H" 'http://127.0.0.1:11434/router/history?limit=5' | jq '.[] | {model, key_name}'
```

- **Add or revoke a key:** `router-key.py add|remove` as above, then the reload.
  A keys file that fails to load answers 400 and keeps the keys in force.
- **SIGHUP:** from a terminal start, SIGHUP shuts the router down; under
  systemd it reloads (`systemctl --user reload llama-server-router`). Use the
  reload route from a terminal start.
- **Soak** (it kills replica leaders and reads their `/proc`, so it runs as
  the router's user, you):

  ```bash
  cd /opt/llama-server-router
  .venv/bin/python scripts/soak-exercise.py \
       --card card0 --llama Qwen3.8-27B --strata Qwen3.8-Flash-Next --log router.log --stop
  ```

  Its `key` step now also checks that the router refuses a keyless request.
- **Benchmarks:** `scripts/benchmark-*.py ...` with `ROUTER_API_KEY` set.
  `benchmark-prompt-cache.py` and `benchmark-load-cost.py` load and unload,
  so they need an admin key and no lease in the way.
- **The dashboard and chat:** `https://router.lan/dash`, `https://router.lan/chat`.

## Deploying

```bash
git -C ~/src/vendor/llama-server-router log --oneline "$(git -C /opt/llama-server-router rev-parse HEAD)"..amd-monitoring-param-tags
git -C /opt/llama-server-router pull --ff-only ~/src/vendor/llama-server-router amd-monitoring-param-tags
/opt/llama-server-router/.venv/bin/pip install -r /opt/llama-server-router/requirements.txt   # if it changed
```

Then restart (a reload re-reads the config, not the code) and soak as above.

## Still open (decide when you get there)

- external-subagents and fleetd need their key support written first.

Decided 2026-10-18: the proxy-injected key stays (no cookie login), `/srv/ai`
stays yours, and so does the router (above).
