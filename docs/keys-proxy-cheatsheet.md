# Cheatsheet: API keys, the reverse proxy, the router's own user (P2.8-3)

What changed with P2.8-3, how to set it up on this box, and the commands for
everyday use. The reasons are in the README ("API keys") and `phased-plan.md`
(P2.8-3). This file was written 2026-10-18, before the first deploy, so the
setup below has **not been run yet**. Correct it as you go.

The box: my-host, `192.0.2.10` on `eth0`; the router on `127.0.0.1:11434`.
The commands assume a router user named `llama-router` and a LAN name
`router.lan`; substitute your own.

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
| The router ran as the operator's user | It runs as its own user, so agents running as the operator's user can't rewrite its keys or config, signal it, or read its replicas' environment (which holds the replica key) |
| Scripts sent no key | `soak-exercise.py` takes `--api-key`, and it, the GPU harness and the benchmarks read `ROUTER_API_KEY` |

**With no keys file, nothing changes except** the cross-site refusal and the
four POSTs. Deploying the code is therefore safe before any of the setup
below.

## Order of setup

Auth goes on last. Every client must hold its key before the router starts
asking for one.

1. Merge and deploy the code as usual. Auth stays off.
2. Create the router's user and hand it the files.
3. Create the keys. The file isn't referenced yet, so auth is still off.
4. Give each client its key: external-subagents, pi, fleetd, Prometheus,
   your shell.
5. Set up the proxy.
6. Set `api_keys_file` and reload.
7. Soak, with an admin key, as the router's user.

## 1–2. The router's own user

```bash
sudo useradd --system --home-dir /opt/llama-server-router --shell /usr/sbin/nologin \
     --groups render,video llama-router
sudo chown -R llama-router:llama-router /opt/llama-server-router
# What the router executes or reads as config must not be writable by the operator (the agents).
# The llama.cpp builds only need reading; Strata may write beside its JSON (its log, caches), so it gets the user.
sudo chown -R root:root /opt/llama
sudo chown -R llama-router:llama-router /opt/strata
```

Check before the first start:

```bash
sudo -u llama-router env | grep ROCR_VISIBLE_DEVICES
sudo -u llama-router test -r /srv/ai/models && echo weights readable
sudo -u llama-router test -w /opt/strata/strata-swift-iq3_s.log && echo strata log writable
```

`run.sh` refuses to start without `ROCR_VISIBLE_DEVICES`. sudo reads
`/etc/environment` through PAM on Ubuntu, so it should be set; if it isn't,
use `sudo -u llama-router --preserve-env=ROCR_VISIBLE_DEVICES ...`.

**Still writable by the operator, on purpose:**
- `/srv/ai/models` and `/srv/ai/strata-data` stay yours, readable by the
  router (decided 2026-10-18). An agent *could* swap a weights file or a
  Strata pack (its `chat_template.jinja` included; the router renders
  templates in jinja2's sandbox, so it changes what a model says, not what
  the router runs). The decision rests on agents not going there, and on
  model work happening only in dedicated sessions while the router is
  stopped. It does not rest on the paths being secret, because they aren't:
  - `/srv/ai` is world-listable;
  - `/proc/<pid>/cmdline` shows the Strata engine's pack and GGUF paths to
    everyone;
  - a failed load's 502 carries the worker's own error line, which may name
    a path.

  (`GET /props?model=X` returned the full weights path; it now returns only
  the file name.)

  If that changes, `sudo chown -R root:root /srv/ai` closes it (downloads
  then need sudo).
- The dev checkout `~/src/vendor/llama-server-router`, which deploys pull
  from. Review what you deploy (below).

The configs still go unreadable to the operator. They name every path and the
engine binaries:

```bash
sudo chmod -R go-rwx /opt/llama-server-router/configs
sudo chmod 600 /opt/strata/strata-swift-iq3_s.json
```

Groups to know about: the operator's user is in `lxd`. LXD isn't installed, but if it
ever is, that membership is root-equivalent and undoes all of this. `sudo`
asks for a password (checked 2026-10-18), so agents can't use it.

## 3. Keys

Run the script as the router's user, from the `/opt` checkout, so the file is
created there with the right owner and mode 0600:

```bash
cd /opt/llama-server-router
sudo -u llama-router .venv/bin/python scripts/router-key.py add proxy-ui --scope admin --file configs/api-keys.toml
sudo -u llama-router .venv/bin/python scripts/router-key.py add andrew --scope admin --file configs/api-keys.toml
sudo -u llama-router .venv/bin/python scripts/router-key.py add external-subagents --scope client --file configs/api-keys.toml
sudo -u llama-router .venv/bin/python scripts/router-key.py add fleetd --scope client --file configs/api-keys.toml
sudo -u llama-router .venv/bin/python scripts/router-key.py list --file configs/api-keys.toml
```

- Each `add` prints the key **once**, on stdout. Store it where its client
  reads it; the router keeps only the hash.
- Rotate a key with `remove` then `add`, then reload.
- `remove` rewrites the file and drops its comments; `add` appends.
- Keep admin keys (`andrew`, `proxy-ui`) out of anything the operator-readable.
  Agents can read whatever the operator can read. A client key in an
  the operator-readable config is acceptable: that's what the scope is for.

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
cd /opt/llama-server-router && sudo -u llama-router sh -c './run.sh 2>&1 | tee -i -a router.log'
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
  systemd it reloads. As the operator you can't signal the router any more; use
  `sudo -u llama-router kill -HUP <pid>`, or the reload route.
- **Soak** (it kills replica leaders and reads their `/proc`, so it runs as
  the router's user):

  ```bash
  cd /opt/llama-server-router
  sudo -u llama-router env ROUTER_API_KEY="$ROUTER_API_KEY" .venv/bin/python scripts/soak-exercise.py \
       --card card0 --llama Qwen3.8-27B --strata Qwen3.8-Flash-Next --log router.log --stop
  ```

  Its `key` step now also checks that the router refuses a keyless request.
- **Benchmarks:** `ROUTER_API_KEY=<key> scripts/benchmark-*.py ...`.
  `benchmark-prompt-cache.py` loads and unloads, so it needs an admin key and
  no lease on the model.
- **`scripts/fdinfo-probe.py <router pid>`** reads another user's `/proc` now:
  run it with `sudo -u llama-router`.
- **The dashboard and chat:** `https://router.lan/dash`, `https://router.lan/chat`.

## Deploying, from now on

`/opt` belongs to `llama-router`, which can't read `~the operator`
(`~` is mode 0750). Hand it the branch as a bundle:

```bash
git -C ~/src/vendor/llama-server-router bundle create /tmp/router.bundle amd-monitoring-param-tags
git -C ~/src/vendor/llama-server-router log --oneline "$(sudo -u llama-router git -C /opt/llama-server-router rev-parse HEAD)"..amd-monitoring-param-tags
# read what is about to run as the router (the dev checkout is the operator-writable, so agents can commit to it)
sudo tar -C /opt -czf ~/backups/llama-server-router-opt-$(date +%F).tar.gz --exclude=.venv llama-server-router
sudo -u llama-router git -C /opt/llama-server-router pull --ff-only /tmp/router.bundle amd-monitoring-param-tags
sudo -u llama-router /opt/llama-server-router/.venv/bin/pip install -r /opt/llama-server-router/requirements.txt   # if it changed
rm /tmp/router.bundle
```

Then restart and soak as above. Edits to `/opt/.../configs/` need
`sudo -u llama-router` too (`sudoedit` works), and so do rebuilds of
`/opt/llama` (root) and Strata updates in `/opt/strata`.

Not yet checked: closing the terminal tab should still shut the router down
cleanly (sudo relays the hangup; the router sees a terminal on stdin). Watch
the first time, and confirm no `llama-server` is left and the R9700 is back to
~57 MiB.

**What this costs:** a Claude session can no longer deploy to `/opt`, edit its
configs, or start or stop the router without your sudo password. The
unattended deploy authority of 2026-10-10 ends with this deploy.

## Still open (decide when you get there)

- external-subagents and fleetd need their key support written first.

Decided 2026-10-18: the proxy-injected key stays (no cookie login), and
`/srv/ai` stays yours (above).
