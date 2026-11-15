# LLaMa router

A router that sits in front of your `llama.cpp`'s server that handles seamless model switching of many small GPUs for homelabs of a few users. It spawns and supervises `llama-server` processes on demand, routes an OpenAI-compaible traffic to the right one, and hot swaps model per GPU with VRAM constraint. Pure python, no build or compilation: it runs from a git checkout with `run.sh`.

## What it does

- **It schedules your requests so nothing starves:** Overload it and requests queue and drain, **never a 429 error**. The scheduler batches queued requests by resident model to swap as little as possible, spreads a hot model across its `instances` replicas by least-busy routing, and force-loads any request that has waited too long so nothing gets starved out.
- **It rarely, if ever, crashes silently:** Dead replicas are reaped and reload on their next request, and a load that runs out of VRAM fails fast with a reason instead of wedging the GPU in a half-dead state.
- **Explicit, declarative GPU placement:** give each model a list of GPU ids, then the router manages eviction and device masking. No `CUDA_VISIBLE_DEVICES` needed to be set by hand. Models on disjoint GPUs stay resident and serve at the same time.
- **Ships a beautiful dashboard:** `/dash` (per-GPU util/VRAM timeline, each model's live state and rolling tok/s with its replicas' panels a click away, request history), `/chat` (the router's own chat: any configured model, through the queue, with reasoning, tok/s and cached prompt tokens per reply), `/translate`; plus `GET /status` and Prometheus `GET /metrics` for scripts and scrapers.

## What it does better than LLaMa swap

[llama-swap](https://github.com/mostlygeek/llama-swap) is another tool is aimed at a similar space of locally hosted LLMs on consumer hardware with VRAM constraint. It's gained more traction, but here's a quick comparison between the both of them:

|                         | llama-swap                       | llama-router                                   |
| ----------------------- | -------------------------------- | ---------------------------------------------- |
| Overload behavior       | reject (429)                     | queue and drain, no drops                      |
| Multi-model concurrency | manual `groups` matrix           | automatic, per-GPU residency                   |
| GPU placement           | manual `CUDA_VISIBLE_DEVICES`    | automatic masking from `gpus`                  |
| VRAM / GPU accounting   | none (you avoid oversubscribing) | tracked per GPU, targeted eviction             |
| Scheduling granularity  | whole-server                     | per GPU (a swap on GPU 0 does not block GPU 1) |
| Replicas per model      | 1                                | `instances`, least-busy routing                |

`llama-router` only speaks `llama.cpp`, which is intentional. `vLLM` does not play well with hot-swapping on odd numbers of gpu deployments and uses a messier environment, and we've decided against using it in a few-user homelab situation. If you want vLLM, whisper, and a single Go binary, use `llama-swap`. If you own a pile of small GPUs and want one endpoint that figure out where requests go without needing to manually manage VRAM states and never drops a request, use `llama-server`. Proven by months of stable use as "just an OpenAI compatible provider" you don't need to worry again. Perfectly compatible with LiteLLM, Librechat, OpenCode, or any local LLM tool.

## Benchmarks

`scripts/` holds standalone benchmarks (stdlib only, no venv needed) that write to `outputs/benchmark-<task>.json`:

- **`benchmark-concurrency.py`** hammers a router with N short requests through a bounded worker pool and reports the success rate and latency distribution. It only needs the host and N (`--host localhost:11434 -n 100`). On a 3-GPU box serving three swapping models (gemma-4-26b on `[0,2]`, gemma-4-12b on `[1]`, a qwen-27b on `[0,1,2]`), N=100 concurrent requests completed at a **100% success rate**: the router queued and drained every request across the swaps without dropping one.
- **`benchmark-throughput.py`** measures prompt-processing and token-generation tok/s per model at concurrency 1 and each model's parallel-slot count.
- **`benchmark-prompt-cache.py`** measures how much of a prompt llama.cpp reuses instead of reprocessing (`--instance-url` + `--model`): a reuse pass covering repeat, next turn, eviction and `cache_prompt=false`, then a capacity pass that holds N long conversations and revisits each one.
- **`benchmark-load-cost.py`** is P3.5's reload-cost run: per model a prime load, then `--cycles` rounds of a warm unload/load and, for an mmap'd llama.cpp model, a cold one (its files dropped from the page cache in between, `POSIX_FADV_DONTNEED`). It signals no process, reads back the router's own `/router/loads` and `/router/unloads` rows, and prints a per-engine cost table (cost = `total_s - wait_s`, classed warm / cold / partial by the files' residency at the decision, or `any` for Strata and `lm = none`, where residency is no signal), written with the raw rows to `outputs/`. `--report-only` builds the table from the rows the router already has and loads nothing. It needs an admin key (`ROUTER_API_KEY`) and takes the GPU for the duration.
- **`thrash-test.py`** is P2.9's thrash test: per arm (`off`, or `g<grace>c<cooldown>`) it sets `EVICTION_GRACE`/`EVICTION_COOLDOWN` in the deployment's `router.toml`, reloads, and runs two agentic users (a growing tool-loop conversation each, gaps drawn from the router's history) on two models for `--duration`; `--mode control` has user B stop after a few turns, to price held idle. It reports the waste W by term (load, kill, lost prompt cache, held idle), mean latency per user, model-weighted throughput and the longest request, restores `router.toml` when done, and needs an admin key and the GPU.

Three more scripts are not benchmarks and need `httpx` (the router's own venv has it):

- **`soak-exercise.py`** is the post-deploy check of the scheduler paths on real weights: swaps through every model, a client dropped mid-stream (GPU and llama.cpp slot freed), an unload while `GET /status` polls, `kill -9` of a llama.cpp and a Strata leader (whole tree gone, next request reloads), and with `--stop` a SIGTERM that leaves no engine process and the card at baseline. It takes the GPU for the duration.
- **`p3-session.py`** starts one phase of one P3/P3.5 card as a Hermes session on the local models (see `docs/p3-local-build.md`).
- **`fit-diff.py`** runs `llama-fit-params` for the given models (all of them by default) and prints, per model, the oracle's per-term MiB against the router's own footprint estimate (rows, tier totals, and the estimate-only terms the oracle has no row for). `--save-dir DIR` also writes each raw fit as a fixture (`<model>.fit.txt`, headed by its argv and env). Stop the router first (it warns when the card is not empty). It takes the GPU for the duration, so it is a hardware step, not part of a build.

## Tests

`tests/` runs the scheduler against real weights, since ordering and concurrency do not survive a mock. Each case spawns `src/main.py` on its own port, drives it over HTTP, and reads concurrency off the arrival time of every streamed token.

- **`test_request_order.py`** sends a long request to model 0, a request to model 1 a tenth of a second later, then another to model 0, and requires the replies in that same order. A later request for the resident model may not overtake the queued one that needs a swap. The test config sets `QUEUE_HEAD_GRACE` to 0 and parks `QUEUE_FORCE_LOAD_TIMEOUT` out of reach, so a pass can only come from the ordering and never from a timer firing.
- **`test_canceled_order.py`** fills both slots with long requests, drops one client mid-stream, then sends two trivial requests behind it and requires them to finish before the survivor. A disconnect ends the request, so the slot has to come back immediately rather than when the abandoned generation would have ended.
- **`test_concurrent_request.py`** fires N users at one model with `parallel = P` slots and requires `min(N, P)` of them to generate at the same instant, at a combined token rate well above a single stream. It reads the replica's own `/slots` alongside, which tells a stalled router apart from a replica that only came up with one slot. The combined-rate (speedup) check is model dependent: how much batching gains is the engine's, the model's and the card's, so treat its failure lightly until the previous branch passes with the same model and parameters; the overlap and slot checks are what pin the router.

Every request sends the same ~14k token essay from `tests/prompt.txt` and asks for a 2000 word continuation, differing only in its closing line, so the shared prefix and the long generation both behave the way a fleet of agents does. Ports, the llama-server binary, both model directories and the size of every case live in `tests/configs.toml`. Run them with `./run_tests.sh`, which uses the repo `.venv`. They are marked `gpu`, so a bare `pytest` collects them and filters them out.

### Contract and unit tests (no GPU)

The rest of `tests/` pins wire shapes with no GPU, no weights and no llama.cpp build, by booting the real router against a **fake `llama-server`** (`tests/fake/llama_server.py` — a small FastAPI stub that answers `/health`, `/v1/models`, `/props`, `/models`, llama.cpp's `/metrics` and `/slots`, and loads models instantly; in-process it can answer as a Strata server too). `tests/pytest.ini` defaults to `-m "not gpu"`, so a bare `pytest tests` runs exactly this tier; `pytest tests -m gpu` runs only the GPU cases. Test-only deps are in `tests/requirements.txt` (`.venv/bin/pip install -r requirements.txt -r tests/requirements.txt`).

- **`tests/unit/test_openai_spec.py`** checks the Pydantic mirrors in `src/openai_spec.py` against the vendored OpenAI spec (`specs/openai-models.yaml`) — required fields, types, nullability, route response models — so the mirrors cannot drift from the spec.
- **`tests/unit/test_pricing_report.py`** pins the pricing strings on the wire.
- **`tests/unit/test_engine_stats.py`** pins the per-engine stats adapters (`src/engine_stats.py`) against llama.cpp's `/metrics` and `/slots` and Strata's JSON and Prometheus `/metrics` and `/slots`, written from each engine's serializer (`tests/fixtures/engine_stats/`, see its README), plus the Prometheus parse/relabel/merge and the reader's one-read-per-second cache. **`test_web_ui.py`** checks `/chat` and `/dash` name no `/instance` URL, that every URL they fetch is a route the router serves, and that the files borrowed from Strata keep its MIT notice.
- **`tests/unit/test_config.py`** checks the typed loader: `examples/` loads, an unknown key in `router.toml` or a model file is an error naming the key and file, bad values fail (including preset values llama.cpp's INI cannot carry), `[args]` merge over the engine defaults with unknown keys passed through, a Strata model's JSON must serve its id, a mask key in an engine's `env` is refused, and a reload's diff names exactly the models whose spawn changed (own file outside `[openai]`, the engine's entry, a Strata JSON's bytes) and refuses a restart-only key. **`test_convert_config.py`** runs `scripts/convert-config.py --check` on the pre-P2.5 examples (`tests/fixtures/old-config`). **`test_model_meta.py`** pins the `/v1/models` fields read from GGUF headers.
- **`tests/unit/test_rwlock.py`, `test_procs.py`, `test_replicas.py`** cover the scheduler's parts: lease tokens (release once, a writer waits for every reader, a cancelled multi-GPU acquire leaks nothing), `ProcessGroup` (a session-group child goes down with the engine it spawned, SIGKILL after the grace, the worker's error line off its stderr), placement and the one state value.
- **`tests/contract/`** boots the router over the fake binary: `test_models_report_paths.py` (the one `/v1/models` path: rich `meta` and modalities from tiny GGUFs with nothing loaded, the same listing loaded or not, `[openai]` pricing landing while its context loses to the preset's with a warning, every row complete with OpenAI's four required fields), `test_openai_models_api.py` (`GET /v1/models/{model}`, its OpenAI-shaped 404, `STRICT_OPENAI_MODELS` projection, internal consumers intact), `test_gpu_env_mask.py` (nothing is spawned until a model is asked for; replicas get `CUDA`/`HIP_VISIBLE_DEVICES` = the pinned list and `GGML_VK_VISIBLE_DEVICES` translated through the engine's `vulkan_devices`, or inherited without it; a map missing a pinned GPU fails startup), `test_router_contracts.py` (a chat completion loads its model on demand, streams through intact, and a repeat skips the swap), `test_config_startup.py` (a misspelled `[router]` key or model-file key stops the router with the key and file in its log), `test_load_failure_reason.py` (a worker that dies loading fails the load with its own stderr line in the 502, and the GPU is idle afterwards), `test_shutdown.py` (SIGTERM or SIGINT with a replica loaded exits 0 after exactly one stop, with no traceback and no child left; mid-generation, the models stop at the signal instead of after the stream drains), `test_gpu_release.py` (`POST /router/release` unloads everything and refuses requests, loads and leases with a 503 `gpu_released`, across a restart, until `POST /router/reclaim`), `test_engine_env.py` (an engine `env` key reaches the replica, the router's mask wins over its own environment, a mask key or an engine key in `env` stops startup naming it), `test_replica_key.py` (a replica refuses a request without the router's key while `/health` stays open, a client's `Authorization` and `id_slot` are not forwarded, `/instance/{port}/...` is the route table's 404), `test_config_reload.py` (`POST /router/reload` and SIGHUP: an `[openai]` edit applies with no load, an `[args]` edit reloads that model with trigger `reload`, a bad file is a 400 and a restart-only key a 409, a model failing on its new config rolls back with a 422 carrying the worker's line, a refused SIGHUP is logged and the router keeps running; with a terminal as stdin, SIGHUP shuts down with exit 0 and no child left although its output pipe is dead), `test_status_metrics.py` (P2.8-1: `GET /status` and `GET /metrics` with nothing loaded, which spawn nothing, and with a replica up: its live stats, its own `llamacpp:` metrics labelled with the model and port, the router's load, request and token counters, a stream in flight reading busy), `test_protections.py` (P2.9: `/status`' `protected` and the waiting model's `waiting_for`, the protected model's own request served first, an explicit unload and a forced load overriding, a queued lease naming the protection, `/metrics`' gauge), `test_leases.py` (P2.7: the 200 / 202 / 409 grant shapes, a lease with `load` recorded with trigger `lease`, the long-poll returning on a state change and after its wait, `wanted_by` on renew, an `X-Router-Lease` header keeping a short lease alive, a non-holder's chat request answering 409 with `conflicts` while the leased model serves everyone, `force` on `/models/load` and `/models/unload` revoking, ids redacted in the listing, `/router`'s `models` and `lease_queue`).
- **`tests/stateful/`** runs the real `LLMRouter` in one process with its children and their HTTP faked (`tests/core/inproc.py`) and lets Hypothesis order requests, cancels, loads, unloads, crashes, held loads and generations and failed loads, checking after every step that a GPU reads `swapping` exactly while a load or unload holds its lock, that no reader lease exists without a request in flight, that a replica with ports but no model only exists under a load's lock, that no child is orphaned and each llama.cpp child was handed a preset naming only its model, that nothing runs while nothing is loaded, and that a drain and a stop leave nothing behind. Config reloads are rules too (an edit to a model's `[openai]`, `[args]`, `gpus` or `instances`, the engine `env`, a Strata JSON, a removed or restored model file, refused ones, and one whose new config fails a resident model's load, which must roll back), with the invariant that every live replica's command, preset and environment are what the current config would spawn it with; explicit cases pin an `[openai]`-only reload loading nothing, an `[args]` edit reloading that model only, a reload waiting out an in-flight request before it swaps, a removed model's queued request failing as unknown, and the rollback (previous config back and reloaded, kept when it fails too, a model only the new config had stopped). Model leases are rules too (acquire, renew, release, queue, forced loads and unloads, and the clock moved by hand through `FakeClock` to expire them), checking that no leased model is evicted, no two granted leases conflict, an expired lease is not honored and a queued lease is granted once nothing conflicts with it; explicit cases pin a non-holder's 409 not holding the queue, the force-load timeout leaving a lease alone, the FIFO lease queue, expiry, and revocation by force, reload and stop. `test_scheduler_ops.py` pins the error line, the cancel-while-waiting-for-the-lock case, a stop during a load, and the planner taking the leased models as a pinned set. `test_replica_stats.py` pins the stats on both engines (a Strata replica's request table and its own Prometheus families relabelled), that a stats read takes no GPU reader, and that a replica still loading is never read.
- **`tests/fake/test_fake_llama_server.py`** pins the fake's own behavior, so the stub can't silently drift from llama.cpp's API.

Boot helpers for this tier live in `tests/core/fake_boot.py` — deliberately not a conftest: the GPU tier and the fake tier would collide on `sys.modules` names when collected in one run. Run the whole no-GPU set with `python -m pytest tests -m "not gpu"` (about 30 s).

## Prompt caching

Caching belongs to llama.cpp, not the router: request bodies are forwarded verbatim, so a prompt whose prefix a replica already processed is reused whether or not the client sets `cache_prompt`. It is on by default. Two things end a cached conversation: the host cache filling up, and the router evicting the model, which kills the process and everything it held.

Measured on one RTX 3090 with `ctk`/`ctv = q4_0` and `parallel = 1`, at 16k tokens and again at each model's full context window:

| model | prompt | cold | cached | host memory per conversation |
| --- | --- | --- | --- | --- |
| Gemma-4-26B-A4B (mxfp4, MTP draft) | 16k | 5.0 s | 0.38 s | 268 MiB |
| Gemma-4-26B-A4B | 131k, the full window | 65.0 s | 0.16 s | 909 MiB |
| Wordslop-Qwen3.6-27B (iq2_m) | 16k | 17.4 s | 0.42 s | 1250 MiB |
| Wordslop-Qwen3.6-27B | 262k, the full window | 574 s | 1.67 s | 8500 MiB |

A cached turn costs about the same whatever the prompt length, so the saving grows with the window: 13x at 16k on Gemma, 344x at 262k on the Qwen hybrid.

Do not size `cram` by extrapolating a bytes-per-token figure from a short prompt. Each held conversation costs a fixed part plus a part that grows with the prompt, and at 16k the fixed part dominates. Across the two lengths above:

| model | growing | fixed per conversation |
| --- | --- | --- |
| Gemma-4-26B-A4B | 5.7 KiB/token | 176 MiB |
| Wordslop-Qwen3.6-27B | 30.2 KiB/token | 766 MiB |

The spread comes from attention geometry, which is readable from the GGUF header. Gemma sets `sliding_window = 1024` and marks 25 of its 30 layers sliding in `sliding_window_pattern`, so only 5 full-attention layers hold a cache that grows with the prompt, and 5.7 KiB/token is what those 5 layers cost at q4_0. The Qwen hybrid sets `full_attention_interval = 4` alongside its SSM parameters, so a quarter of its 65 layers grow and the rest hold a fixed-size recurrent state.

Sizing follows from the table: `cram` (MiB) is the cap on conversations that are not in a slot right now, per llama-server process, so it holds roughly `cram / (cost of one conversation at the length you actually run)`. It is a cap and not an allocation. Past it llama.cpp drops the least recently used conversation, and a round robin over more conversations than fit degrades to no reuse at all rather than to partial reuse. At 16 GiB that is 18 Gemma conversations at 131k, but only 1 Qwen conversation at 262k.

One global `cram` therefore either starves the heavy model or overprovisions the light one. Set the common cap in the engine's `defaults` and give the heavy model its own `cram` in its `[args]`, which wins. Because the cap is per llama-server process, a large value there costs nothing while another model is loaded: with `MAX_MODELS_PER_GPU = 1` only one cap is ever live.

There is no time-based expiry anywhere in llama.cpp: size and LRU are the only controls. If you want conversations to stop occupying memory after some idle period, the lever is unloading the model, not the cache.

`cache-reuse` (salvaging a prompt whose middle changed, by KV shifting) is unavailable on sliding-window and hybrid contexts, which is most recent models. They log `cache_reuse is not supported by this context` at load and reprocess from the first changed token, so a client that trims old turns off the front of a conversation pays full price every turn.

Per request, the reuse is visible as `timings.cache_n` in the reply; per process, as `llamacpp:prompt_tokens_cached_total{model=...}` on the router's `GET /metrics` (and `stats.totals.cached_tokens` per replica in `GET /status`); per model over time, as the Cached column and the cached share of the Prompt tokens tile in `/dash`.

## Scheduling model

**One llama-server process per loaded model replica.** Loading a model spawns its `instances` llama-server processes, each pinned to its GPUs and handed a generated preset that names that model and no other (the engine's `defaults` as `[*]`, the model's `[args]` as its section); evicting kills them, which frees VRAM unconditionally. With nothing loaded, nothing runs. The router owns all placement decisions — llama-server's own `models-max` is irrelevant in this design and can be omitted.

Each model is pinned to a set of GPU ids. The router keeps at most `MAX_MODELS_PER_GPU` models resident **per GPU** (not globally): models pinned to disjoint GPUs stay in memory together, and loading a model only evicts residents on the GPUs it actually needs.

Example with `MAX_MODELS_PER_GPU = 1`: models A and B pinned to GPUs `[0, 1]`, C and D pinned to `[2]`. A and C can be resident simultaneously (two llama-server processes). Requesting B kills only A's process (GPUs 0/1); C's process is untouched. Requesting D evicts only C.

- **No `gpus` field** → the model counts against GPU 0 only. On a single-GPU host this reproduces plain global behavior exactly.
- **`gpus = "all"` or `-1`** → the model counts against every GPU (it will evict on all of them as needed).
- **Eviction policy**: `lru` (default, evicts the model whose last request is oldest) or `fifo` (evicts the earliest-loaded model). Either way, residents with requests still waiting in the queue are only evicted when there is no other candidate on that GPU.
- **Anti-starvation**: a head-of-queue request whose model isn't loaded holds the queue once it has waited `QUEUE_HEAD_GRACE` (default 0 s), so later requests for the resident model stop being served ahead of it and the swap happens as soon as the in-flight work drains. At 0 arrival order is absolute and two models in alternation pay a swap each time; raising it buys cache hits back at the cost of that ordering. `QUEUE_FORCE_LOAD_TIMEOUT` (default 300 s) stays as the last resort behind it.
- **Protections against thrash** (P2.9, on by default: `EVICTION_GRACE` 5 s, `EVICTION_COOLDOWN` 120 s; `EVICTION_COOLDOWN = 0` turns it off): a swap may not evict a protected model. Every resident is protected while it has requests queued or in flight and for `EVICTION_GRACE` seconds after, so an agent between tool calls keeps its model and its prompt cache; a model swapped out and loaded again within `EVICTION_COOLDOWN` seconds is protected the same way, its deadline counted from when it is ready. While one lasts, the protected model's requests are served ahead of the waiting load (it wins over arrival order) and the load waits; a load that fits beside it goes ahead. No load waits on one protection longer than `EVICTION_COOLDOWN` (then the protected model's in-flight work drains and the swap happens), and the last lease on a model ending, with no request outside that lease within the grace, ends the grace at once. An explicit `/models/unload`, `force` on `/models/load`, a config reload and `QUEUE_FORCE_LOAD_TIMEOUT` override it. A lease with `load` whose load a protection holds back queues instead of being refused. `/status` shows `protected` (`reason` `grace` or `cooldown`, `until` the deadline, `idle_until` when the grace lapses) and, on the waiting model, `waiting_for`; the log has a line per protection that held a load back, when it ended and why, and how long the GPU sat idle meanwhile.
- **Crash recovery**: dead replicas are reaped automatically; the model simply reloads on its next request. A llama.cpp worker that dies behind its live supervisor (router mode keeps the supervisor up) is found by the request it fails: that request gets the worker's own error line (a 502, or a final SSE `error` event on a stream instead of a silent close), and the model reloads on the next one.
- **Model leases** (see [Model leases](#model-leases)): a live lease on a model takes it out of eviction. A request, `/models/load` or the force-load timeout that would have to evict a leased model gets a 409 instead of waiting, so with one model per GPU a lease on any model there makes every other model there a 409 for every client until it is released or expires.
- **`instances > 1`** spawns that many replica processes of the model (requests balance across them by in-flight count). Each replica is a full copy of the weights — VRAM scales linearly.
- GPU count is autodetected via NVML; override with `NUM_GPUS` in `[router]` (falls back to highest pinned id + 1 when NVML is unavailable).
- Small overhead note: co-resident models are separate processes, so each pays its own CUDA context (~a few hundred MB per process per GPU it touches).

## GPU pinning

The `gpus` field in the model's file (`models/<id>.toml`) is the **single source of truth** for both halves of pinning:

1. **Scheduler accounting** — residency/eviction are tracked per GPU in `gpus`.
2. **Physical placement** — the router spawns each llama-server with `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` set to that model's `gpus`, so the process only ever touches those devices.

You do **not** set a `device` key in `[args]`. Masking with `CUDA_VISIBLE_DEVICES` (rather than llama.cpp's `--device`) is deliberate: ggml initializes a CUDA context and reserves buffers on _every visible_ device, so a model pinned via `--device` alone still holds hundreds of MB / a couple GB on the GPUs it isn't computing on — enough to OOM a co-resident model on a tight box. Masking keeps that overhead off other models' GPUs. Because the visible devices are renumbered from 0 inside each process, an absolute `device = CUDA2` would not even resolve; omit it. Unpinned models default to GPU 0 (masked to GPU 0), so on multi-GPU hosts they no longer silently shard across all GPUs.

**Vulkan builds.** A Vulkan `llama-server` ignores `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES` and selects devices by `GGML_VK_VISIBLE_DEVICES` instead — with its own numbering, which counts an iGPU (on a Ryzen box, `Vulkan0` is the iGPU and the discrete card is `Vulkan1`). So the router sets `GGML_VK_VISIBLE_DEVICES` only through an explicit map on the engine, `vulkan_devices`: entry *i* is the Vulkan index of router GPU *i* (`[1]` for "GPU 0 is Vulkan1"). The map belongs to the build: a ROCm engine on the same box has none, and its models inherit the variable. Without the map llama.cpp picks its own device (it skips an iGPU when a discrete GPU exists). A map with no entry for a GPU one of the engine's models is pinned to is a startup error. When a map is set, the router logs that engine's `llama-server --list-devices` and where each GPU lands at startup, so a wrong index is visible.

## Configuration

Everything about a model lives in one file. `router.toml` holds the router's settings and its engines; each model is `models/<id>.toml` beside it (the id is the file stem). `examples/` has a full set.

```toml
# router.toml
[router]
api_port = 11434
llm_base_port = 30000      # replicas take ports from here up
MAX_MODELS_PER_GPU = 1     # the scheduler tunables, see below
NUM_GPUS = 2

[engines.vulkan]           # a llama-server build
type = "llama.cpp"
binary = "/opt/llama/vulkan/bin/llama-server"
vulkan_devices = [1]       # router GPU 0 is Vulkan1 (see GPU pinning)

[engines.vulkan.defaults]  # preset keys every model on this engine gets (what presets.ini's [*] was)
jinja = true

[engines.vulkan.env]       # set on every process spawned for this engine, over the router's environment
# GGML_VK_DISABLE_INTEGER_DOT_PRODUCT = "1"   # (example) a setting with no command-line flag

[engines.strata]           # a Strata install: serve/server.py under the venv's python
type = "strata"
venv = "/opt/strata/.venv"
# server = "/opt/strata/serve/server.py"   # the default
```

```toml
# models/Qwen3.8-27B.toml
engine = "vulkan"
gpus = [0]                 # omit = GPU 0; "all" or -1 = every GPU
instances = 1

[args]                     # llama.cpp preset keys, handed to llama-server as written
model = "/srv/models/Qwen3.8-27B-Q5_K_M.gguf"
mmproj = "/srv/models/mmproj-Qwen3.8-27B-F16.gguf"
c = 100000
np = 2
fa = "on"
# tuning notes stay beside the values they explain

[openai]                   # the /v1/models overlay: what the engine and files cannot say
max_output_tokens = 65536
reasoning_effort = { options = ["low", "medium", "xhigh"], default = "xhigh", disable = "none" }
pricing = { input = 0.038, cached_input = 0.004, output = 0.68 }   # $/1M tokens
```

A Strata model names its engine's own JSON instead of carrying `[args]`: `engine = "strata"` and `config = "/opt/strata/strata-swift-iq3_s.json"`. The router passes the file as it is (its `--host`, `--port` and `--gpu` override the JSON's `port` and `gpu`), and since Strata has no flag for the model name, the JSON's `model_name` must equal the model id.

`[args]` is llama.cpp's passthrough: any key llama-server accepts in a preset, as a string, number or bool. The router reads only `model`, `c`/`ctx-size`, `np`/`parallel`, `cram`/`cache-ram`, `ctk`/`ctv`, `mmproj`, `kvu`/`kv-unified` (and `no-kvu`), `kv-unified-per-slot`, `n-predict`, `rope-scaling`, `jinja`/`no-jinja`, `chat-template` and `chat-template-file`, and for the footprint estimate (P3-4) `b`/`batch-size`, `ub`/`ubatch-size`, `n-cpu-moe`, `cpu-moe`, `ctkd`/`ctvd`, `spec-type`, `md`, `mmproj-offload`/`no-mmproj-offload`, `swa-full` and `lm`/`load-mode`, after the engine's `defaults` merge under the model's keys (each by every spelling llama.cpp accepts; the integer and bool ones are checked at load). A KV pool shared by several slots (`kv-unified` with `np` above 1, or `np` unset, where llama-server picks the slot count and unifies) needs `kv-unified-per-slot`, the per-request window; without it the model file is refused at load (set it, or `np = 1`, or `no-kv-unified = true`). Each replica gets a generated preset INI that names its model and no other: the engine's `defaults` as `[*]` and the model's `[args]` as its section, the shape the old shared `presets.ini` had, so llama.cpp merges them by option itself (a model's `n-gpu-layers` beats the defaults' `ngl`). It lives in a temp directory removed when the router stops.

**`/v1/models` derives what the engine and the files decide, and that wins over `[openai]`.** The context is the preset's per-request window (`kv-unified-per-slot`, else `c / np`; `c` unset is the training context) or a Strata JSON's `--max-context` (Strata's default 4096 without it), capped at the weights' `n_ctx_train` unless `rope-scaling = "yarn"`. The modalities come from the weights' and `mmproj` headers (or Strata's `vision` key), the tokenizer from `tokenizer.ggml.pre` as the header writes it (`qwen35`, `qwen2`, ...), `max_output_tokens` from `n-predict` when set, and `supported_parameters` from the engine and the chat template: the request keys the engine honours (llama.cpp: `max_tokens`, `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `frequency_penalty`, `presence_penalty`, `seed`, `logit_bias`, `logprobs`, `top_logprobs`, `response_format`, but not `repetition_penalty`, which it does not read; Strata: the same samplers with `repetition_penalty`, no `logit_bias` or logprobs), plus `tools`/`tool_choice` when the template renders tool definitions and calls, `reasoning` when it thinks and `reasoning_effort` when it reads the level or has an `enable_thinking` switch. The router renders the template the engine does (a `chat-template-file`, a Strata pack's `chat_template.jinja`, else the GGUF's `tokenizer.chat_template`) with probe messages, as llama.cpp does at load; with `jinja` off only the engine's keys are listed. `[openai]` carries what cannot be derived: pricing, reasoning effort, `param_tags`, a `max_output_tokens` without `n-predict`, and `parameters` for a template the router cannot render (a builtin `chat-template` name). Its `context_length`, `parameters`, `architecture.modality`, `input_modalities` and `output_modalities` (and a `max_output_tokens` beside `n-predict`) only fill in when nothing was derived (an unreadable weights file); the router logs each one it sets at startup and on every reload (`[ROUTER] <file>: [openai].<key> is ignored; remove it`). `architecture.tokenizer` and `instruct_type` stay overrides.

`[openai].reasoning_effort.default` is applied, not only advertised. A Chat Completions request (`/v1/chat/completions`) that names no effort gets `reasoning_effort` set to it before forwarding, and a Responses request (`/v1/responses`) gets `reasoning.effort`. A request that names its own is left alone: `reasoning_effort`, `reasoning`, or a `chat_template_kwargs` `enable_thinking` / `reasoning_effort` switch (so turning thinking off is never overridden). Other endpoints, Anthropic's `/v1/messages` included, go as sent. The default is read per request, so a reload that changes it applies with no unload.

`env` (`[engines.<name>.env]`, string values) is for settings with no command-line flag. It is set on every process spawned for the engine, a Strata engine's `serve/server.py` included (and through it the engine child; the Strata JSON's own `env` stays the engine's), over the router's own environment. The per-replica masks are applied after it and always win, so `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` (and `GGML_VK_VISIBLE_DEVICES` on an engine with `vulkan_devices`) in `env` are a config error naming the key rather than a silent override. So are `LLAMA_API_KEY` and `STRATA_API_KEY`: the router sets the engines' key itself (see Running). A variable such as `ROCR_VISIBLE_DEVICES` that a ROCm build needs can live in that engine's `env` instead of the system environment. The `--list-devices` startup log runs with the engine's `env`, so it shows what the replicas see.

**Config is validated at startup (breaking change).** An unknown or misspelled key anywhere but `[args]`, a value of the wrong type, an unknown `EVICTION_POLICY`, a model naming an engine that does not exist, a Strata JSON serving another `model_name`, or an `[args]` value llama.cpp's INI cannot carry (a `#`, `;` or newline) stops the router with a message naming the file and every bad key, and exit code 2.

### Reloading the config

`POST /router/reload`, or `SIGHUP` to a router running under a supervisor (a systemd unit's `ExecReload=/bin/kill -HUP $MAINPID`; `run.sh` `exec`s python, so the signal reaches it), re-reads `router.toml` and every model file and applies them without a restart. Everything is read and validated first: an invalid file answers 400 with the loader's message, and the running config stays. `api_port`, `llm_base_port` and `NUM_GPUS` apply only at a restart, so a reload that changes one answers 409, naming it; every other `[router]` key is live (a lowered `MAX_MODELS_PER_GPU` applies at the next load, it evicts nothing by itself). The GPU count stays the one detected at startup. From SIGHUP the outcome is logged, since there is no caller to answer.

What SIGHUP means is decided at startup and logged (`[main] SIGHUP ...`): if the router's stdin is a terminal, SIGHUP is the terminal closing (a tab running `./run.sh`, where the hangup also kills the replicas in the job's process group), and the router shuts down exactly as on SIGTERM. Under systemd (stdin is `/dev/null`) SIGHUP reloads. A router started from a terminal reloads through `POST /router/reload` only.

Only the models whose spawn changed are unloaded; the rest keep running. A model is affected when its own file changed outside `[openai]`, when its engine's entry changed (`binary`, `defaults`, `vulkan_devices`, `env`: one engine edit affects every model on it), or, for Strata, when the referenced JSON changed (it is hashed at load). An `[openai]`-only edit applies at once with no unload. The affected models are unloaded the normal way, under their GPUs' exclusive lock, which waits for their in-flight requests to finish (it does not kill them; a GPU busy with any model's requests delays the reload the same way it delays an unload). The config is swapped while that lock is held, so no replica ever runs from a config other than the current one, and the affected models that were loaded and are still configured are loaded again, recorded in `/router/loads` with trigger `reload` (if a request queued for one gets the GPUs first, its own load brings the model back, trigger `request`).

A reload applies fully or not at all. If one of those models fails to load on the new config, the config is the likeliest cause, and keeping it would fail every client of that model until the files are fixed, so the reload rolls back: the affected models (and any model only the new config has that a request loaded meanwhile) are stopped again the same way, the previous config is swapped back, and the models that were loaded are loaded from it (trigger `reload`). The answer is a 422 `reload_failed` naming each failing model with its worker's own error line, `rolled_back: true`, and `restored` / `rollback_failed` for how the previous config's loads went; if one of those fails too, the previous config stays regardless. Only the affected models that were loaded are tested this way: an affected model that was not loaded shows a bad config on its first request. A removed model stays unloaded and a request queued for it fails with OpenAI's 404 `model_not_found`; a new model loads on its first request or `/models/load`. A reload while the router stops is refused (503 `router_stopping`); any other unexpected error is a 500 `reload_error` with its message. One on a stopped router starts the scheduler, as `/models/load` does.

A reload revokes every lease on an affected model before it waits for the GPUs (a lease renews, so waiting it out could block the reload forever), and a reload that rolls back leaves them revoked. Until it ends, the lease queue does not grant a lease that would take the place of a model it is bringing back; a model a live lease still keeps from coming back is listed in `leased` and stays unloaded, with no rollback (that is not the config's fault).

The 200 reply names what happened: `affected`, `removed`, `added`, `openai_only`, `unloaded`, `reloaded` and `leased`; the 422 adds `failed`, `restored` and `rollback_failed`. A refused reload changes nothing: 400, 409, 422 and 503 all leave the running config as it was.

**Converting the old format.** `config.json` + `models.json` + `presets.ini` are no longer read. Convert once:

```bash
scripts/convert-config.py --config configs/config.json --presets configs/presets.ini --out configs-new --check
```

It writes `router.toml` and `models/*.toml` (one engine per llama-server binary, `[*]` copied into each one's `defaults`, `VULKAN_DEVICES` onto the engine whose path says Vulkan, Strata models by reference), carries the INI's comments across, and with `--check` reloads the result and diffs, per model, the engine's `defaults` against the old `[*]` and the model's `[args]` against its old section. A relative `strata-config` is written as an absolute path, resolved against `--old-cwd` (the directory the old router ran from; default: where you run the converter).

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
./run.sh
```

`run.sh` reads `configs/router.toml` and `configs/models/` from the checkout. It needs a `llama-server` build per engine (and Strata's venv for a Strata engine). Its output, the children's included, goes to the console and is appended to `router.log` in the checkout, so don't pipe it into `tee` as well. The log is never rotated. To run it as a systemd user service instead (journal for the log, `systemctl --user reload` for a SIGHUP reload), install `examples/llama-server-router.service`; its header says how. Configuration is passed via environment variables:

| Variable             | Default                              | Purpose                                          |
| -------------------- | ------------------------------------ | ------------------------------------------------ |
| `ROUTER_CONFIG_PATH` | `configs/router.toml` in the checkout | Router settings and engines                     |
| `MODELS_DIR`         | `models/` beside `router.toml`       | One `<id>.toml` per model                        |
| `ROUTER_HOST`        | `0.0.0.0` (`run.sh`: `127.0.0.1`)    | API bind address                                 |
| `HISTORY_DB_PATH`    | `/webui/monitor/history.db`          | SQLite request history                           |
| `ROUTER_LOG`         | `run.sh` only: `router.log` in the checkout | Log file; empty for none (under systemd, which has the journal) |

The router binds `0.0.0.0` unless told otherwise. Without a keys file (below) it has no auth of its own: put a reverse proxy in front of it or scope your firewall before exposing it. Its replicas are reachable only through it: each listens on `127.0.0.1` and wants a key the router draws at every start and keeps in memory (handed over as `LLAMA_API_KEY` / `STRATA_API_KEY` in the replica's environment, so it never shows in `ps`; llama-server's workers inherit it). The router sends it on its own calls (the stats behind `/status` and `/metrics` included); anything else on the host gets a 401 from a replica, except `/health`. `scripts/soak-exercise.py`'s `key` step checks this on the real binaries.

### API keys

`[router] api_keys_file` (relative to `router.toml`) turns on the router's own keys. Without it every route is open, as before. The file holds one table per client, by name, with a scope and the key's SHA-256, never the key itself, so an agent that can read the file (any process running as your user can) learns nothing it can present:

```toml
[keys."esa"]
scope = "client"
sha256 = "99ac02992dc339140df8981627701c6a6671469d9738d54f3013542935744ec8"
```

`scripts/router-key.py add <name> --scope client|admin` creates a key, prints it once and appends its hash; `remove <name>` and `list` do the rest. The file must be mode 0600 (the router refuses one readable by group or other). It is re-read on every reload (`POST /router/reload`, or SIGHUP without a terminal), so a key is added or revoked without a restart; a file that fails to load is a 400 and the keys in force stay.

A request presents its key as `Authorization: Bearer <key>` or `X-Api-Key: <key>`. A missing or unknown key is a 401 (`invalid_api_key`, OpenAI's error shape); a client key on an admin route is a 403 (`insufficient_scope`). The key's name is recorded in each history row (`key_name`), in each load row an explicit load or a lease triggered, and on each lease (`key`, beside the client's own `holder`).

| Scope | Routes |
| --- | --- |
| open (no key) | `/health`, `/v1/health`, the web UIs' static pages and assets (`/`, `/dash`, `/chat`, `/translate`, `/webui/*`, `/dash/assets/*`, `/chat/assets/*`) |
| `client` | the engine endpoints, `/v1/models`, `/props`, `/api/*`, `/status`, `/metrics`, `/router`, `/router/models`, `/router/gpu`, `/router/history`, `/router/loads`, `/router/unloads`, `/router/status_timeline`, the lease API, translate |
| `admin` | everything `client` can, plus `/router/reload`, `/router/start`, `/router/stop`, `/router/restart`, `/router/release`, `/router/reclaim`, `/router/reset_history`, `/models/load`, `/models/unload` |

`api.ROUTE_AUTH` is the table; `tests/unit/test_route_auth.py` fails on a route missing from it. A client that wants a model held or loaded takes a lease (with `load`), which a client key may do; only an admin forces anything.

**The web UIs go behind a reverse proxy.** They call the API themselves (`/dash` polls `/status` and has the load/unload, start/stop and reset buttons; `/chat` streams `/v1/chat/completions`), and a browser cannot add a key to those calls. Keep the router on localhost (`run.sh` binds `127.0.0.1`) and let the proxy authenticate the person, then add an admin key to everything it forwards. For example, Caddy with HTTPS for the LAN:

```caddy
router.lan {
	tls internal
	basic_auth {
		andrew <hash from `caddy hash-password`>
	}
	reverse_proxy 127.0.0.1:11434 {
		header_up Authorization "Bearer {env.ROUTER_UI_KEY}"  # replaces whatever the browser sent
		flush_interval -1                                     # SSE streams pass through unbuffered
		transport http {
			read_timeout 10m                                  # outlasts a lease long-poll and a long generation
		}
	}
}
```

The proxy can take TCP 443 on the router's own machine: Caddy's packaged service has `CAP_NET_BIND_SERVICE`, and a hand-run binary needs `sudo setcap cap_net_bind_service=+ep $(which caddy)`. `tls internal` issues from Caddy's own CA, which the LAN's browsers must trust once (`caddy trust` prints where its root is); a real domain with a DNS challenge avoids that. `ROUTER_UI_KEY` comes from the Caddy service's environment file. The proxy's config and that file hold an admin key in plaintext, so they must be unreadable by the user the router's agents run as (e.g. `root:caddy`, mode 0640). Proxied traffic and a local agent's both reach the router from `127.0.0.1`, which is why the UI's own calls need a key rather than an exemption.

**Cross-site browser requests are refused**, with or without a keys file: a request to any route that is not open, carrying `Sec-Fetch-Site: cross-site` or `same-site` (or, from a browser that sends no `Sec-Fetch-Site`, an `Origin` that is not the request's own host), is a 403 (`cross_site_request`), whatever key it carries. The proxy adds an admin key to everything a logged-in browser sends, and a router on localhost with no keys answers any page the browser has open; without the check, a page elsewhere could stop or reload the router with an `<img>` or a form. The router sends no CORS headers, so no browser client could use it cross-origin anyway; curl, SDKs and agents send neither header and are unaffected. For the same reason `/router/start`, `/router/stop`, `/router/restart` and `/router/reset_history` are `POST` (a `GET` is the catch-all's 404).

Step by step, with the commands for this box: `docs/keys-proxy-cheatsheet.md`.

**Keep the agents away from the router's files.** A key protects nothing from an agent that can change what the router reads: one that can write the router's checkout can add its own hash to the keys file, or drop `api_keys_file` from `router.toml`, then reload; one that runs as the router's user can also read the replicas' environment (the replica key) and signal them. On this box the router runs as the operator's user (the operator's user), which owns the checkout, the engines and the weights, and the agents are what is fenced off: external-subagents' sandbox children see none of `/opt`, `/srv` and its own config, and fleetd gets an account of its own. (A dedicated router user was tried and reverted: every deploy and edit needed `sudo`, and the kernel hides page-cache residency from a process that can't write the file, so the loads table recorded every load as fully cached.) Anything that runs unsandboxed as the router's user is trusted with it.
- An agent can read any key kept where its user can read it (external-subagents' config, for example), so give those clients `client` keys and keep admin keys out of the agents' user's reach.

### Engine endpoints

The router serves a fixed list of engine endpoints (`src/routes.py`), all `POST`, all queued through the scheduler, each naming its model in the JSON body:

| Endpoint | Engines |
| --- | --- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` | llama.cpp and Strata (both implement Anthropic's Messages API natively; nothing is translated) |
| `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/completion`, `/infill`, `/tokenize`, `/detokenize`, `/apply-template` | llama.cpp |

Every other path gets OpenAI's 404 (`Invalid URL (POST /x)`, `error.code = "unknown_url"`) before the scheduler sees it, so it loads nothing. That covers llama.cpp's aliases without `/v1` (`/chat/completions`, `/embeddings`, ...) and its admin routes (`/slots/{id}` save/restore/erase, `POST /props`, `/lora-adapters`, `/models`), which would change replicas the router owns. A client's `id_slot` is removed from the body before forwarding: on a shared replica, a slot the client picks evicts another client's KV, and llama.cpp's own longest-prefix pick already finds a conversation's slot. A listed request naming no model is a 400 (`model_required`), since any replica would answer as whatever model is resident; an unknown model is OpenAI's 404 (`model_not_found`); a model whose engine does not serve the path is a 400 (`unsupported_endpoint`), all before any load. Nothing passes a request through to one replica: the `/instance/{port}/` proxy to the engines' own web UIs was removed in P2.8-2 and is a 404 like any other unlisted path. A replica's live stats, its slots included, are in `GET /status`.

The router answers llama.cpp's discovery routes itself, from its config and the weights' headers, never loading a model:

| Endpoint | Returns |
| --- | --- |
| `GET /health`, `GET /v1/health` | `{"status": "ok"}`, 503 while the router is inactive or down |
| `GET /props?model=<id>` | llama-server's props for that model, loaded or not: `default_generation_settings.n_ctx` (the same per-request window as `/v1/models`), `total_slots` (one replica's `np`, absent when llama-server picks it), `modalities`, `chat_template` (the one the engine renders), `model_path` (the weights' file name only, never the directory), `model_ftype`, and `is_sleeping` while no replica holds the model |
| `GET /props` | llama-server's router-mode answer (`role = "router"`, the stub keys its web UI reads) plus `models`, the configured ids |

### Status and metrics

The engines' own read endpoints (`/metrics`, `/slots`, Strata's `/status`) are not served; the router reads them from each **ready** replica itself, with its key, straight to the replica's port (not through the queue or the GPU locks, so polling never loads a model or holds up a swap; a replica still loading is not asked). A read is cached for a second, so every viewer and scraper shares one and llama.cpp's throughput gauges, which average over the window between two scrapes, keep a steady window.

| Endpoint | Returns |
| --- | --- |
| `GET /status` | `status` (the router's overall state) and `lifecycle`; `gpu_status` per GPU; `queue.depth`; `models`: every configured model with `state` (`ready` / `loading` / `unloaded`), `engine`, `gpus`, `ports`, `inflight`, `slots`, `queued`, `idle_s`, `leases`, `protected` while a swap may not evict it and `waiting_for` while its own load waits on protected models (P2.9; both absent otherwise), and `recent`: `decode_tok_s` / `prefill_tok_s`, token-weighted over its last 8 requests the engine timed (`decode_n` / `prefill_n` say how many; prefill counts only requests that processed 64 or more prompt tokens past the cache; a rate is null with none, and `recent` is null while the history DB cannot be read); `lease_queue`; `replicas`: per ready replica `port`, `model`, `engine`, `gpus`, `inflight` (the router's count), `ok` / `error`, and `stats` (below). `?stats=0` leaves `replicas` null and asks no replica anything, for a poller that only wants the models' states (`/chat` uses it between replies) |
| `GET /metrics` | Prometheus text: the router's `llama_router_*` (queue depth, per-GPU status, per-model residency, in-flight, queued and ready replicas, `model_protected` and `protection_held_idle_seconds_total` (P2.9: the seconds a protection of the model held a load back while the model had nothing in flight), leases by state and the lease queue, `loads_total` / `swaps_total` / `load_seconds_total` / `load_wait_seconds_total` / `load_evict_seconds_total` by model, outcome and trigger from the loads table, `unloads_total` / `unload_seconds_total` by model, trigger and outcome from the unloads table, `requests_total` and prompt / cached / predicted token totals by model from the history; `/router/reset_history` resets the last four; a history DB that cannot be read leaves only these counters out, logged once), then each ready replica's own families labelled with `model` and `port`: llama.cpp's `llamacpp:*`, Strata's `vllm:*` and `strata:*` (its `?format=prometheus`) |
| `GET /router/loads?model=&limit=` | one row per load the scheduler performed, newest first: `trigger` (`request`, `explicit`, `reload`, `reload_after_crash`, `lease`), `outcome` (`ok` / `failed` / `cancelled`), `error`, `evicted`, the model files' page-cache residency at the decision (`cache_resident_bytes` / `cache_total_bytes`), `key_name`, and the times: `total_s` (decision to ready) holds `wait_s` (the wait for the GPUs' lock: the queue the load sat in, not its cost; all of `total_s` for a load that never got the lock), the residency read, `evict_s` (killing the evicted models, null when none) and the spawn window, of which `spawn_s` (spawn to listening) and `load_s` (the load call to ready; null for Strata, which loads before it listens) are one replica's. A load's own cost is `total_s - wait_s` |
| `GET /router/unloads?model=&limit=` | one row per model whose replicas the scheduler killed, newest first: `trigger` (`swap`, with `evicted_for` the model whose load evicted it; `unload`, a `/models/unload`; `reload`, a config reload's swap-out), `outcome` (`ok`, `failed` when a kill raised, `cancelled` by a stop), `replicas`, `kill_s` (first SIGTERM to the last exit, any wait out `GRACEFUL_KILL_TIMEOUT` included), `wait_s` (the wait for the GPUs' lock; null for a swap, whose load row has it), `key_name`. A stop's kills and crashes are not unloads. Each row also writes the model's `footprint` row in the history DB (no route; read it with `sqlite3`): the sampler's window as it stood (`samples`, per-replica MiB `vram_p95_mib`/`vram_max_mib`/`host_p95_mib`/`mapped_p95_mib`, the `correction`), the estimate's `projected_vram_mib`, both in full as JSON (`projected`, `measured`), `unload_id` and `load_id` (the model's latest ok load); a stop writes one per resident model with trigger `stop` and no `unload_id`, so the window survives a restart. A model with no sampled point writes none |

The footprint (P3-6) is served from the same data. `GET /router/footprint` gives, per configured model, the projected estimate (`footprint/estimate.py`, read per request with the GGUF headers cached by file version; one replica's, with a Strata replica's reported expert cache joined in while it reports one), the sampler's measured window (`vram` / `host` / `mapped`, each `last` / `p95` / `max` in MiB, summed over the model's `replicas`, beside `vram_per_replica` / `host_per_replica` / `mapped_per_replica`), the correction (the EWMA, alpha 0.2, of measured over projected VRAM per replica; a 0 VRAM measurement is not folded in), and for Strata models the engine's own report; then, per card, the `unattributed` VRAM and the `device` used/total. Each `GET /status` model row carries a `footprint` block (`projected_vram_mib`, `measured_vram_p95_mib`, `correction`, all per replica), and `/status` has the cards' `unattributed` and `device` as a top-level `footprint` (`?stats=0` included: it reads the sampler, not a replica). Read them with their limits in mind: `projected_vram_mib` sums the known terms only (llama.cpp's `misc` is always unknown, and an unloaded Strata model's projection leaves out its expert cache, compute and MTP until a replica reports them, so it jumps on load; `/router/footprint`'s `projected.unknown` lists them, and `projected_error` says why a projection is `null`); `measured_vram_p95_mib` outlives the replica by up to the 2 hour window and the `correction` indefinitely (both are history on an unloaded row); a replica measuring 0 VRAM shows a measured 0 and no correction. `GET /metrics` adds the `llama_router_footprint_projected_mib` / `llama_router_footprint_measured_mib` / `llama_router_footprint_correction` gauges, every tier per replica like the projection. The sampler reads the cards' `mem_info_vram_*` under `FOOTPRINT_SYSFS_ROOT` (default `/sys/class/drm`; the contract tests point it at a fixture so `device` and `unattributed` are deterministic).

A replica's `stats` is one shape for both engines: `phase` (`idle`, `reading`, `generating`; Strata also `unloaded`), `tok_s` (decode, while generating) and `prefill_tok_s`, `processing` and `queued` (inside the engine), `slots` (`total`, `busy`, and per slot `n_ctx`, `phase`, `tokens` and `fill` = tokens / `n_ctx`), `kv_fill` (the fullest slot; llama.cpp reports no KV-usage metric, so this is the slot's context fill), `totals` (`prompt_tokens` net of the cache, `cached_tokens`, `predicted_tokens`, their seconds, and Strata's `requests`), `draft` (`drafted`, `accepted`, `acceptance`, when the engine drafts), and `extras`: llama.cpp's other gauges and per-position draft acceptance; Strata's recent-request table (`hit_rate` = the VRAM expert hit rate, `pcie_share`), the conversation cache and the engine's facts (experts in VRAM, KV, context).

The dashboard's Router card has three admin actions: **Reload Config** (`POST /router/reload`; the reply's reloaded / unloaded / added / removed models, or its error, shown on the card) and **Unload All** (`POST /router/restart`, after a confirm: every replica killed, every lease revoked, queued requests failed; the next request loads its model again), and the **release GPU** switch in the card's head for outside GPU use (benchmarking or trying an engine on the card): `POST /router/release` unloads everything as Unload All does, then refuses every load, request for a model and lease with a 503 `gpu_released` until `POST /router/reclaim`. It is kept as a `gpu-released` file beside the history DB, so a restart stays released; `/router` and `/status` carry `gpu_released`. A 500 `release_incomplete` means a replica would not exit, so check the card before using it. The pages' name, in the navbar and the tab title, is `[router] ui_title` (default `LLaMa Router`), read per page load, so a reload renames them. The dashboard's model list polls `/status`: each row shows its GPU (in the GPU's color once loaded, pulsing while it loads, `?` while it has no place), engine, port and queued requests, then its rolling decode and prefill rates (`recent`) and its slots idle / reading / generating; every row keeps the same lines in every state, so a load moves nothing. Every row also has a fourth line with the footprint, loaded or not (projected VRAM, the p95 measured and the correction, dimmed, with the tooltip saying so, while no replica is ready and a window is kept, since both outlive the replica). The row's details button opens its replicas' live panels in a popover (above them the footprint from `/status`: projected vs p95 measured VRAM per replica, the correction as `×1.07`, and each card's `unattributed` VRAM beside the card's used and total, a null shown as a dash; nothing extra is polled; phase, tok/s, slot occupancy and fill, queue, draft acceptance; Strata's request table, expert hit rate and conversation cache). `/chat` is the router's own chat: every configured model from `/v1/models`, each request streamed through `/v1/chat/completions` like any client's (so it queues, loads and honors leases; a 409 `model_leased` says which lease is in the way), reasoning folded away once the answer starts, tok/s and prompt/cached counts from the reply's `timings`, a Stop that ends the request (the dropped stream cancels it upstream), pictures for a model whose row lists image input, and history in the browser. Both start from Strata's MIT web app (`src/chat/assets/NOTICE.md` names the version copied and what changed).

### Ollama-compatible discovery

Agents that detect a local server through Ollama's API (Cline's Ollama provider, Continue, Zed, opencode) find the router through these endpoints. They are built from the router's config and never load a model. Chat still goes through `/v1/chat/completions`; Ollama's native `/api/chat` is not implemented (see `docs/ollama-compat.md`).

| Endpoint            | Returns                                                                                          |
| ------------------- | ------------------------------------------------------------------------------------------------ |
| `GET /api/version`  | `{"version": ...}`                                                                               |
| `GET /api/tags`     | One entry per configured model, `parameter_size` from `[openai]` `param_tags` or the id          |
| `POST /api/show`    | `model_info.<arch>.context_length` (same value as `/v1/models`) and `capabilities` (`tools` and `thinking` from the row's `supported_parameters`, `vision` from its modalities) |

### OpenAI model listing

| Endpoint                 | Returns                                                                                                                                                          |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/models`         | Every configured model, loaded or not, built from its file and its weights (no process is asked): OpenAI's required `id`/`object`/`created`/`owned_by`, llama.cpp's `meta` (`vocab_type`, `n_vocab`, `n_ctx_train`, `n_embd`, `n_params`, `size`, `ftype`) from the GGUF header (a Strata model's `--native` file), input modalities from the `mmproj` file's header (or Strata's `vision` key), the per-request `context_length` (`kv-unified-per-slot`, else `ctx-size / parallel`, or Strata's `--max-context`, capped at `n_ctx_train`; `[openai]` only when none is derived) mirrored into `max_model_len` (vLLM-style clients: Continue, LiteLLM, pi-local-models) and `meta.n_ctx` (llama.cpp-style clients: Hermes, Crush, Zed, Goose), `supported_parameters` from the engine and the chat template, and `pricing` from `[openai]` |
| `GET /v1/models/{model}` | The single row, field-for-field with the listing; an unknown id gets OpenAI's 404 body (`error.code = "model_not_found"`)                                        |

`STRICT_OPENAI_MODELS` (in `[router]`, default off) projects the public listing and the single-model route down to OpenAI's declared fields — `meta`, `pricing`, `context_length`, `max_model_len` drop out — for clients that validate strictly. Internal consumers (`/api/show`, `/router/models`, `/dash`) always see the full row.

### Model leases

A lease keeps a model resident for a client that will come back to it (an agent harness running a job on a local model): while the lease is live the model is not evicted and no load that would evict it runs. Requests for the leased model are served for everyone, holder or not. The contract is external-subagents' `docs/router-lease-api.md`; `docs/phased-plan.md` (P2.7) records the router's decisions.

- **One conflict rule.** A load conflicts with a lease when the eviction planner would have to evict the leased model to fit it (`Scheduler.lease_conflicts` over `_plan_evictions`, which takes the leased models as a pinned set and evicts them last). A leased model keeps its place whether or not it is loaded right now. Leases on the same model share; two leases conflict when loading one model would evict the other.
- **Who gets a 409.** A request whose model's load would evict a leased model fails with 409 `model_leased` (OpenAI's error shape plus `conflicts`; not 429 or 503, which the SDKs retry) when the scheduler would plan that load, so it never holds the queue. `QUEUE_FORCE_LOAD_TIMEOUT` never overrides a lease. `/models/load` of a conflicting model and `/models/unload` of a leased one answer 409 too; with `"force": true` in the body they revoke the leases in the way. A refused load records no `/router/loads` row.
- **TTL.** A lease expires unless renewed: `POST …/renew`, an open poll (renewed as it starts, at least every half TTL while it waits, and as it returns; a poll whose client hangs up stops there), or any request carrying `X-Router-Lease: <id>`, which keeps the lease alive for as long as it is in flight, a stream longer than the TTL included, and restarts the TTL when its reply ends (the header is not forwarded to the replica). An expired lease stops protecting its model at once; nothing in flight is killed. A queued lease that is neither polled nor renewed within its TTL expires too.
- **The lease queue** is FIFO: a queued lease is granted once nothing granted and nothing queued ahead of it conflicts with it (a lease on other GPUs passes a blocked one). Grants happen only in the lease operations and the scheduler's sweeper, never on a read (`GET /router`, the listing, a renew). With `load: true` a grant loads the model as the scheduler's own load, trigger `lease` in `/router/loads`; the reply does not wait for it, and a load whose lease has ended by the time it gets the GPUs does nothing and records no row.
- **Revocation.** A forced load or unload, a config reload of the model, `/router/stop`, and a `[router]` edit that makes two granted leases conflict revoke (state `revoked`, which the holder reads on its next poll or renew). The lease then carries a `reason` in prose and a `revoked_by` code to act on:

  | `revoked_by` | Cause | What the holder should do |
  | --- | --- | --- |
  | `force` | an operator's forced `/models/load` or `/models/unload` | back off: the operator wanted the GPU |
  | `reload` | a config reload of its model, or its model removed | acquire again at once |
  | `stop` | `/router/stop` or a shutdown | acquire again, as after a restart's 404 |
  | `conflict` | a `[router]` edit (e.g. a lower `MAX_MODELS_PER_GPU`) made it conflict with an earlier grant | queue again |
- **The id is a bearer secret**: only it renews, polls or releases a lease, and the listing shows `"id": "redacted"`. Leases live in memory: after a restart every id answers 404 and the client acquires again. An ended lease answers for 5 minutes, then its id is forgotten.

| Endpoint | Does |
| --- | --- |
| `POST /router/leases` | `{model, holder, ttl_s (default 120, 1 to 86400), queue (default false), load (default false)}`. 200 `{lease}` granted, with `model_state` (`ready`, `loading`, or `unloaded` for a lease taken with `load: false` on a model not loaded); 202 `{lease}` queued (`queue: true`), with `position` (1 = next) and `ahead` (the leases it waits for); 409 `model_leased` with `conflicts: [{holder, model, state, age_s, idle_s, inflight, waiters}]`; 404 `model_not_found`; 422 for a bad body |
| `GET /router/leases` | `{leases: [{id: "redacted", holder, model, state, age_s, idle_s, expires_at}]}`, every lease the router still knows (with a keys file, also `key`: the name of the key that took it, as on `{lease}`) |
| `GET /router/leases/{id}?wait=<s>` | `{lease}`; with `wait` (capped at 120 s) a long-poll that returns as soon as the state changes (`queued` → `granted`, or `expired` / `revoked`), else after `wait` with the state unchanged. 404 for an unknown id |
| `POST /router/leases/{id}/renew` | `{lease, wanted_by: [{holder, model, queued_s}]}`: the queued leases this one holds back, the signal a holder yields on. A lease that already ended is returned as it is, not renewed |
| `DELETE /router/leases/{id}` | Releases the lease and forgets its id: 200 `{lease}`, then 404 |

`age_s` counts from the grant (from the request while queued), `idle_s` from the last request that carried the lease's header (renewing is not using). `waiters` is how many queued leases a conflicting lease holds back.

`GET /router` adds, beside its existing fields, `models`: one entry per model that is loaded or leased, with `inflight` (requests on its replicas), `slots` (the preset's `np`, or a Strata JSON's `parallel`, times `instances`; null when the engine picks the count: `np` unset or -1), `queued` (requests waiting for it), `idle_s` (since its last request; null if none) and `leases: [{holder, state, age_s, idle_s}]`; and `lease_queue: [{holder, model, state, position, queued_s, waiting_for}]` (`waiting_for` names the models in the way; a lease with `load` held back by a protection also lists them in `protected`, and its holder's view has `{"holder": "protection", "model": ...}` in `ahead`). A model's entry carries `protected` while a protection holds.

Scheduler settings live in `router.toml`'s `[router]` table beside `api_port` (default 8000) and `llm_base_port` (required): `MAX_MODELS_PER_GPU` (default 1), `EVICTION_POLICY` (`lru`/`fifo`), `QUEUE_HEAD_GRACE` (seconds, default 0), `QUEUE_FORCE_LOAD_TIMEOUT` (seconds, default 300), `NUM_GPUS` (optional override), `STRICT_OPENAI_MODELS` (bool, default false), `api_keys_file` (path, unset = no auth; see API keys), `ui_title` (string, default `LLaMa Router`: the web UIs' name in the navbar and tab title), `UPSTREAM_READ_TIMEOUT` (seconds, default 3600: how long a non-streamed request waits for its engine, which sends nothing until it is done) and `UPSTREAM_STREAM_READ_TIMEOUT` (seconds, default 600: the longest a stream may go without a chunk, the first coming only after prefill; both were a fixed 300 until 2026-11-06, which cut off long non-streamed answers from slow models), `EVICTION_COOLDOWN` (seconds, default 120, 0 = off: the longest a load waits on one protected model, and how soon a swapped-out model must come back to get a cooldown; see Protections against thrash), `EVICTION_GRACE` (seconds, default 5: how long a resident stays protected after its last request ends; 0 protects it only while it has requests; both defaults come from the 2026-10-19 thrash test, `scripts/thrash-test.py`), plus the health-check/load/unload timings shown in `examples/router.toml`.

## Design docs

| Doc | Covers | Status |
| --- | --- | --- |
| `docs/ollama-compat.md` | Ollama discovery endpoints (phase 1) and the native chat translation (phase 2) | phase 1 implemented |
| `docs/scheduler-budgets.md` | replacing the `MAX_MODELS_PER_GPU` count cap with VRAM/RAM budgets: memory tiers, how each engine claims VRAM, load ordering, reload cost, eviction policy | design agreed |
| `docs/phased-plan.md` | the phase order (P0 specs and a fake `llama-server`, through P5 dynamic placement), with exit criteria per phase | P0 to P2.9 and P3-0 to P3-8 done and deployed (P2.9's thrash test picked grace 5 s, cooldown 120 s); P3.5's cost table measured; next, its "Before P4" list: P3's exit checks on live traffic, P3.5's two open runs, then P4 |
| `docs/keys-proxy-cheatsheet.md` | setting up and using API keys and the reverse proxy, who the router runs as, deploys | active |
| `specs/openai-models.yaml` | the vendored OpenAI models API schema; `src/openai_spec.py` mirrors it and `tests/unit/test_openai_spec.py` fails on drift | active |

