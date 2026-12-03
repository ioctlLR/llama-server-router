# tests

The parts every case shares: the throwaway router, the fixtures that own it, and
the measurements taken from its replies. `harness.py` generates a `router.toml`
and one `models/<id>.toml` per case model from `../configs.toml`, runs `src/main.py` as a subprocess in
its own session, and times each streamed token so concurrency can be read back
without trusting the router's own bookkeeping. `conftest.py` turns that into one
session scoped router plus the preflight that refuses a busy card.

```
core/
├── harness.py     config generation, RouterProcess, stream timing, the slot probe
├── tomlw.py       the minimal TOML writer the harnesses write router.toml and
│                  the model files with (and tests edit them through)
├── gguf_files.py  tiny model and mmproj GGUFs for the /v1/models metadata tests
├── fake_boot.py   the fake-tier boot helpers (boot_router, fake_cfg) — not a
│                  conftest: the GPU tier and the fake tier collide on
│                  sys.modules names when collected in one run
├── inproc.py      the stateful tier's world: FakeWorld.spawn (a procs.Spawner)
│                  and FakeWorld.transport (httpx) turn every child the router
│                  spawns into an in-process copy of ../fake/llama_server.py,
│                  crashable, with held loads/generations and injected failures;
│                  snapshot() reads LLMRouter.inspect() for the invariants
├── vtime.py       VirtualLoop: an event loop on virtual time (it jumps to the
│                  next timer when nothing is ready, never sleeps), with
│                  to_thread and aiosqlite run on the loop, so a stateful
│                  replay is the same on any host; nothing ready and no timer
│                  raises Deadlock with every task's stack
├── fakeproc.py    a fake /proc and a fake /sys/class/drm: processes (stat with a
│                  starttime, smaps_rollup, one DRM client per pid) in trees,
│                  cards whose mem_info_vram_used is the world's own truth and
│                  can stop answering (wedged, file gone, no card at all), the
│                  idle supervisor dying where it stands, and the
│                  inspect()-shaped snapshot of them, so a footprint test can
│                  state what the sampler must report (the ledger closing per
│                  pdev, a rate being one process's delta) without reading it;
│                  gate_fdinfo stops one read on a pipe, so the loop can be
│                  served a report between two reads of one sample
└── conftest.py    the cfg, preflight and router fixtures, re-exported by ../conftest.py
```

Nothing in `harness.py` or `fake_boot.py` imports `src`, so those cases only ever
see the router's HTTP surface. `inproc.py` is the exception on purpose: it
constructs `LLMRouter` with the fake spawner and transport so the scheduler's
locks and leases can be checked after every step.
The slot probe reads `/slots?model=<id>` on the replica port, because the spawned
process is llama.cpp's own router and its per model views are keyed by name.
