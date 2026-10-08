# tests

The parts every case shares: the throwaway router, the fixtures that own it, and
the measurements taken from its replies. `harness.py` generates a `config.json`
and a `presets.ini` from `../configs.toml`, runs `src/main.py` as a subprocess in
its own session, and times each streamed token so concurrency can be read back
without trusting the router's own bookkeeping. `conftest.py` turns that into one
session scoped router plus the preflight that refuses a busy card.

```
core/
├── harness.py     config generation, RouterProcess, stream timing, the slot probe
├── fake_boot.py   the fake-tier boot helpers (boot_router, fake_cfg) — not a
│                  conftest: the GPU tier and the fake tier collide on
│                  sys.modules names when collected in one run
└── conftest.py    the cfg, preflight and router fixtures, re-exported by ../conftest.py
```

Nothing here imports `src`, so a case only ever sees the router's HTTP surface.
The slot probe reads `/slots?model=<id>` on the replica port, because the spawned
process is llama.cpp's own router and its per model views are keyed by name.
