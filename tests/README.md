# llama-router

Integration tests that run a real router against real weights, since the behavior
they check is scheduling and concurrency and neither survives a mock. Each test
spawns `src/main.py` as a subprocess on its own port, drives it over HTTP like any
client, and reads concurrency off token arrival times. Everything the tests point
at lives in `configs.toml`: the router's port, its scheduler settings, the two
model directories and the size of every case.

Every request sends the same essay from `prompt.txt`, about 14k tokens, and asks
for a 2000 word continuation of it. Only the closing line differs per request, so
the long prefix is shared exactly the way a fleet of agents on one system prompt
shares theirs, and both the prefill and the generation are large enough that a
scheduler cannot hide behind short requests.

```
tests/
├── pytest.ini                  markers; addopts defaults to the no-GPU tier
├── configs.toml                ports, llama-server path, model dirs, case sizes
├── prompt.txt                  the shared 9.4k word essay every request sends
├── conftest.py                 hands pytest the fixtures in core
├── core/                       the router subprocess, the fixtures, the measurements
├── test_request_order.py       a queued second model may not be overtaken
├── test_canceled_order.py      a dropped client frees its slot immediately
├── test_concurrent_request.py  users on one model have to generate at the same time
├── contract/                   wire-shape pins over a fake llama-server (no GPU)
├── unit/                       pure unit tests (OpenAI spec mirrors, pricing)
├── stateful/                   Hypothesis state machines over the in-process router (no GPU)
└── fake/                       the fake llama.cpp server and its own tests
```

Run everything with `./run_tests.sh` from the repo root, which uses the repo
`.venv` and runs the `gpu` marked tests with output unbuffered. A bare `pytest`
collects them and filters them out, so nothing touches the GPU by accident. Single
cases take the usual selectors, for example
`python -m pytest tests -m gpu -s -k u4-p2`.

`test_concurrent_request.py`'s speedup check is model dependent: how much P
batched streams beat one is up to the engine, the model and the card, and the
bars in `configs.toml` were set on other weights. Take a speedup failure lightly
until the previous branch, run with the same model and parameters, passes where
this one fails. Its overlap, slot and first-token checks are the router's.

The `contract/`, `unit/` and `fake/` tiers need no GPU, weights, or llama.cpp
build: they boot the real router against `fake/llama_server.py`, a FastAPI stub
of llama.cpp's server API. `pytest tests` runs exactly that tier (pytest.ini
defaults to `-m "not gpu"`); the repo README's "Contract and unit tests" section
lists what each file pins. `stateful/` runs the real `LLMRouter` in one process
with its children and their HTTP faked (`core/inproc.py`: each spawn becomes an
in-process copy of the fake server, reachable through an httpx transport keyed
by port, crashable, with held loads and generations and injected load failures)
and lets Hypothesis order loads, evictions, crashes and cancels while checking
the lock, lease, swap and no-orphan invariants after every step (and that
nothing runs while nothing is loaded).

The tests want the whole card to themselves: they refuse to start when GPU 0 has
less free memory than `min_free_vram_mib`, and a model the deployed router loads
mid-run will make the swaps fail. The router log of a failed run is printed at the
end of the session.
