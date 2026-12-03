#!/usr/bin/env python3
"""
Post-deploy exercise of the scheduler paths against a running router

Each step drives one path the P2 scheduler rewrite owns, through the public API,
on real weights:

  swaps     every model in turn and back to the first; one model resident at a
            time, and the router's only engine children are that model's replicas
  key       only the router can reach a replica: every socket of its process
            tree (llama-server's workers included) listens on loopback, and
            each engine refuses a request without the router's key while
            /health stays open (one llama.cpp model, one Strata model)
  drop      a client that disconnects mid-stream frees the GPU and the
            llama.cpp slot (the slots as GET /status reports them)
  unload    an unload completes while GET /status polls (it reads the replicas
            off the queue and the GPU locks: the reader-starvation case), and
            with nothing loaded no engine process runs
  crash     kill -9 a replica's leader; its whole tree dies and the next request
            reloads the model (one llama.cpp model, one Strata model)
  stop      (--stop only) SIGTERM the router: exit 0, no engine process left,
            card back at baseline

It loads and evicts models, so it takes the GPU for the duration. Run it on the
box, against a router nobody else is using. A router with a keys file (P2.8-3)
wants an admin key: --api-key, or ROUTER_API_KEY; the key step then also checks
that the router itself refuses a request without one.

    scripts/soak-exercise.py --llama Qwen3.8-27B --strata Qwen3.8-Flash-Next \\
        --log router.log --stop
"""

import argparse
import asyncio
import os
import re
import signal
import subprocess
import sys
import time

import httpx

# Anchored to the executable: a process merely naming a path under llama-server-router
# (a `tee .../router.log` capturing the router's output) is not an engine.
ENGINE_PROCS = re.compile(r"^\S*llama-server(\s|$)|^\S*Strata/engine/strata(\s|$)|^\S*python\S*\s+\S*serve/server\.py")


class Run:
    """Collects PASS/FAIL lines and prints a summary"""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: object, detail: str = "") -> None:
        ok = bool(ok)
        self.results.append((name, ok, detail))
        say("PASS" if ok else "FAIL", name, detail)

    def summary(self) -> int:
        print("\nSUMMARY", flush=True)
        for name, ok, _ in self.results:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}", flush=True)
        passed = sum(ok for _, ok, _ in self.results)
        print(f"{passed}/{len(self.results)} passed", flush=True)
        return 0 if passed == len(self.results) else 1


def say(*parts: object) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *parts, flush=True)


def vram_mib(card: str) -> int:
    with open(f"/sys/class/drm/{card}/device/mem_info_vram_used") as f:
        return int(f.read()) // 2**20


def engine_procs() -> list[dict]:
    """Every engine process on the box, router-spawned or orphaned"""
    out = subprocess.run(["ps", "-eo", "pid,ppid,pgid,args"], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines()[1:]:
        pid, ppid, pgid, args = line.split(None, 3)
        if ENGINE_PROCS.search(args) and "soak-exercise" not in args:
            rows.append({"pid": int(pid), "ppid": int(ppid), "pgid": int(pgid), "args": args[:140]})
    return rows


def router_pid(port: int) -> int:
    """The pid listening on the router's port"""
    out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True).stdout
    m = re.search(r"pid=(\d+)", out)
    if not m:
        sys.exit(f"no process listening on :{port}")
    return int(m.group(1))


def process_tree(root: int) -> set[int]:
    """root and every descendant"""
    out = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines()[1:]:
        pid, ppid = (int(x) for x in line.split())
        children.setdefault(ppid, []).append(pid)
    tree, todo = set(), [root]
    while todo:
        pid = todo.pop()
        tree.add(pid)
        todo += children.get(pid, [])
    return tree


def listening() -> list[tuple[str, int, int]]:
    """(address, port, pid) for every listening TCP socket on the box"""
    out = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        addr, _, port = line.split()[3].rpartition(":")
        rows += [(addr, int(port), int(pid)) for pid in re.findall(r"pid=(\d+)", line)]
    return rows


def proc_args(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


class Exercise:
    def __init__(self, args: argparse.Namespace, client: httpx.AsyncClient, run: Run) -> None:
        self.a = args
        self.c = client
        self.run = run
        self.base = args.url.rstrip("/")

    async def status(self) -> dict:
        return (await self.c.get(f"{self.base}/router")).json()

    async def chat(self, model: str) -> tuple[int, float, str]:
        t = time.monotonic()
        r = await self.c.post(f"{self.base}/v1/chat/completions", json={
            "model": model, "max_tokens": 24,
            "messages": [{"role": "user", "content": "Reply with one short sentence."}]})
        dt = time.monotonic() - t
        if r.status_code != 200:
            return r.status_code, dt, r.text[:300]
        msg = r.json()["choices"][0]["message"]
        return 200, dt, (msg.get("content") or msg.get("reasoning_content") or "")[:60]

    def ports_of(self, s: dict, model: str) -> list[int]:
        return [int(p) for p, m in s["instances"].items() if m == model]

    def router_children(self) -> list[dict]:
        """The engine processes the router spawned itself (replica leaders)"""
        rp = router_pid(self.a.port)
        return [p for p in engine_procs() if p["ppid"] == rp]

    async def swaps(self, models: list[str]) -> None:
        say("== swaps ==")
        for m in models + models[:1]:
            code, dt, text = await self.chat(m)
            s = await self.status()
            live = sorted(set(s["instances"].values()))
            self.run.check(f"swap -> {m}", code == 200 and live == [m],
                           f"{code} in {dt:.1f}s, instances={live}, vram={vram_mib(self.a.card)} MiB, text={text!r}")
            children = self.router_children()
            self.run.check(f"only {m}'s replicas run while it is loaded", len(children) == len(self.ports_of(s, m)),
                           f"{len(children)} engine children, ports={self.ports_of(s, m)}")

    async def key(self, model: str) -> None:
        say(f"== only the router reaches {model} ==")
        code, _, text = await self.chat(model)
        ports = self.ports_of(await self.status(), model)
        if code != 200 or not ports:
            self.run.check(f"{model} key setup", False, f"load {code}, ports={ports}, text={text!r}")
            return
        port = ports[0]
        leader = next((pid for _, p, pid in listening() if p == port), None)
        if leader is None:
            self.run.check(f"{model} key setup", False, f"nothing listens on {port}")
            return
        tree = process_tree(leader)
        sockets = [(a, p, pid) for a, p, pid in listening() if pid in tree]
        exposed = [(a, p) for a, p, _ in sockets if a not in ("127.0.0.1", "[::1]")]
        self.run.check(f"{model} listens on loopback only", sockets and not exposed,
                       f"sockets={sorted({(a, p) for a, p, _ in sockets})}")
        # The HTTP servers in the tree: llama-server's supervisor and workers, or Strata's server.py.
        http_ports = sorted({p for _, p, pid in sockets
                             if ENGINE_PROCS.search(proc_args(pid)) and "Strata/engine/strata" not in proc_args(pid)})
        refused = {}
        async with httpx.AsyncClient(timeout=10) as bare:
            for p in http_ports:
                refused[p] = (await bare.get(f"http://127.0.0.1:{p}/props", params={"model": model})).status_code
            health = (await bare.get(f"http://127.0.0.1:{port}/health")).status_code
        self.run.check(f"{model} refuses a request without the router's key",
                       refused and all(c == 401 for c in refused.values()), f"/props without a key: {refused}")
        self.run.check(f"{model} /health stays open", health == 200, f"{health}")
        if self.a.api_key:
            async with httpx.AsyncClient(timeout=10) as bare:
                code = (await bare.get(f"{self.base}/status", params={"stats": 0})).status_code
            self.run.check("the router refuses a request without its key", code == 401, f"GET /status: {code}")

    async def drop(self, model: str) -> None:
        say("== client drops mid-stream ==")
        n = 0
        async with self.c.stream("POST", f"{self.base}/v1/chat/completions", json={
                "model": model, "stream": True, "max_tokens": 3000,
                "messages": [{"role": "user", "content": "Write a very long story about a lighthouse."}]}) as r:
            async for line in r.aiter_lines():
                n += line.startswith("data:")
                if n >= 20:
                    break
        t = time.monotonic()
        gpu_idle, busy = False, None
        # llama.cpp notices the closed socket on its next write, so give it a moment; the
        # router's stats are up to a second old.
        while time.monotonic() - t < 10:
            st = (await self.c.get(f"{self.base}/status")).json()
            gpu_idle = all(v == "idle" for v in st["gpu_status"].values())
            slots = [sl for rep in st["replicas"] or [] if rep["model"] == model
                     for sl in ((rep["stats"] or {}).get("slots") or {}).get("items", [])]
            busy = [sl["id"] for sl in slots if sl["busy"]] if slots else None
            if gpu_idle and slots and not busy:
                break
            await asyncio.sleep(0.25)
        dt = time.monotonic() - t
        self.run.check("GPU idle after drop", gpu_idle, f"{dt:.2f}s after reading {n} chunks")
        self.run.check("llama.cpp slot freed after drop", busy == [],
                       f"processing slots={busy} after {dt:.2f}s (None: /status reported no slots)")

    async def unload_under_polling(self, model: str) -> None:
        say("== unload while /status polls ==")
        stop = asyncio.Event()
        hits = 0

        async def poll() -> None:
            nonlocal hits
            while not stop.is_set():
                try:
                    await self.c.get(f"{self.base}/status")
                    hits += 1
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.02)

        pollers = [asyncio.create_task(poll()) for _ in range(4)]
        await asyncio.sleep(1.0)
        t = time.monotonic()
        r = await self.c.post(f"{self.base}/models/unload", json={"model": model})
        dt = time.monotonic() - t
        stop.set()
        await asyncio.gather(*pollers)
        s = await self.status()
        self.run.check("unload completes under /status polling", r.status_code == 200 and dt < 20 and not s["instances"],
                       f"{r.status_code} in {dt:.1f}s, {hits} polls, instances={s['instances']}")
        await asyncio.sleep(1.0)
        self.run.check("no engine process with nothing loaded", not self.router_children(),
                       f"children={self.router_children()}, vram={vram_mib(self.a.card)} MiB")

    async def crash(self, model: str, leader: str) -> None:
        say(f"== kill -9 the {model} leader ==")
        code, _, _ = await self.chat(model)
        rp = router_pid(self.a.port)
        leaders = [p for p in engine_procs() if p["ppid"] == rp and re.search(leader, p["args"])]
        if code != 200 or len(leaders) != 1:
            self.run.check(f"{model} crash setup", False, f"load {code}, leaders={leaders}")
            return
        lead = leaders[0]
        tree = {p["pid"] for p in engine_procs() if p["pgid"] == lead["pgid"] or p["ppid"] == lead["pid"]}
        os.kill(lead["pid"], signal.SIGKILL)
        await asyncio.sleep(2.0)
        say(f"2 s after kill: survivors={sorted(tree & {p['pid'] for p in engine_procs()})}, "
            f"vram={vram_mib(self.a.card)} MiB")
        code, dt, text = await self.chat(model)
        s = await self.status()
        self.run.check(f"{model} reloads after kill -9", code == 200 and self.ports_of(s, model),
                       f"{code} in {dt:.1f}s, instances={s['instances']}, text={text!r}")
        orphans = sorted(tree & {p["pid"] for p in engine_procs()})
        self.run.check(f"{model} old tree fully gone after reload", not orphans, f"orphans={orphans}")

    async def stop_router(self, baseline_mib: int) -> None:
        say("== SIGTERM the router ==")
        rp = router_pid(self.a.port)
        os.kill(rp, signal.SIGTERM)
        t = time.monotonic()
        while time.monotonic() - t < 60:
            try:
                os.kill(rp, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.25)
        exited = time.monotonic() - t < 60
        await asyncio.sleep(2.0)
        self.run.check("router exited on SIGTERM", exited, f"{time.monotonic() - t:.1f}s")
        self.run.check("no engine process left after stop", not engine_procs(), f"left={engine_procs()}")
        self.run.check("card back at baseline", vram_mib(self.a.card) <= baseline_mib + 64,
                       f"vram={vram_mib(self.a.card)} MiB, baseline {baseline_mib} MiB")


async def main(a: argparse.Namespace) -> int:
    run = Run()
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    async with httpx.AsyncClient(timeout=900, headers=headers) as c:
        ex = Exercise(a, c, run)
        s = await ex.status()
        models = sorted(s["model_gpus"])
        baseline = vram_mib(a.card)
        if s["instances"]:
            say("router has models loaded; the baseline is taken after unloading them")
            for m in sorted(set(s["instances"].values())):
                await c.post(f"{ex.base}/models/unload", json={"model": m})
            await asyncio.sleep(2.0)
            baseline = vram_mib(a.card)
        say(f"models={models}, baseline={baseline} MiB")
        run.check("no engine process with nothing loaded at start", not ex.router_children(),
                  f"children={ex.router_children()}")
        if "swaps" in a.steps:
            await ex.swaps(models)
        if "key" in a.steps:
            await ex.key(a.llama)
            if a.strata:
                await ex.key(a.strata)
        if "drop" in a.steps:
            await ex.drop(a.llama)
        if "unload" in a.steps:
            if not ex.ports_of(await ex.status(), a.llama):
                await ex.chat(a.llama)
            await ex.unload_under_polling(a.llama)
        if "crash" in a.steps:
            await ex.crash(a.llama, r"llama-server")
            if a.strata:
                await ex.crash(a.strata, r"python|server\.py")
        if a.stop:
            await ex.stop_router(baseline)
    if a.log:
        with open(a.log, errors="replace") as f:
            worker = len(re.findall(r"^(\[\d+\] )?\d+\.\d+\.\d+\.\d+ [IWE] ", f.read(), re.M))
        run.check("worker stderr reaches the router log", worker > 50, f"{worker} llama.cpp log lines")
    return run.summary()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:11434")
    p.add_argument("--port", type=int, default=11434, help="router port, to find its pid")
    p.add_argument("--card", default="card1", help="DRM card of the GPU the models pin")
    p.add_argument("--llama", required=True, help="a llama.cpp model (drop, unload, crash)")
    p.add_argument("--strata", help="a Strata model to crash; omitted, that step is skipped")
    p.add_argument("--steps", default="swaps,key,drop,unload,crash")
    p.add_argument("--log", help="the router's captured output, to check worker stderr reaches it")
    p.add_argument("--stop", action="store_true", help="finish by SIGTERMing the router")
    p.add_argument("--api-key", default=os.environ.get("ROUTER_API_KEY"),
                   help="an admin key, for a router with a keys file (default: $ROUTER_API_KEY)")
    sys.exit(asyncio.run(main(p.parse_args())))
