"""
Measures llama.cpp slot save/restore across a process restart against a cold prefill

Runs its own multi-model supervisor the way the router does (--models-preset, the model
loaded through POST /models/load, "model" in every slot call's body) with --slot-save-path
on the supervisor's command line. Per length: a cold prefill into slot 0 and a save, then
the file is dropped from the page cache. After a kill and restart: a restore from disk and
the next turn (the saved tokens + 64 new ones, no id_slot), whose cache_n shows whether
llama.cpp's prefix match picked the restored slot. See docs/slot-persistence.md.

It takes the GPU for the duration (about 6 min on the 27B up to 128k): stop the router first.
The save files are deleted at the end unless --keep-files.
"""

import os
import sys
import glob
import json
import time
import shutil
import signal
import argparse
import tempfile
import subprocess

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from config import load_config  # noqa: E402  (the router's own loader and preset writer)
from replicas import preset_ini  # noqa: E402

TIMEOUT = httpx.Timeout(3600.0)


def say(*a):
    print(*a, flush=True)


class Server:
    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"
        self.proc = None

    def start(self) -> float:
        """Spawns the supervisor, loads the model, returns the load time in seconds"""
        env = dict(os.environ)
        for var, value in self.args.env:
            env[var] = value
        log = open(self.args.log, "a")
        self.proc = subprocess.Popen(
            [self.args.exe, "--host", "127.0.0.1", "--port", str(self.args.port), "--models-preset", self.args.presets,
             "--no-models-autoload", "--metrics", "--slot-save-path", self.args.save_dir],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(600):
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        t0 = time.time()
        httpx.post(f"{self.base}/models/load", json={"model": self.args.model}, timeout=TIMEOUT).raise_for_status()
        while True:
            rows = httpx.get(f"{self.base}/models", timeout=10).json().get("data", [])
            status = next((m.get("status", {}) for m in rows if m.get("id") == self.args.model), {})
            if status.get("value") == "loaded":
                return time.time() - t0
            if status.get("failed"):
                raise RuntimeError(f"load failed: {status} (see {self.args.log})")
            time.sleep(0.5)

    def stop(self) -> float:
        t0 = time.time()
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        return time.time() - t0

    def post(self, path, body):
        t0 = time.time()
        r = httpx.post(f"{self.base}{path}", json={"model": self.args.model, **body}, timeout=TIMEOUT)
        return r, time.time() - t0


def corpus_tokens(server, sources, need):
    """Source files concatenated and tokenized, at least `need` tokens"""
    text = ""
    for f in sorted(p for pattern in sources for p in glob.glob(pattern)):
        text += f"\n// ==== {os.path.basename(f)} ====\n" + open(f, errors="replace").read()
        if len(text) > need * 5:
            break
    r, _ = server.post("/tokenize", {"content": text})
    r.raise_for_status()
    toks = r.json()["tokens"]
    if len(toks) < need:
        raise SystemExit(f"corpus has {len(toks)} tokens, need {need}: add --source patterns")
    return toks


def drop_page_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main():
    llama_cpp = os.path.expanduser("~/src/vendor/llama.cpp")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a model id under the router config's models/")
    ap.add_argument("--lengths", default="8192,32768,65536,131072", help="comma-separated prompt lengths in tokens")
    ap.add_argument("--exe", default=f"{llama_cpp}/build-vulkan/bin/llama-server")
    ap.add_argument("--router-config", default="/opt/llama-server-router/configs/router.toml",
                    help="router.toml; the model's preset is generated from it as the router would")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--save-dir", default=os.path.expanduser("~/.cache/llama-slot-spike/"),
                    help="on the disk the router would use (not tmpfs)")
    ap.add_argument("--env", nargs=2, action="append", metavar=("VAR", "VALUE"),
                    default=[["GGML_VK_VISIBLE_DEVICES", "1"], ["HIP_VISIBLE_DEVICES", "0"], ["CUDA_VISIBLE_DEVICES", "0"]],
                    help="the child's GPU mask (defaults: this box's R9700)")
    ap.add_argument("--source", action="append",
                    default=[f"{llama_cpp}/tools/server/*.cpp", f"{llama_cpp}/src/*.cpp", f"{llama_cpp}/common/*.cpp"],
                    help="glob of text files for the prompt corpus")
    ap.add_argument("--log", default="slot-spike-llama-server.log")
    ap.add_argument("--out", default=None, help="JSON results (default: slot-spike-<model>.json)")
    ap.add_argument("--keep-files", action="store_true")
    args = ap.parse_args()
    # The preset the router hands a replica of this model: engine defaults as [*], its [args] as its section.
    preset = tempfile.NamedTemporaryFile("w", prefix="slot-spike-", suffix=".ini", delete=False)
    preset.write(preset_ini(load_config(args.router_config).models[args.model]))
    preset.close()
    args.presets = preset.name
    args.save_dir = os.path.join(args.save_dir, "")
    lengths = [int(x) for x in args.lengths.split(",")]
    os.makedirs(args.save_dir, exist_ok=True)

    server = Server(args)
    results = {"model": args.model, "load_s_first": round(server.start(), 1)}
    say(f"[spike] loaded {args.model} in {results['load_s_first']}s")
    try:
        r = httpx.post(f"{server.base}/slots/0?action=erase", json={}, timeout=30)
        results["no_model_body"] = f"HTTP {r.status_code}: {r.text[:200]}"
        say(f"[spike] slot call without model -> {results['no_model_body']}")

        toks = corpus_tokens(server, args.source, sum(lengths) + 64 * len(lengths) + 1024)
        segs, off = {}, 0
        for n in lengths:  # disjoint regions, so no length reuses another's cache
            segs[n] = (toks[off:off + n], toks[off + n:off + n + 64])
            off += n + 64

        runs = {}
        for n in lengths:
            prompt, _ = segs[n]
            server.post("/slots/0?action=erase", {})
            r, wall = server.post("/completion", {"prompt": prompt, "n_predict": 1, "cache_prompt": True, "id_slot": 0,
                                                  "return_tokens": True, "temperature": 0})
            r.raise_for_status()
            j = r.json()
            tm = j.get("timings", {})
            cold = {"prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                    "prompt_ms": round(tm.get("prompt_ms", 0)), "wall_s": round(wall, 2)}
            fn = f"spike-{args.model}-{n}.bin"
            r, wall = server.post("/slots/0?action=save", {"filename": fn})
            if r.status_code != 200:
                results["save_error"] = f"HTTP {r.status_code} {r.text[:300]}"
                say(f"[spike] save failed: {results['save_error']}")
                break
            s = r.json()
            save = {"n_saved": s.get("n_saved"), "bytes": s.get("n_written"),
                    "save_ms": round(s.get("timings", {}).get("save_ms", 0)), "wall_s": round(wall, 2)}
            t0 = time.time()
            drop_page_cache(os.path.join(args.save_dir, fn))
            save["fsync_s"] = round(time.time() - t0, 2)
            runs[n] = {"cold": cold, "save": save, "gen": j.get("tokens") or [], "file": fn}
            say(f"[spike] {n}: cold={cold} save={save}")

        results["stop_s"] = round(server.stop(), 1)
        results["load_s_restart"] = round(server.start(), 1)
        say(f"[spike] restarted, load {results['load_s_restart']}s")

        for n, run in runs.items():
            prompt, extra = segs[n]
            server.post("/slots/0?action=erase", {})
            r, wall = server.post("/slots/0?action=restore", {"filename": run["file"]})
            if r.status_code != 200:
                run["restore"] = {"error": f"HTTP {r.status_code} {r.text[:300]}"}
                say(f"[spike] {n}: restore failed: {run['restore']}")
                continue
            j = r.json()
            run["restore"] = {"n_restored": j.get("n_restored"), "bytes": j.get("n_read"),
                              "restore_ms": round(j.get("timings", {}).get("restore_ms", 0)), "wall_s": round(wall, 2)}
            # The next turn: what was saved (prompt + the generated token) + 64 new tokens, no id_slot
            r, wall = server.post("/completion", {"prompt": prompt + run["gen"] + extra, "n_predict": 1,
                                                  "cache_prompt": True, "temperature": 0})
            r.raise_for_status()
            tm = r.json().get("timings", {})
            run["next_turn"] = {"prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                                "prompt_ms": round(tm.get("prompt_ms", 0)), "wall_s": round(wall, 2)}
            say(f"[spike] {n}: restore={run['restore']} next_turn={run['next_turn']}")
        for run in runs.values():
            run.pop("gen", None)
        results["runs"] = runs
    finally:
        if server.proc and server.proc.poll() is None:
            results["stop_s_2"] = round(server.stop(), 1)
        if not args.keep_files:
            shutil.rmtree(args.save_dir, ignore_errors=True)

    out = args.out or f"slot-spike-{args.model}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    say(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
