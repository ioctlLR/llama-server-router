import asyncio
import json
import os
import signal
import sys
import time
import traceback

import uvicorn

import api
from config import ConfigError
from router import LLMRouter
from monitor import AMDGPUMonitor, GPUMonitor, StatusTimeline
from footprint import sampler as footprint_sampler
from translate.translate import TranslationService

# router.toml; the model files are read from MODELS_DIR, default models/ beside it (config.models_dir_for)
ROUTER_CONFIG_PATH  = os.environ.get("ROUTER_CONFIG_PATH",
                                     os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "configs", "router.toml"))
ROUTER_HOST         = os.environ.get("ROUTER_HOST", "0.0.0.0")
FOOTPRINT_SYSFS_ROOT = os.environ.get("FOOTPRINT_SYSFS_ROOT", str(footprint_sampler.SYSFS_ROOT))


async def _shutdown(router: LLMRouter):
    """
    Performs best-effort cleanup by stopping all child processes

    Args:
        router (LLMRouter): The router whose replicas should be stopped
    """
    print(f"[main] shutting down router (loaded: {sorted(await router.get_loaded_models())}) ...", flush=True)
    try:
        await router.stop()
    except Exception as exc:
        print(f"[main] error during router.stop(): {exc}", flush=True)
    print("[main] all instances stopped.", flush=True)


def _detach_stdio():
    """Points fds 1 and 2 at /dev/null (their reader is gone), so no later write can fail."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        os.close(devnull)
    except OSError:
        pass


class _DetachingStream:
    """
    sys.stdout or sys.stderr that outlives its reader: a failed write detaches the fds, never raises

    Ctrl-C reaches `| tee` too, and a shutdown print that raised BrokenPipeError (Python ignores
    SIGPIPE) ended the shutdown before its kills. The terminal's signal never reaches a Strata
    engine (its own session), so that left it running with the model in VRAM.
    """

    def __init__(self, stream):
        self._stream = stream

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def write(self, text):
        try:
            return self._stream.write(text)
        except OSError:
            _detach_stdio()
            return len(text)

    def flush(self):
        try:
            self._stream.flush()
        except OSError:
            _detach_stdio()


def _print_status(router: LLMRouter):
    """
    Prints the router's listening port, status, and live instance ports

    Args:
        router (LLMRouter): The router whose state should be printed
    """
    api_port = router.config.router.api_port
    print(f"[main] LLM Router listening on port {api_port}", flush=True)
    print(f"[main] status : {router.status.value}", flush=True)
    print(f"[main] instances: {router.ports()}", flush=True)


async def main():
    """
    Boots the router, monitors, and translation service, then serves the API

    Wires the shared services onto the api module, starts a 1s monitor loop,
    installs signal handlers, and runs uvicorn until shutdown
    """
    try:
        router = LLMRouter(ROUTER_CONFIG_PATH)
    except ConfigError as exc:
        print(f"[main] config error, not starting:\n{exc}", flush=True)
        sys.exit(2)
    await router.start()
    await router.init_history_db()
    _print_status(router)
    api.router = router

    # GPU + status monitoring
    try:
        try:
            gpu_monitor = GPUMonitor()
        except Exception as nvml_exc:
            print(f"[main] NVML unavailable ({nvml_exc}), trying amdgpu sysfs", flush=True)
            gpu_monitor = AMDGPUMonitor()
        api.gpu_monitor = gpu_monitor
        names = ", ".join(f"{g['index']}:{g['name']}" for g in gpu_monitor.gpus)
        print(f"[main] GPU monitor initialized ({gpu_monitor.gpu_count} GPU(s): {names})", flush=True)
    except Exception as exc:
        gpu_monitor = None
        # Full traceback so a partial NVML failure is diagnosable from the logs.
        traceback.print_exc()
        print(f"[main] GPU monitor unavailable: {exc}", flush=True)

    status_timeline = StatusTimeline()
    api.status_timeline = status_timeline

    # Footprint sampling (P3-2): one sampler, sampled every INTERVAL_S off the
    # event loop below; P3-6 serves it through router.footprint_report(), and
    # its on_sample hook folds each point into the router's VRAM correction.
    footprint = footprint_sampler.FootprintSampler(sysfs_root=FOOTPRINT_SYSFS_ROOT, on_sample=router.footprint_sample)
    router.footprint_sampler = footprint

    try:
        translation_service = TranslationService()
        api.translation_service = translation_service
        print("[main] Translation service initialized", flush=True)
    except Exception as exc:
        print(f"[main] Translation service unavailable: {exc}", flush=True)

    async def _monitor_loop():
        """Polls GPU stats and records router status every second, and samples
        the replica footprint every footprint_sampler.INTERVAL_S (off the event
        loop: sample() reads /proc and /sys)."""
        last_sample = 0.0
        while True:
            if gpu_monitor:
                await asyncio.to_thread(gpu_monitor.poll)
            status_timeline.record(router.gpu_statuses())
            if time.monotonic() - last_sample >= footprint_sampler.INTERVAL_S:
                last_sample = time.monotonic()
                # A sampler bug must not end the loop the GPU charts depend on.
                # the hook joins the engine-reported expert cache, so it is at
                # most one sample old; a failed read keeps the last one and
                # does not cost the sample
                try:
                    await router.refresh_engine_reported()
                except Exception as exc:
                    print(f"[footprint] engine-reported read failed: {exc!r}", flush=True)
                try:
                    snapshot = router.inspect()
                    await asyncio.to_thread(footprint.sample, snapshot)
                except Exception as exc:
                    print(f"[footprint] sample failed: {exc!r}", flush=True)
            await asyncio.sleep(1.0)

    asyncio.create_task(_monitor_loop())

    api_port = router.config.router.api_port
    config = uvicorn.Config(app=api.app, host=ROUTER_HOST, port=api_port, log_level="info")
    loop = asyncio.get_running_loop()
    shutdown: asyncio.Task[None] | None = None

    def _begin_shutdown():
        """Stops the models now, once, beside uvicorn's drain; the finally below awaits it."""
        nonlocal shutdown
        if shutdown is None:
            print("\n[main] received shutdown signal, stopping models first", flush=True)
            shutdown = asyncio.create_task(_shutdown(router))

    class _Server(uvicorn.Server):
        # uvicorn installs its own SIGINT/SIGTERM handler while serve() runs and drains
        # in-flight requests before returning, which waits out a whole generation (or an
        # agent's run). Stopping the router at the signal instead frees the models first,
        # and its cancelled forwards end those streams, so the drain finishes at once.
        def handle_exit(self, sig, frame):
            super().handle_exit(sig, frame)
            loop.call_soon_threadsafe(_begin_shutdown) # a signal handler, between bytecodes: schedule, don't run

    server = _Server(config)

    def _signal_handler():
        """A signal outside serve(), or uvicorn's re-raise after it: the same one shutdown."""
        server.should_exit = True
        _begin_shutdown()

    # uvicorn re-raises the signal after serve() returns, which lands here. Stopping
    # the loop from this handler would exit 1 under asyncio.run, so it only joins the
    # one shutdown task the finally awaits.
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_handler)

    # SIGHUP means what the router was started under. From a terminal (stdin a tty: /opt runs
    # `./run.sh` in a terminal tab) it is the hangup of closing that terminal, which also kills
    # the replicas in the job's process group: the router shuts down like SIGTERM. Under a supervisor (systemd: stdin is /dev/null) it is ExecReload=/bin/kill -HUP $MAINPID:
    # the config reloads. uvicorn captures only SIGINT/SIGTERM (HANDLED_SIGNALS), so it is ours.
    hangup = sys.stdin is not None and sys.stdin.isatty()
    print(f"[main] SIGHUP {'shuts down (stdin is a terminal: a hangup)' if hangup else 'reloads the config (stdin is not a terminal)'}",
          flush=True)
    reloads: set[asyncio.Task[None]] = set() # held until done, so a running reload is not garbage-collected

    async def _reload_from_signal():
        """SIGHUP: the reload POST /router/reload runs; with no caller to answer, the outcome is logged."""
        try:
            print(f"[main] reload: {json.dumps(api.reload_body(await router.reload()))}", flush=True)
        except Exception as exc:
            print(f"[main] reload refused, running config unchanged:\n{exc}", flush=True)

    def _sighup():
        if hangup:
            _signal_handler()
            return
        if shutdown is not None:
            print("[main] SIGHUP while shutting down, not reloading", flush=True)
            return
        task = asyncio.create_task(_reload_from_signal())
        reloads.add(task)
        task.add_done_callback(reloads.discard)

    loop.add_signal_handler(signal.SIGHUP, _sighup)

    try:
        await server.serve()
    except Exception as exc:
        print(f"[main] uvicorn exited with error: {exc}", flush=True)
    finally:
        if shutdown is not None:
            await shutdown
        # Anything still tracked gets stopped, whatever the lifecycle status says (and a
        # request that slipped in before uvicorn closed its listener restarts the router).
        if router.has_children() or router.status.value not in ("inactive", "error"):
            await _shutdown(router)


if __name__ == "__main__":
    if sys.stdout is not None:
        sys.stdout = _DetachingStream(sys.stdout)
    if sys.stderr is not None:
        sys.stderr = _DetachingStream(sys.stderr)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
