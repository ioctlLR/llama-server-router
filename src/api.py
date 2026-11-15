import asyncio
import html
import json
from pathlib import Path
from typing import Any, TypedDict, cast

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, Response, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Match
import auth
from config import DEFAULT_UI_TITLE, ConfigError, RestartRequired
from router import LLMRouter, Envelope, HistoryRow, ReloadResult
from scheduler import GpuReleased, ModelLeased, RouterStopping, UnknownModel
import leases
from monitor import GPUMonitor, StatusTimeline, GpuSnapshot
from translate.translate import TranslationService
import ollama_compat
import openai_spec
import request_defaults
import routes
from engine_stats import PROMETHEUS_CONTENT_TYPE

app = FastAPI()

# Shared web UI assets, mounted before the catch-all so /webui/* is served locally.
app.mount("/webui", StaticFiles(directory=Path(__file__).parent / "webui"), name="webui")
# Dashboard page assets (its own CSS/JS), same reason.
app.mount("/dash/assets", StaticFiles(directory=Path(__file__).parent / "dash" / "assets"), name="dash-assets")
# The chat page's assets (borrowed from Strata's web app, see src/chat/assets/NOTICE.md), same reason.
app.mount("/chat/assets", StaticFiles(directory=Path(__file__).parent / "chat" / "assets"), name="chat-assets")
router: LLMRouter | None = None
gpu_monitor: GPUMonitor | None = None  # set by main.py
status_timeline: StatusTimeline | None = None  # set by main.py
translation_service: TranslationService | None = None  # set by main.py


class ModelActionRequest(TypedDict, total=False):
    """Body of the /models/load and /models/unload endpoints."""
    model: str
    force: bool # revoke the leases in the way instead of answering 409 model_leased


class TranslateRequest(TypedDict, total=False):
    """Body of the /router/translate endpoint."""
    model_id: str
    source_id: str
    target_id: str
    text: str
    additionals: str
    stream: bool


class ProxyBody(TypedDict, total=False):
    """The subset of a proxied JSON body the catch-all inspects."""
    model: str
    stream: bool


# A dead connection is only noticed when something looks, so queued requests get polled
DISCONNECT_POLL_INTERVAL = 0.5

LEASE_HEADER = "x-router-lease"


class LeaseHeaderRenewal:
    """
    Any request carrying X-Router-Lease: <id> renews that lease, and keeps it alive until its reply ends

    The lease cannot expire while a request of its own is in flight (a stream
    longer than the TTL included); its TTL counts again from the reply's end.
    Pure ASGI, so a streamed reply passes through untouched and the
    disconnect watcher still sees the client go. An unknown id is ignored.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        lease_id = None
        if scope["type"] == "http":
            for key, value in scope.get("headers", ()):
                if key == LEASE_HEADER.encode():
                    lease_id = value.decode("latin-1").strip()
        r = router
        counted = r.lease_request_started(lease_id) if lease_id and r is not None else False
        try:
            await self.app(scope, receive, send)
        finally:
            if lease_id and r is not None:
                r.lease_request_ended(lease_id, counted)


app.add_middleware(LeaseHeaderRenewal)


# P2.8-3: what each route (by its path template, a mount by its prefix) needs once a keys file is
# configured. Open: health and the web UIs' static pages and assets, which carry no data (the UIs'
# own API calls want a key, which the reverse proxy in front of them adds). Admin: the routes that
# change what runs. Every registered route must be listed (tests/unit/test_route_auth.py).
ROUTE_AUTH: dict[str, auth.RouteAuth] = {
    "/": auth.OPEN, "/dash": auth.OPEN, "/chat": auth.OPEN, "/translate": auth.OPEN,
    "/webui": auth.OPEN, "/dash/assets": auth.OPEN, "/chat/assets": auth.OPEN,
    "/health": auth.OPEN, "/v1/health": auth.OPEN,
    "/router/start": auth.ADMIN, "/router/stop": auth.ADMIN, "/router/restart": auth.ADMIN,
    "/router/release": auth.ADMIN, "/router/reclaim": auth.ADMIN,
    "/router/reload": auth.ADMIN, "/router/reset_history": auth.ADMIN,
    "/models/load": auth.ADMIN, "/models/unload": auth.ADMIN,
    "/router": auth.CLIENT, "/router/models": auth.CLIENT, "/router/gpu": auth.CLIENT,
    "/router/status_timeline": auth.CLIENT, "/router/history": auth.CLIENT, "/router/loads": auth.CLIENT,
    "/router/unloads": auth.CLIENT,
    "/router/leases": auth.CLIENT, "/router/leases/{lease_id}": auth.CLIENT,
    "/router/leases/{lease_id}/renew": auth.CLIENT,
    "/router/languages": auth.CLIENT, "/router/translate": auth.CLIENT,
    "/status": auth.CLIENT, "/metrics": auth.CLIENT, "/router/footprint": auth.CLIENT,
    "/v1/models": auth.CLIENT, "/v1/models/{model_id}": auth.CLIENT, "/props": auth.CLIENT,
    "/api/version": auth.CLIENT, "/api/tags": auth.CLIENT, "/api/show": auth.CLIENT,
    "/openapi.json": auth.CLIENT, "/docs": auth.CLIENT, "/docs/oauth2-redirect": auth.CLIENT,
    "/redoc": auth.CLIENT, # FastAPI's own
    "/{full_path:path}": auth.CLIENT, # the route table's inference paths, and its 404s
}


def route_auth(scope: dict[str, Any]) -> auth.RouteAuth:
    """
    The need of the route a request will reach, matched the way Starlette routes it

    The first full match wins, else the first partial one (a known path with the
    wrong method, which answers 405); the catch-all matches everything else.
    """
    partial = None
    for route in app.router.routes:
        match, _ = route.matches(scope)
        if match is Match.FULL:
            return ROUTE_AUTH[route.path]
        if match is Match.PARTIAL and partial is None:
            partial = route
    return ROUTE_AUTH[partial.path] if partial is not None else auth.CLIENT


def _api_keys():
    """The keys the current config holds, read per request so a reload applies at once; None = no auth."""
    r = router
    return r.config.api_keys if r is not None else None


# Added last, so it runs first: an unauthenticated request does not even renew a lease.
app.add_middleware(auth.ApiKeyAuth, keys=_api_keys, classify=route_auth)


def _key_name(request: Request) -> str | None:
    """The name of the key the request presented (auth.ApiKeyAuth), None with no keys file."""
    return getattr(request.state, auth.STATE_KEY_NAME, None)


def _gpu_released(e: GpuReleased, *, success_field: bool = False) -> JSONResponse:
    """Every 503 gpu_released: the GPUs are out for outside use until POST /router/reclaim"""
    body: dict[str, Any] = {"error": {"message": str(e), "type": "server_error", "code": "gpu_released"}}
    if success_field:
        body["success"] = False
    return JSONResponse(status_code=503, content=body)


def _model_leased(message: str, conflicts: list[dict], *, success_field: bool = False) -> JSONResponse:
    """
    Every 409 model_leased: OpenAI's error shape plus the lease contract's conflicts list

    409, not 429 or 503, which the SDKs retry. success_field keeps the
    /models/load and /models/unload replies' "success": false beside it.
    """
    body: dict[str, Any] = {"error": {"message": message, "type": "invalid_request_error", "param": "model",
                                      "code": "model_leased", "conflicts": conflicts}}
    if success_field:
        body["success"] = False
    return JSONResponse(status_code=409, content=body)


def _sse_error(exc: Exception) -> bytes:
    """A failure after a stream's headers went out: a final SSE error event, not a silent close."""
    return f"data: {json.dumps({'error': {'message': str(exc), 'code': 'upstream_error'}})}\n\n".encode()


class ClientGone(Exception):
    """Raised when the requesting client disconnects before its reply is ready."""


async def _wait_disconnect(request: Request):
    """
    Returns once the client's connection has gone away

    Args:
        request (Request): The incoming request to watch
    """
    while not await request.is_disconnected():
        await asyncio.sleep(DISCONNECT_POLL_INTERVAL)


async def _resolve_or_drop(request: Request, future, r: LLMRouter):
    """
    Waits for the router's reply, dropping the request if the client hangs up first

    A closed connection carries no way to resume and cannot be told apart from an
    explicit cancel, so it ends the request rather than leaving a replica
    generating for nobody.

    Args:
        request (Request)       : The incoming request to watch
        future (asyncio.Future) : The future add_request returned
        r (LLMRouter)           : The router to cancel through

    Returns:
        The forwarding result, once the router produces one

    Raises:
        ClientGone: If the connection closes before the reply is ready
    """
    watcher = asyncio.ensure_future(_wait_disconnect(request))
    try:
        done, _ = await asyncio.wait({future, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if future in done:
            return future.result()
        r.cancel_request(future)
        raise ClientGone()
    finally:
        watcher.cancel()


def get_router() -> LLMRouter:
    """
    Returns the initialized router or raises if it is not ready yet

    Returns:
        The active LLMRouter instance

    Raises:
        HTTPException: 503 if the router has not been initialized
    """
    if router is None:
        raise HTTPException(status_code=503, detail="Router not initialized")
    return router

# Custom endpoints for the router

@app.get("/")
async def root():
    """Lands on the dashboard instead of falling into the proxy catch-all."""
    return RedirectResponse(url="/dash")

@app.get("/router")
async def router_status():
    """
    Returns the current router status and the ports of all live subprocesses
    """
    r = get_router()
    snapshot = r.model_snapshot() # models (per resident or leased model) and lease_queue, P2.7
    return {
        "status": r.overall_status().value,
        "gpu_status": {str(g): s for g, s in r.gpu_statuses().items()},
        "ports": r.ports(),
        "instances": {str(p): m for p, m in sorted(r.instances().items())},
        "num_gpus": r.num_gpus,
        "max_models_per_gpu": r.MAX_MODELS_PER_GPU,
        "eviction_policy": r.EVICTION_POLICY,
        "model_gpus": r.model_gpus,
        "gpu_released": r.gpu_released,
        "models": snapshot["models"],
        "lease_queue": snapshot["lease_queue"],
    }

@app.post("/router/start")
async def router_start():
    """Starts the router if it is inactive or errored."""
    r = get_router()
    if not r.status.value in ["inactive", "error"]:
        return {"success": True, "status": r.status.value}
    await r.start()
    return {"success": True, "status": r.status.value}

@app.post("/router/stop")
async def router_stop():
    """Stops the router unless it is already inactive or errored."""
    r = get_router()
    if r.status.value in ["inactive", "error"]:
        return {"success": True, "status": r.status.value}
    await r.stop()
    return {"success": True, "status": r.status.value}

@app.post("/router/restart")
async def router_restart():
    """Restarts the router by stopping and starting again."""
    r = get_router()
    await r.restart()
    return {"success": True, "status": r.status.value}

@app.post("/router/release")
async def router_release():
    """Outside GPU use: unloads every model and refuses loads and leases (503 gpu_released) until /router/reclaim"""
    if not await get_router().release_gpus():
        return JSONResponse(status_code=500, content={"success": False, "gpu_released": True, "error": {
            "message": "released, but a replica did not exit: check the GPU before using it", "code": "release_incomplete"}})
    return {"success": True, "gpu_released": True}

@app.post("/router/reclaim")
async def router_reclaim():
    """Ends outside GPU use: the next request loads its model again"""
    get_router().reclaim_gpus()
    return {"success": True, "gpu_released": False}

def reload_body(result: ReloadResult) -> dict:
    """A reload's outcome as the /router/reload reply (and the SIGHUP log line)"""
    diff = result.diff
    body = {
        "success": not result.rolled_back,
        "affected": sorted(diff.affected),
        "removed": sorted(diff.removed),
        "added": sorted(diff.added),
        "openai_only": sorted(diff.openai_only),
        "unloaded": list(result.unloaded),
        "reloaded": list(result.reloaded),
        "failed": result.failed,
        "rolled_back": result.rolled_back,
        "leased": result.leased, # P2.7: models a live lease kept from coming back (no rollback for those)
    }
    if result.rolled_back:
        # The previous config is back; restored / rollback_failed say whether its models came back on it.
        body["error"] = {"message": f"{', '.join(sorted(result.failed))} failed to load on the new config; "
                                    "the previous config was restored", "code": "reload_failed"}
        body["restored"] = list(result.restored)
        body["rollback_failed"] = result.rollback_failed
    return body

@app.post("/router/reload")
async def router_reload():
    """
    Re-reads router.toml and every model file and applies them

    The models whose spawn changed are unloaded (waiting out their in-flight
    requests) and, if still configured and they were loaded, loaded again;
    the rest stay loaded, and an [openai]-only edit unloads nothing. SIGHUP
    runs the same reload.

    Returns:
        200 with what changed, unloaded and reloaded; 422 reload_failed when a
        reloaded model failed to come back, with its worker's reason, after
        rolling back to the previous config (restored / rollback_failed say how
        that went); 400 with the loader's message for an invalid file and 409 for
        a restart-only [router] key; 503 while stopping. Every refusal leaves the
        running config as it was.
    """
    r = get_router()
    try:
        result = await r.reload()
    except RestartRequired as e:
        return JSONResponse(status_code=409, content={"success": False, "error": {"message": str(e), "code": "restart_required"}})
    except ConfigError as e:
        return JSONResponse(status_code=400, content={"success": False, "error": {"message": str(e), "code": "invalid_config"}})
    except RouterStopping as e:
        return JSONResponse(status_code=503, content={"success": False, "error": {"message": str(e), "code": "router_stopping"}})
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": {"message": str(e), "code": "reload_error"}})
    if result.rolled_back:
        return JSONResponse(status_code=422, content=reload_body(result))
    return reload_body(result)

# overwrites /model/load /model/unload
@app.post("/models/unload")
async def router_unload(body: ModelActionRequest, request: Request):
    """
    Unloads a model by killing all of its replica processes

    Args:
        body (dict): Request body expected to contain {"model": "<model_id>"}

    Raises:
        HTTPException: 422 if "model" is missing, 404 if the model is unknown

    Returns 409 model_leased (with the leases) for a leased model unless the
    body sets "force": true, which revokes them.
    """
    r = get_router()
    model_id = body.get("model")
    if not model_id:
        raise HTTPException(status_code=422, detail="Missing 'model' field")
    if not(model_id in r.config.models):
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    try:
        await r.unload_model(model_id, force=bool(body.get("force", False)), key=_key_name(request))
    except ModelLeased as e:
        return _model_leased(str(e), e.conflicts, success_field=True)
    return {"success": True}

@app.post("/models/load")
async def router_load(body: ModelActionRequest, request: Request):
    """
    Loads a model, spawning its replica processes and evicting as needed

    Args:
        body (dict): Request body expected to contain {"model": "<model_id>"}

    Raises:
        HTTPException: 422 if "model" is missing, 404 if the model is unknown

    Returns a 502 with the failure reason (e.g. worker CUDA OOM) instead of a
    bare 500 when the load fails, so the dashboard can surface why, and a 409
    model_leased (with the leases) when it would evict a leased model, unless
    the body sets "force": true, which revokes them.
    """
    r = get_router()
    model_id = body.get("model")
    if not model_id:
        raise HTTPException(status_code=422, detail="Missing 'model' field")
    if not(model_id in r.config.models):
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    try:
        result = await r.load_model(model_id, force=bool(body.get("force", False)), key=_key_name(request))
    except ModelLeased as e:
        return _model_leased(str(e), e.conflicts, success_field=True)
    except GpuReleased as e:
        return _gpu_released(e, success_field=True)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"success": False, "error": {"message": str(e), "code": "load_failed"}},
        )
    return {"success": result}


# Model leases (P2.7): the contract is external-subagents' docs/router-lease-api.md

def _lease_not_found(lease_id: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": {
        "message": "No such lease (it was released, ended long ago, or the router restarted)",
        "type": "invalid_request_error", "param": "id", "code": "lease_not_found"}})


def _bad_lease_request(message: str, param: str) -> JSONResponse:
    return JSONResponse(status_code=422, content={"error": {
        "message": message, "type": "invalid_request_error", "param": param, "code": "invalid_lease_request"}})


@app.post("/router/leases")
async def lease_acquire(request: Request):
    """
    Takes a lease on a model: {model, holder, ttl_s (default 120), queue (default false), load (default false)}

    Returns:
        200 {lease} granted (model_state ready / loading / unloaded); 202
        {lease} queued (queue: true), with position and ahead; 409
        model_leased with the conflicts; 404 model_not_found; 422 for a bad body
    """
    r = get_router()
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        body = None
    if not isinstance(body, dict):
        return _bad_lease_request("The body must be a JSON object", "body")
    model, holder = body.get("model"), body.get("holder")
    if not isinstance(model, str) or not model:
        return _bad_lease_request("Missing 'model'", "model")
    if model not in r.config.models:
        return _model_not_found(model)
    if not isinstance(holder, str) or not holder.strip():
        return _bad_lease_request("Missing 'holder' (who holds the lease, shown to everyone it blocks)", "holder")
    ttl_s = body.get("ttl_s", leases.DEFAULT_TTL_S)
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) \
            or not leases.MIN_TTL_S <= ttl_s <= leases.MAX_TTL_S:
        return _bad_lease_request(f"'ttl_s' must be a number of seconds from {leases.MIN_TTL_S:g} "
                                  f"to {leases.MAX_TTL_S:g}", "ttl_s")
    for flag in ("queue", "load"):
        if not isinstance(body.get(flag, False), bool):
            return _bad_lease_request(f"'{flag}' must be true or false", flag)
    try:
        outcome = await r.acquire_lease(model, holder.strip(), float(ttl_s),
                                        queue=body.get("queue", False), load=body.get("load", False),
                                        key=_key_name(request))
    except UnknownModel:
        return _model_not_found(model)
    except RouterStopping as e:
        return JSONResponse(status_code=503, content={"error": {"message": str(e), "code": "router_stopping"}})
    except GpuReleased as e:
        return _gpu_released(e)
    if outcome.lease is None:
        holders = ", ".join(sorted({f"{c['holder']} ({c['model']})" for c in outcome.conflicts}))
        return _model_leased(f"A lease on {model} conflicts with {holders}", outcome.conflicts)
    view = r.lease_view(outcome.lease)
    return JSONResponse(status_code=202 if view["state"] == "queued" else 200, content={"lease": view})


@app.get("/router/leases")
async def lease_list():
    """Every lease the router knows: holder, model, state, age_s, idle_s, expires_at; ids redacted."""
    return {"leases": get_router().lease_listing()}


@app.get("/router/leases/{lease_id}")
async def lease_get(lease_id: str, request: Request, wait: float = 0.0):
    """
    The lease's state, and a long-poll with ?wait=<s>: returns as soon as the state changes, else after wait

    A poll renews the lease while it is open (a queued lease that is neither
    polled nor renewed within its TTL is dropped); one whose client hangs up
    ends there and renews nothing more. wait is capped at leases.MAX_WAIT_S.
    404 for an unknown id.
    """
    r = get_router()
    poll = asyncio.ensure_future(r.wait_lease(lease_id, min(max(wait, 0.0), leases.MAX_WAIT_S)))
    watcher = asyncio.ensure_future(_wait_disconnect(request))
    try:
        await asyncio.wait({poll, watcher}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        watcher.cancel()
        answered = poll.done()
        if not answered:
            poll.cancel() # the client left (or this handler was cancelled): no renew after it
    if not answered:
        return Response(status_code=499)
    lease = poll.result()
    if lease is None:
        return _lease_not_found(lease_id)
    return {"lease": r.lease_view(lease)}


@app.post("/router/leases/{lease_id}/renew")
async def lease_renew(lease_id: str):
    """Extends a live lease by its TTL; returns it with wanted_by, the queued leases it holds back. 404 if unknown."""
    r = get_router()
    lease = r.renew_lease(lease_id)
    if lease is None:
        return _lease_not_found(lease_id)
    return {"lease": r.lease_view(lease), "wanted_by": r.wanted_by(lease)}


@app.delete("/router/leases/{lease_id}")
async def lease_release(lease_id: str):
    """Releases the lease and forgets its id; 404 for an unknown id (the client ignores it)."""
    r = get_router()
    lease = r.release_lease(lease_id)
    if lease is None:
        return _lease_not_found(lease_id)
    return {"lease": r.lease_view(lease)}


# History endpoints

@app.get("/router/history")
async def router_history(
    model: str | None = None,
    limit: int = 10000,
    since: float | None = None,
    until: float | None = None,
) -> list[HistoryRow]:
    """
    Returns request history rows within a time window, optionally filtered by model

    Args:
        model (str | None)  : The model to filter by, or None for all models
        limit (int)         : Max rows to return, clamped to [0, 100000]; 0 means everything
        since (float | None): Only rows with request_time >= this unix ts, if set
        until (float | None): Only rows with request_time <= this unix ts, if set

    Returns:
        The list of history rows, most recent first
    """
    r = get_router()
    limit = max(0, min(limit, 100000))
    return await r.get_history(model, limit, since, until)

@app.post("/router/reset_history")
async def router_reset_history():
    """Clears all request history."""
    r = get_router()
    await r.reset_history()
    return {"success": True}

# Load-event endpoints

@app.get("/router/loads")
async def router_loads(
    model: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """
    Returns load-event rows (one per load the scheduler performed), newest first

    Args:
        model (str | None)  : The model to filter by, or None/"" for all models
        limit (int)         : Max rows to return, clamped to [0, 100000]; 0 means everything

    Returns:
        The list of load rows, most recent first
    """
    r = get_router()
    limit = max(0, min(limit, 100000))
    return await r.get_loads(model or "", limit)

@app.get("/router/unloads")
async def router_unloads(
    model: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """
    Returns unload-event rows (one per model whose replicas the scheduler killed), newest first

    Args:
        model (str | None)  : The model to filter by, or None/"" for all models
        limit (int)         : Max rows to return, clamped to [0, 100000]; 0 means everything

    Returns:
        The list of unload rows, most recent first
    """
    r = get_router()
    limit = max(0, min(limit, 100000))
    return await r.get_unloads(model or "", limit)

# The web UIs' pages

TITLE_PLACEHOLDER = "__ROUTER_TITLE__"

def page_response(page: str, missing: str) -> HTMLResponse:
    """
    One UI's index.html with [router] ui_title in place of TITLE_PLACEHOLDER

    Read per request, so a reload renames the pages.

    Raises:
        HTTPException: 404 if the page's HTML is missing
    """
    html_path = Path(__file__).parent / page / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=missing)
    title = router.config.router.ui_title if router is not None else DEFAULT_UI_TITLE
    return HTMLResponse(html_path.read_text().replace(TITLE_PLACEHOLDER, html.escape(title)))

# Dashboard

@app.get("/dash")
async def dashboard():
    """
    Serves the dashboard single-page app

    Raises:
        HTTPException: 404 if the dashboard HTML is missing
    """
    return page_response("dash", "Dashboard not found")

# Chat (the router's own chat UI)

@app.get("/chat")
async def chat_page():
    """
    Serves the chat single-page app

    The router's own chat (P2.8-1, borrowed from Strata's web app): any
    configured model, streamed through POST /v1/chat/completions, so it goes
    through the queue and the leases like any client and works the same on
    both engines.

    Raises:
        HTTPException: 404 if the chat HTML is missing
    """
    return page_response("chat", "Chat app not found")

# The router's own read endpoints (P2.8-1): the engines' /status, /metrics and /slots are not served

@app.get("/status")
async def status(stats: bool = True):
    """
    The router-wide view: per GPU status, per model state and load, the queues, each ready replica's live stats

    Replaces the engines' own read endpoints, which the route table does not
    serve. The stats are read from ready replicas only, with the router's key,
    off the queue and the GPU locks, so polling this never loads a model or
    holds up a swap. ?stats=0 leaves the replicas out ("replicas": null), for a
    poller that only wants the models' states (the chat page).
    """
    return await get_router().status_report(stats=stats)

@app.get("/metrics")
async def metrics():
    """Prometheus text: the router's llama_router_* metrics, then its ready replicas' own, labelled with model and port."""
    return Response(content=await get_router().metrics_text(), media_type=PROMETHEUS_CONTENT_TYPE)

@app.get("/router/footprint")
async def footprint():
    """
    The footprint, served (P3-6): per configured model, the projected estimate
    (footprint.estimate, read per request, GGUF headers cached by file version),
    the sampler's measured window (vram/host/mapped, last/p95/max in MiB), the
    measured-vs-projected VRAM correction, and for Strata models the engine's
    own report; plus the unattributed device memory and each device's used/total.
    """
    return await get_router().footprint_report()

@app.get("/router/models")
async def router_models():
    """
    Returns all configured models with their current load status

    Synthesized from router state since ports are per-model now

    Returns:
        An OpenAI-style list with each model's status, gpus, and live ports
    """
    r = get_router()
    loaded = await r.get_loaded_models()
    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "status": {"value": "loaded" if mid in loaded else "unloaded"},
                "gpus": r.model_gpus.get(mid, [0]),
                "ports": r.model_ports(mid),
                # [openai] param_tags (e.g. ["80B", "A3B"]) for ids that carry no size
                "param_tags": (r.models_config.get(mid) or {}).get("param_tags") or [],
            }
            for mid in r.config.models
        ],
    }

@app.get("/v1/models", response_model=openai_spec.ListModelsResponse)
async def v1_models():
    """
    Returns an OpenAI-compatible model listing with per-request context windows

    One row per configured model, loaded or not, built from its model file and
    its weights' GGUF headers (llama.cpp's meta, the input modalities); no
    process is asked.

    Returns:
        An OpenAI-style {"object": "list", "data": [...]} dict with per-request
        context windows and reasoning_effort capabilities, validated against
        openai_spec.ListModelsResponse (specs/openai-models.yaml)
    """
    report = await get_router().models_report()
    if get_router().STRICT_OPENAI_MODELS:
        report = openai_spec.project_public(report)
    return report

@app.get("/v1/models/{model_id}", response_model=openai_spec.OpenAIModel)
async def v1_model(model_id: str):
    """
    Returns one OpenAI-style model row by id

    Serves the same models_report() row as the listing, so the two agree field
    for field. Registered before the catch-all proxy, which would otherwise
    forward this GET to a replica.

    Args:
        model_id (str): The model id to look up

    Returns:
        The row, or an OpenAI-style 404 error body when the id is unknown
    """
    r = get_router()
    report = await r.models_report()
    row = next((d for d in report.get("data", []) if isinstance(d, dict) and d.get("id") == model_id), None)
    if row is None:
        return JSONResponse(status_code=404, content=openai_spec.model_not_found(model_id))
    if r.STRICT_OPENAI_MODELS:
        row = {key: value for key, value in row.items() if key in openai_spec.PUBLIC_MODEL_FIELDS}
    return row

# Ollama-compatible discovery endpoints, synthesized from router state (no replica, no GPU lock)

@app.get("/api/version")
async def ollama_version():
    """Returns an Ollama-style version, the liveness probe many agents send first."""
    return ollama_compat.version_report()

@app.get("/api/tags")
async def ollama_tags():
    """Returns the configured models as Ollama's local model listing."""
    r = get_router()
    return ollama_compat.tags_report(list(r.config.models), r.models_config, r.started_at)

@app.post("/api/show")
async def ollama_show(request: Request):
    """
    Returns Ollama's per-model details: context length and capabilities

    Accepts {"model": id} or the older {"name": id}. The context length comes
    from the same models_report() row /v1/models serves, so the two agree.

    Returns:
        The show object, or the catch-all's model_not_found 404
    """
    r = get_router()
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        body = None
    model_id = None
    if isinstance(body, dict):
        model_id = body.get("model") or body.get("name")
    if not isinstance(model_id, str) or model_id not in r.config.models:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"The model `{model_id}` does not exist",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            }
        )
    report = await r.models_report()
    row = next((d for d in report.get("data", []) if isinstance(d, dict) and d.get("id") == model_id), None)
    return ollama_compat.show_report(model_id, r.models_config, row)

@app.get("/router/gpu")
async def router_gpu():
    """Returns per-GPU utilization and VRAM history for every detected GPU."""
    if gpu_monitor is None:
        empty: list[GpuSnapshot] = []
        return {"error": "GPU monitor not available", "gpus": empty}
    return {"gpus": gpu_monitor.snapshot(), "cpu": gpu_monitor.cpu_snapshot()}

@app.get("/router/status_timeline")
async def router_status_timeline():
    """Returns the per-GPU router status change timeline ({gpu: [[ts, status], ...]})."""
    if status_timeline is None:
        empty: dict[str, list[tuple[float, str]]] = {}
        return {"entries": empty}
    return {"entries": {str(g): lane for g, lane in status_timeline.entries.items()}}

# Translation

@app.get("/translate")
async def translate_page():
    """
    Serves the translation single-page app

    Raises:
        HTTPException: 404 if the translate HTML is missing
    """
    return page_response("translate", "Translate app not found")

@app.get("/router/languages")
async def router_languages(lang: str | None = None):
    """
    Returns the language list, optionally filtered by language name

    Args:
        lang (str | None): The language name to match, or None for all

    Raises:
        HTTPException: 503 if the translation service is unavailable
    """
    if translation_service is None:
        raise HTTPException(status_code=503, detail="Translation service not available")
    return translation_service.get_languages(lang)

@app.post("/router/translate")
async def router_translate(request: Request):
    """
    Translates text with a model routed through the request queue

    Validates the model and languages, builds cache-friendly messages, enqueues
    the request, and streams or returns the result

    Args:
        request (Request): JSON body with model_id, source_id, target_id, text, additionals?, stream?

    Raises:
        HTTPException: 503 if translation is unavailable, 422 on bad fields, 404 on unknown model
    """
    r = get_router()
    if translation_service is None:
        raise HTTPException(status_code=503, detail="Translation service not available")

    body = cast(TranslateRequest, await request.json())
    model_id = body.get("model_id")
    source_id = body.get("source_id")
    target_id = body.get("target_id")
    text = body.get("text")
    additionals = body.get("additionals", "")
    is_streaming = body.get("stream", False)

    if model_id is None or source_id is None or target_id is None or text is None:
        raise HTTPException(status_code=422, detail="Missing required fields: model_id, source_id, target_id, text")
    if model_id not in r.config.models:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    if source_id not in translation_service.lang_map:
        raise HTTPException(status_code=422, detail=f"Invalid source language: {source_id}")
    if target_id not in translation_service.lang_map:
        raise HTTPException(status_code=422, detail=f"Invalid target language: {target_id}")

    messages = translation_service.build_messages(source_id, target_id, text, additionals)

    envelope: Envelope = {
        "path": "/v1/chat/completions",
        "method": "POST",
        "body": json.dumps({
            "model": model_id,
            "messages": messages,
            "cache_prompt": True,
            "stream": is_streaming,
            "chat_template_kwargs": {"enable_thinking": False}, # disable thinking for translation for speed
            "reasoning_format": "none",
        }),
        "headers": {"Content-Type": "application/json"},
        "model": model_id,
        "is_streaming": is_streaming,
    }
    if (key := _key_name(request)) is not None:
        envelope["key"] = key

    future = await r.add_request(envelope)
    try:
        result = await _resolve_or_drop(request, future, r)
    except ClientGone:
        return Response(status_code=499)
    except ModelLeased as e:
        return _model_leased(str(e), e.conflicts)
    except GpuReleased as e:
        return _gpu_released(e)

    if is_streaming:
        queue = cast("asyncio.Queue[bytes | Exception | None]", result)
        async def stream_chunks():
            """Drains the router's queue, cancelling the forward if the client leaves."""
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if isinstance(chunk, Exception):
                        yield _sse_error(chunk)
                        break
                    yield chunk
            finally:
                r.cancel_request(future)
        return StreamingResponse(stream_chunks(), media_type="text/event-stream")
    else:
        response = cast(httpx.Response, result)
        return JSONResponse(content=response.json(), status_code=response.status_code)

# llama.cpp's own discovery routes, answered by the router (no replica, nothing loads)

@app.get("/health")
@app.get("/v1/health")
async def health():
    """llama-server's liveness probe, for the router: 200 {"status": "ok"} unless it is inactive or down."""
    if get_router().status.value in ["inactive", "error"]:
        return JSONResponse(status_code=503, content={"status": "error",
                                                      "error": {"message": "The server is currently inactive or down.",
                                                                "code": "service_unavailable"}})
    return {"status": "ok"}

@app.get("/props")
async def props(model: str | None = None):
    """
    llama.cpp's GET /props: one model's properties with ?model=X, else the router's

    With ?model=X it is built from X's files like its /v1/models row, so a
    probe for a model's n_ctx (Hermes, Zed) never loads it. Without one it is
    what llama-server answers in router mode (role "router", the stub keys its
    web UI reads), plus the configured ids: /props describes one model, and
    which one is the client's to name.

    Args:
        model (str | None): The model id from the query

    Returns:
        The props object, or the catch-all's model_not_found 404 for an unknown id
    """
    r = get_router()
    if model is None:
        return {
            "role": "router",
            "models_autoload": True, # a request naming a model loads it
            "model_alias": "llama-server",
            "model_path": "none",
            "default_generation_settings": {"params": {}, "n_ctx": 0},
            "models": list(r.config.models),
            "message": "GET /props?model=<id> describes one model; GET /v1/models lists them",
        }
    if model not in r.config.models:
        return _model_not_found(model)
    return await r.model_props(model)

# serves the engine endpoints in routes.INFERENCE, 404 for the rest

def _model_not_found(model: str | None) -> JSONResponse:
    """OpenAI's 404 for a model the config does not have"""
    return JSONResponse(
        status_code=404,
        content={
            "error": {
                "message": f"The model `{model}` does not exist",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found"
            }
        }
    )

def _invalid_request(status: int, message: str, code: str | None, param: str | None = None) -> JSONResponse:
    """OpenAI's error shape for a request the router refuses before queuing it"""
    return JSONResponse(status_code=status, content={
        "error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}})

@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy(full_path: str, request: Request):
    """
    Serves the engine endpoints routes.INFERENCE lists, through the scheduler

    Anything else is OpenAI's 404 for an unknown URL, answered before the
    scheduler sees it, so it loads nothing. A listed request must name a
    configured model whose engine serves the path (400 otherwise, still before
    any load). It is wrapped into an envelope, streaming detected from the
    body's "stream" field, and streamed back with SSE or passed through as JSON.

    Args:
        full_path (str)     : The path segment captured by the catch-all route
        request (Request)   : The incoming request to forward

    Returns:
        A streaming, JSON, or raw response mirroring the upstream reply
    """
    path = f"/{full_path}"
    if request.method != "POST" or path not in routes.INFERENCE:
        return _invalid_request(404, f"Invalid URL ({request.method} {path})", "unknown_url")

    r = get_router()
    if r.status.value in ["inactive", "error"]:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": f"The server is currently inactive or down.",
                    "code": "service_unavailable"
                }
            }
        )

    raw_body = await request.body()
    query_string = request.url.query
    path_with_query = path
    if query_string:
        path_with_query += f"?{query_string}"
    envelope: Envelope = {
        "path": path_with_query,
        "method": request.method,
        "body": raw_body,
        # The lease id is the holder's bearer secret: it renewed the lease here and stops here.
        "headers": {k: v for k, v in request.headers.items() if k.lower() != LEASE_HEADER},
        "is_streaming": False,
    }
    if (key := _key_name(request)) is not None:
        envelope["key"] = key
    if (lease_id := request.headers.get(LEASE_HEADER)):
        envelope["lease"] = lease_id.strip() # the scheduler tells a lease's own demand apart (P2.9); not forwarded

    # the JSON body names the model (required) and whether to stream
    try:
        parsed_body: Any = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        parsed_body = None
    parsed = cast(ProxyBody, parsed_body if isinstance(parsed_body, dict) else {})
    requested_model = parsed.get("model")
    if not isinstance(requested_model, str) or not requested_model:
        # Never any replica: whichever model is resident would answer as if it were the one meant.
        return _invalid_request(400, "`model` is required: name a configured model in the JSON body "
                                     "(GET /v1/models lists them)", "model_required", "model")
    if requested_model not in r.config.models:
        return _model_not_found(requested_model)
    cfg = r.config.models[requested_model]
    if not routes.serves(path, cfg):
        return _invalid_request(400, f"`{requested_model}` runs on {routes.engine_type(cfg)}, which does not "
                                     f"serve POST {path}", "unsupported_endpoint", "model")
    envelope["model"] = requested_model
    envelope["is_streaming"] = bool(parsed.get("stream", False))

    # A client-chosen slot on a shared replica evicts another client's KV; llama.cpp's own
    # longest-prefix slot pick already finds a conversation's slot.
    body_out = parsed_body
    if "id_slot" in parsed:
        body_out = {k: v for k, v in parsed.items() if k != "id_slot"}
    # the model's default effort, unless the request names its own (read per request: a reload applies it)
    filled = request_defaults.fill_reasoning_effort(path, body_out, r.models_config.get(requested_model))
    if filled is not None:
        body_out = filled
    if body_out is not parsed_body:
        envelope["body"] = json.dumps(body_out).encode()
        # the client's Content-Length sized the old body; httpx sizes the new one
        envelope["headers"] = {k: v for k, v in envelope["headers"].items() if k.lower() != "content-length"}

    is_streaming = envelope.get("is_streaming", False)

    # enqueue and await result
    future = await r.add_request(envelope)
    try:
        result = await _resolve_or_drop(request, future, r)
    except ClientGone:
        # Nothing will read this reply, so the status is only for the access log
        return Response(status_code=499)
    except UnknownModel:
        # A reload removed the model while the request queued: the same answer as asking for it now.
        return _model_not_found(requested_model)
    except ModelLeased as e:
        # Its load would evict a leased model, decided when the scheduler would have planned it.
        return _model_leased(str(e), e.conflicts)
    except GpuReleased as e:
        return _gpu_released(e)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": str(e),
                    "code": "upstream_error"
                }
            }
        )

    if is_streaming:
        queue = cast("asyncio.Queue[bytes | Exception | None]", result)
        async def stream_chunks():
            """Drains the router's queue, cancelling the forward if the client leaves."""
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if isinstance(chunk, Exception):
                        yield _sse_error(chunk)
                        break
                    yield chunk
            finally:
                r.cancel_request(future)
        return StreamingResponse(stream_chunks(), media_type="text/event-stream")
    else:
        response = cast(httpx.Response, result)
        content_type = cast(str, response.headers.get("Content-Type", ""))
        safe_headers = {
            k: v for k, v in response.headers.items()
            if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")
        }
        if "application/json" in content_type:
            try:
                return JSONResponse(
                    content=response.json(),
                    status_code=response.status_code,
                    headers=safe_headers,
                )
            except Exception:
                pass

        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=content_type,
            headers=safe_headers,
        )
