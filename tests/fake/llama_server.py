"""
A fake llama-server for contract tests, serving the endpoints the router touches

Run it like llama-server: python tests/fake/llama_server.py --port N
--models-preset points at an INI whose sections name the models; unknown flags
(--metrics, --no-models-autoload, ...) are accepted and ignored.

Shapes follow what src/router.py reads, verified against it:
- GET /health        -> {"status": "ok"} (the router's readiness probe)
- GET /v1/models     -> {"object": "list", "data": [rows]} with llama.cpp meta
- GET /models        -> {"ids": [...], "data": [{"id", "status": {"value",
                        "exit_code", "failed"}}]} (the router's load poll)
- POST /models/load  -> 200, marks the model loaded (a 4xx/5xx means failure)
- POST /models/unload-> 200, marks it not loaded
- POST /v1/chat/completions -> OpenAI completion (stream and non-stream) with
                        usage + timings, 400 while the model is not loaded
- GET /props         -> llama.cpp props
- GET /metrics       -> Prometheus text
"""

import argparse
import configparser
import json
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

CREATED = 1_700_000_000  # fixed "created" stamp so tests can pin it


def parse_preset(path: str | None) -> dict[str, dict[str, Any]]:
    """
    Reads a presets INI into {model_id: {"c": int, "model": str}}

    Args:
        path (str | None)   : INI path, or None for an empty model set

    Returns:
        dict[str, dict[str, Any]]: per-model preset knobs the fake reports back
    """
    models: dict[str, dict[str, Any]] = {}
    if not path:
        return models
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False)
    parser.read(path)
    for section in parser.sections():
        models[section] = {
            "c": parser.getint(section, "c", fallback=512),
            "model": parser.get(section, "model", fallback=f"/models/{section}.gguf"),
        }
    return models


def create_app(preset_path: str | None) -> FastAPI:
    """
    Builds the FastAPI app for one fake llama-server instance

    Args:
        preset_path (str | None): INI naming the models this instance serves

    Returns:
        FastAPI: the app, with model load state kept on app.state
    """
    app = FastAPI()
    app.state.presets = parse_preset(preset_path)
    app.state.loaded: set[str] = set()

    def status_row(mid: str) -> dict[str, Any]:
        return {
            "id": mid,
            "object": "model",
            "status": {"value": "loaded" if mid in app.state.loaded else "not loaded",
                       "exit_code": None, "failed": False},
        }

    def model_row(mid: str) -> dict[str, Any]:
        preset = app.state.presets.get(mid, {"c": 512, "model": f"/models/{mid}.gguf"})
        return {
            "id": mid,
            "object": "model",
            "created": CREATED,
            "owned_by": "llama.cpp",
            "meta": {
                "n_ctx": preset["c"],
                "n_ctx_train": preset["c"],
                "n_ctx_label": str(preset["c"]),
                "size": 0,
                "size_label": "0 B",
                "n_params": 0,
                "n_params_label": "0",
                "arch": "llama",
                "ftype": "F16",
                "model": preset["model"],
                "vocab": 32000,
                "bos_token_id": 151643,
                "eos_token_id": 151645,
                "eot_token_id": 151645,
            },
            "modalities": {"input": ["text"], "output": ["text"]},
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def v1_models() -> dict[str, Any]:
        return {"object": "list", "data": [model_row(mid) for mid in app.state.presets]}

    @app.get("/models")
    async def models() -> dict[str, Any]:
        rows = [status_row(mid) for mid in app.state.presets]
        return {"ids": [row["id"] for row in rows], "data": rows}


    @app.post("/models/load")
    async def load(request: Request) -> JSONResponse:
        mid = (await request.json()).get("model")
        if mid not in app.state.presets:
            return JSONResponse(status_code=404, content={"error": f"unknown model {mid!r}"})
        app.state.loaded.add(mid)
        return JSONResponse(status_code=200, content={"id": mid, "status": "loaded"})

    @app.post("/models/unload")
    async def unload(request: Request) -> JSONResponse:
        mid = (await request.json()).get("model")
        app.state.loaded.discard(mid)
        return JSONResponse(status_code=200, content={"id": mid, "status": "not loaded"})

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        model = body.get("model", "")
        if model not in app.state.loaded:
            return JSONResponse(status_code=400,
                                content={"error": {"message": f"model {model!r} is not loaded",
                                                   "type": "model_not_loaded"}})
        prompt_n = 11
        predicted_n = 5
        usage = {"prompt_tokens": prompt_n, "completion_tokens": predicted_n,
                 "total_tokens": prompt_n + predicted_n,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        timings = {"prompt_ms": 10.0, "predicted_ms": 20.0, "predicted_per_second": 250.0,
                   "prompt_n": prompt_n, "predicted_n": predicted_n, "cache_n": 0}
        content = f"fake reply from {model}"
        ident = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        if body.get("stream"):
            def events():
                head = {"id": ident, "object": "chat.completion.chunk", "created": CREATED,
                        "model": model, "logprobs": None}
                for delta in [{"role": "assistant"}, {"content": content[:5]}, {"content": content[5:]}]:
                    chunk = dict(head, choices=[{"index": 0, "delta": delta, "logprobs": None,
                                                 "finish_reason": None}])
                    yield f"data: {json.dumps(chunk)}\n\n"
                final = dict(head, choices=[{"index": 0, "delta": {}, "logprobs": None,
                                             "finish_reason": "stop"}],
                             usage=usage, timings=timings)
                yield f"data: {json.dumps(final)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")

        return {"id": ident, "object": "chat.completion", "created": CREATED, "model": model,
                "choices": [{"index": 0, "logprobs": None, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": usage, "timings": timings}

    @app.get("/props")
    async def props() -> dict[str, Any]:
        first = next(iter(app.state.presets.values()), {"c": 512, "model": ""})
        return {"role": "chat", "capabilities": {"model": True, "projector": False},
                "model_path": first["model"], "model_alias": "fake", "webui": "",
                "model_type": "llama", "vocab_size": 32000, "n_ctx": first["c"],
                "n_ctx_train": first["c"], "n_embd": 4096, "n_layer": 32,
                "split_mode": "none", "projector_path": None, "uniform": True,
                "params": [], "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "default", "tokenizer.ggml.add_bos_token": True,
                "tokenizer.ggml.bos_token_ids": [151643],
                "tokenizer.ggml.eos_token_id": 151645, "chat_template": ""}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        text = ("# TYPE llama_metrics counter\n"
                "llama_metrics_prompt_tokens_total 11\n"
                "llama_metrics_predicted_tokens_total 5\n"
                "llama_metrics_prompt_seconds_total 0.01\n"
                "llama_metrics_predicted_seconds_total 0.02\n")
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    return app


def main() -> None:
    """Parses llama-server-style flags (ignoring unknowns) and serves the fake app"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--models-preset", default=None)
    parser.add_argument("--list-devices", action="store_true")
    args, _unknown = parser.parse_known_args()
    if args.list_devices:
        # The shape a Vulkan build prints: an iGPU enumerated ahead of the dGPU.
        print("Available devices:")
        print("  Vulkan0: Fake iGPU (1024 MiB, 1024 MiB free)")
        print("  Vulkan1: Fake dGPU (4096 MiB, 4096 MiB free)")
        return
    if args.port is None:
        parser.error("--port is required")
    uvicorn.run(create_app(args.models_preset), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
