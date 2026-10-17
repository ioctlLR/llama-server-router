"""
The engine endpoints the router serves, and which engines serve each

The catch-all used to forward any path to whichever engine was loaded: a
request for an unknown path still loaded its model (evicting the resident)
before the engine's 404, a request naming no model went to any replica and was
answered by whatever model happened to be resident, and llama-server's admin
routes (slot save/restore/erase, POST /props, /lora-adapters) reached replicas
the router owns. Now a path is served only when it is listed here; anything
else is a 404 before the scheduler sees it.

Every listed path is an inference call: queued through the scheduler, its
model named in the JSON body (required). llama.cpp's aliases without /v1
(/chat/completions, /embeddings, ...) are not listed: no client sent one (the
router log, 05-16 Oct 2026). Its native routes that have no /v1 twin are.
Verified against llama.cpp 27c7a769d (tools/server/server.cpp) and Strata's
serve/server.py.
"""

from config import ModelCfg

LLAMA_CPP = "llama.cpp"
STRATA = "strata"
BOTH = frozenset({LLAMA_CPP, STRATA})
LLAMA_ONLY = frozenset({LLAMA_CPP})

# POST path -> the engine types that serve it
INFERENCE: dict[str, frozenset[str]] = {
    "/v1/chat/completions": BOTH,
    "/v1/responses": BOTH,
    "/v1/messages": BOTH, # Anthropic Messages, implemented natively by both engines
    "/v1/messages/count_tokens": BOTH,
    "/v1/completions": LLAMA_ONLY,
    "/v1/embeddings": LLAMA_ONLY,
    "/v1/rerank": LLAMA_ONLY,
    "/v1/chat/completions/input_tokens": LLAMA_ONLY,
    "/v1/responses/input_tokens": LLAMA_ONLY,
    # llama.cpp's native routes, with no /v1 twin
    "/completion": LLAMA_ONLY,
    "/infill": LLAMA_ONLY,
    "/tokenize": LLAMA_ONLY,
    "/detokenize": LLAMA_ONLY,
    "/apply-template": LLAMA_ONLY,
}


def engine_type(cfg: ModelCfg) -> str:
    """The type of engine a model runs on, as INFERENCE names it."""
    return STRATA if cfg.is_strata else LLAMA_CPP


def serves(path: str, cfg: ModelCfg) -> bool:
    """True when the model's engine serves this listed path."""
    return engine_type(cfg) in INFERENCE.get(path, frozenset())
