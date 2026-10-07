"""
Ollama API compatibility: synthesizes Ollama's informational endpoints from router state.

Coding agents that probe /api/version, /api/tags and /api/show to discover a local
server get answers built here, without a replica being loaded or a GPU lock taken.
See docs/ollama-compat.md.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

# Any plausible modern version; some clients compare against a minimum.
OLLAMA_VERSION = "0.12.0"

# A bare param count segment in a model id ("27B", "6.5b"), as the dashboard parses it.
_PARAM_RE = re.compile(r"^\d+(?:\.\d+)?[bB]$")


def version_report() -> dict[str, Any]:
    """Builds the /api/version reply."""
    return {"version": OLLAMA_VERSION}


def _rfc3339(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parameter_size(model_id: str, cfg: dict[str, Any]) -> str:
    """
    Picks the display parameter size for a model

    Args:
        model_id: The model id
        cfg: The model's models.json entry

    Returns:
        The first models.json param_tags entry, else the first size segment of the id, else ""
    """
    tags = cfg.get("param_tags")
    if isinstance(tags, list) and tags:
        return str(tags[0])
    for part in model_id.split("-"):
        if _PARAM_RE.match(part):
            return part.upper()
    return ""


def _details(model_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "parent_model": "",
        "format": "gguf",
        "family": "",
        "families": [],
        "parameter_size": parameter_size(model_id, cfg),
        "quantization_level": "",
    }


def tags_report(model_ids: list[str], models_config: dict[str, Any], started_at: float) -> dict[str, Any]:
    """
    Builds the /api/tags reply

    Args:
        model_ids: The configured model ids (router config's LLM section)
        models_config: The models.json content
        started_at: Router start time, reported as modified_at

    Returns:
        Ollama's {"models": [...]} listing
    """
    modified_at = _rfc3339(started_at)
    return {
        "models": [
            {
                "name": mid,
                "model": mid,
                "modified_at": modified_at,
                "size": 0,
                "digest": "",
                "details": _details(mid, _cfg(models_config, mid)),
            }
            for mid in model_ids
        ]
    }


def _cfg(models_config: dict[str, Any], model_id: str) -> dict[str, Any]:
    cfg = models_config.get(model_id)
    return cfg if isinstance(cfg, dict) else {}


def _has_vision(row: dict[str, Any]) -> bool:
    """Whether a /v1/models row reports image input (llama.cpp modalities or OpenRouter architecture)."""
    modalities = row.get("modalities")
    if isinstance(modalities, dict) and modalities.get("vision"):
        return True
    arch = row.get("architecture")
    if isinstance(arch, dict):
        inputs = arch.get("input_modalities")
        if isinstance(inputs, list) and "image" in inputs:
            return True
    return False


def _architecture(row: dict[str, Any]) -> str:
    """The general.architecture to report: a real arch from live meta when present, else "llama"."""
    meta = row.get("meta")
    if isinstance(meta, dict):
        for key in ("general.architecture", "arch", "architecture"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
    return "llama"


def show_report(
    model_id: str,
    models_config: dict[str, Any],
    row: dict[str, Any] | None,
    context_window: int | None,
) -> dict[str, Any]:
    """
    Builds the /api/show reply for one configured model

    Args:
        model_id: The model id (must be configured)
        models_config: The models.json content
        row: The model's /v1/models row from models_report(), or None
        context_window: The preset's per-request context (c / np), or None

    Returns:
        Ollama's show object with model_info context length and capabilities
    """
    cfg = _cfg(models_config, model_id)
    row = row or {}
    # Same resolution as /v1/models: its row already applied models.json > preset > upstream.
    ctx = row.get("context_length")
    if not (isinstance(ctx, int) and ctx > 0):
        cfg_ctx = cfg.get("context_length")
        ctx = cfg_ctx if isinstance(cfg_ctx, int) and cfg_ctx > 0 else context_window
    arch = _architecture(row)
    model_info: dict[str, Any] = {"general.architecture": arch}
    if isinstance(ctx, int) and ctx > 0:
        model_info[f"{arch}.context_length"] = ctx
    # Cline and Continue silently disable tool calling when "tools" is absent.
    capabilities = ["completion", "tools"]
    if _has_vision(row):
        capabilities.append("vision")
    if cfg.get("reasoning_effort") is not None:
        capabilities.append("thinking")
    return {
        "modelfile": "",
        "parameters": "",
        "template": "",
        "details": _details(model_id, cfg),
        "model_info": model_info,
        "capabilities": capabilities,
    }
