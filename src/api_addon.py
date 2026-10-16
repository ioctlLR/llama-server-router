"""
The /v1/models report: one row per configured model, built from config and files

No process is asked: the row's llama.cpp-shaped fields (meta, the input
modalities) come from the weights' GGUF headers (model_meta), the context from
the model file, and the rest from its [openai] table. Report conventions follow
OpenRouter's /v1/models shape where the convention exists.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from config import ModelCfg
from model_meta import FileMeta

# Standard effort vocabulary, least to most intensive. `options` must be a subset of this list
STANDARD_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")

# Disable keywords: how a client expresses thinking-off on the wire.
# "none" -> reasoning_effort "none"
# "lowest" -> the lowest available level
# "qwen" -> chat_template_kwargs.enable_thinking false
DISABLE_KEYWORDS: tuple[str, ...] = ("none", "lowest", "qwen")


def _warn(model: str, what: str) -> None:
    print(f"[ROUTER] {model}: ignoring {what} in reasoning_effort config", flush=True)


# ---------------------------------------------------------------------------
# Config-owned report fields
# ---------------------------------------------------------------------------


def reasoning_effort_report(model: str, cfg_entry: dict[str, Any]) -> dict[str, Any] | None:
    """
    Builds the reasoning_effort payload for one model

    Args:
        model (str): The model id, for warning messages
        cfg_entry: The model's [openai] table

    Returns:
        The reasoning_effort dict, or None when the model has no reasoning surface
    """
    raw = cfg_entry.get("reasoning_effort")
    if not isinstance(raw, dict):
        if raw is not None:
            _warn(model, f"reasoning_effort must be an object with an 'options' key, got {type(raw).__name__}")
        return None
    options = raw.get("options")
    if not isinstance(options, list) or not options:
        _warn(model, "reasoning_effort.options must be a non-empty list of effort levels")
        return None
    levels: list[str] = []
    for opt in options:
        if isinstance(opt, str) and opt in STANDARD_EFFORTS:
            levels.append(opt)
        else:
            _warn(model, f"non-standard effort level {opt!r}")
    if not levels:
        return None
    report: dict[str, Any] = {"levels": levels}
    disable = raw.get("disable")
    if disable is not None and disable is not False:
        if isinstance(disable, str) and disable in DISABLE_KEYWORDS:
            report["disable"] = disable
        else:
            _warn(model, f"disable {disable!r} is not one of {list(DISABLE_KEYWORDS)}")
    default = raw.get("default")
    if isinstance(default, str) and default in levels:
        report["default"] = default
    elif default is not None:
        _warn(model, f"default {default!r} is not one of the configured options")
    return report


def pricing_report(cfg: Any) -> dict[str, Any] | None:
    """
    Maps the config's cost entry onto the OpenAI-style pricing fields

    Args:
        cfg: The raw cost value from the model config ($/1M tokens)

    Returns:
        OpenRouter-style {"prompt", "completion", "input_cache_read", "cache_write"}
        as plain decimal $/token strings, or None when unset
    """
    if not isinstance(cfg, dict):
        return None

    # Decimal, not float: 0.4 / 1e6 stringifies as "4.0000000000000003e-07"
    def per_token(key: str) -> str:
        return format((Decimal(str(cfg.get(key, 0))) / 1000000).normalize(), "f")

    return {
        "prompt": per_token("input"),
        "completion": per_token("output"),
        "input_cache_read": per_token("cached_input"),
        "cache_write": per_token("cache_write"),
    }


# ---------------------------------------------------------------------------
# Report construction
# ---------------------------------------------------------------------------


def _augment_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Overlays a model's [openai] table onto its row

    Args:
        row: The row built from the model's files and preset
        cfg: The model's [openai] table, as models_dict() hands it

    Returns:
        A new row with the addon fields applied
    """
    row = dict(row)
    cfg_ctx = cfg.get("context_length")
    if isinstance(cfg_ctx, int) and cfg_ctx > 0:
        row["context_length"] = cfg_ctx
    # max_output_tokens: the preset's n-predict wins, then [openai].
    cfg_out = cfg.get("max_output_tokens")
    if "max_output_tokens" not in row and isinstance(cfg_out, int) and cfg_out > 0:
        row["max_output_tokens"] = cfg_out
    # Architecture from [openai] (tokenizer, modalities, etc.), over what the files say
    arch_cfg = cfg.get("architecture")
    if isinstance(arch_cfg, dict) and arch_cfg:
        arch_row = dict(row.get("architecture") or {})
        arch_row.update(arch_cfg)
        row["architecture"] = arch_row
    # Reasoning-effort
    effort = reasoning_effort_report(row.get("id", "?"), cfg)
    if effort is not None:
        row["reasoning_effort"] = effort
    # Supported parameters: explicit list from [openai] wins, else auto-derive.
    params_cfg = cfg.get("parameters")
    if isinstance(params_cfg, list) and params_cfg:
        row["supported_parameters"] = params_cfg
    else:
        params: list[str] = ["tools"]
        if effort is not None:
            params.append("reasoning")
        row["supported_parameters"] = params
    pricing = pricing_report(cfg.get("pricing"))
    if pricing is not None:
        row["pricing"] = pricing
    return row


def model_row(cfg: ModelCfg, files: FileMeta | None, created: int) -> dict[str, Any]:
    """
    One model's row before the [openai] overlay: identity, file metadata, preset facts

    Args:
        cfg (ModelCfg)          : The configured model
        files (FileMeta | None) : What its weights' headers say (None: not read)
        created (int)           : The "created" stamp (the router's start)

    Returns:
        dict: The row; context_length is the preset's per-slot window when it has one
    """
    row: dict[str, Any] = {"id": cfg.id, "object": "model", "created": created,
                           "owned_by": "strata" if cfg.is_strata else "llamacpp"}
    if files is not None:
        inputs = list(files.input_modalities)
        row["architecture"] = {
            "modality": "+".join(inputs) + "->text",
            "input_modalities": inputs,
            "output_modalities": ["text"],
        }
        if files.meta:
            row["meta"] = dict(files.meta)
    window = cfg.facts.context_window
    if window is not None:
        row["context_length"] = window
    if cfg.facts.n_predict is not None and cfg.facts.n_predict > 0:
        row["max_output_tokens"] = cfg.facts.n_predict
    return row


def ensure_openai_fields(row: dict[str, Any], created: int) -> dict[str, Any]:
    """
    Fills the four fields OpenAI's Model object requires, on a copy of a row

    Args:
        row (dict)    : A report row
        created (int) : fallback "created" stamp

    Returns:
        dict: The row with id/object/created/owned_by guaranteed

    Raises:
        KeyError: The row has no id. The report keys rows by configured model
            id, so this is a builder bug, never a blank row.
    """
    out = dict(row)
    if not out.get("id"):
        raise KeyError(f"report row has no id: {row!r}")
    out.setdefault("object", "model")
    out.setdefault("created", created)
    out.setdefault("owned_by", "llama-router")
    return out


def build_models_report(
    models: dict[str, ModelCfg],
    files: dict[str, FileMeta | None],
    created: int,
) -> dict[str, Any]:
    """
    Builds the /v1/models report: one row per configured model, one path

    Context resolves [openai].context_length, else the preset's
    kv-unified-per-slot, else c / np. Every row leaves with the four fields
    OpenAI's Model object requires and the discovery mirrors of its context.

    Args:
        models (dict[str, ModelCfg])        : The configured models, in report order
        files (dict[str, FileMeta | None])  : Each model's file metadata (missing: not read)
        created (int)                       : "created" stamp for every row

    Returns:
        An OpenAI-style {"object": "list", "data": [...]} dict
    """
    data = []
    for mid, cfg in models.items():
        row = _augment_row(model_row(cfg, files.get(mid), created),
                           cfg.openai.model_dump(exclude_unset=True))
        data.append(ensure_openai_fields(discovery_fields(row), created))
    return {"object": "list", "data": data}


def discovery_fields(row: dict[str, Any]) -> dict[str, Any]:
    """
    Mirrors a row's context_length into the fields clients actually discover it by

    No client reads a top-level context_length from a generic OpenAI-compatible
    listing. llama.cpp-aware clients (Hermes, Crush, Zed, Goose) read meta.n_ctx,
    and vLLM-aware ones (Continue, LiteLLM, pi-local-models) read max_model_len;
    without them each falls back to its own default (128k, 1M, ...). meta.n_ctx is
    overwritten, not kept: llama.cpp's is the whole context across slots, which a
    client would overrun.

    Args:
        row (dict): A report row, after context_length is settled

    Returns:
        dict: A copy with max_model_len and meta.n_ctx set (unchanged without a context_length)
    """
    ctx = row.get("context_length")
    if not isinstance(ctx, int) or ctx <= 0:
        return row
    out = dict(row)
    out["max_model_len"] = ctx
    out["meta"] = {**(out.get("meta") or {}), "n_ctx": ctx}
    return out
