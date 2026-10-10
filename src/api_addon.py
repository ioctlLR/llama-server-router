"""
API report middleware: turns an upstream shitty, undetailed /v1/models report into a proper one.

Report conventions follow OpenRouter's /v1/models shape where the convention exists.
"""

from __future__ import annotations

import configparser
import time
from decimal import Decimal
from typing import Any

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
# Preset facts from the API-exposed preset INI
# ---------------------------------------------------------------------------


def _preset_value(parser: configparser.ConfigParser, keys: tuple[str, ...]) -> str | None:
    """
    Looks up a preset key across the parser's sections

    Args:
        parser: The loaded preset INI parser
        keys: The key spellings to try, in priority order

    Returns:
        The value, or None when unset
    """
    for section in parser.sections():
        for key in keys:
            if parser.has_option(section, key):
                return parser.get(section, key)
    return None


def _preset_facts(preset_ini: str | None) -> dict[str, int]:
    """
    Extracts the per-request facts the addon reports from a preset INI string

    Args:
        preset_ini: The preset INI string from the row's status.preset

    Returns:
        A dict with "context_window" and/or "max_output_tokens"
    """
    if not preset_ini:
        return {}
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), strict=False)
    try:
        parser.read_string(preset_ini)
    except configparser.Error:
        return {}
    facts: dict[str, int] = {}
    raw_c = _preset_value(parser, ("c", "ctx-size"))
    if raw_c is not None:
        raw_parallel = _preset_value(parser, ("np", "parallel"))
        try:
            ctx = int(raw_c)
            parallel = int(raw_parallel) if raw_parallel is not None else 1
        except ValueError:
            pass
        else:
            facts["context_window"] = ctx // max(parallel, 1)
    raw_predict = _preset_value(parser, ("n-predict",))
    if raw_predict is not None:
        try:
            facts["max_output_tokens"] = int(raw_predict)
        except ValueError:
            pass
    return facts


# ---------------------------------------------------------------------------
# Config-owned report fields
# ---------------------------------------------------------------------------


def reasoning_effort_report(model: str, cfg_entry: dict[str, Any]) -> dict[str, Any] | None:
    """
    Builds the reasoning_effort payload for one model

    Args:
        model (str): The model id, for warning messages
        cfg_entry: The model's entry from the router config's LLM section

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
    Overlays the addon fields onto one model row

    Args:
        row: The upstream (or synthesized) model row
        cfg: The model's entry from the router config's LLM section

    Returns:
        A new row with the addon fields applied
    """
    row = dict(row)
    status = row.get("status")
    preset_ini = status.get("preset") if isinstance(status, dict) else None
    facts = _preset_facts(preset_ini if isinstance(preset_ini, str) else None)
    row.pop("status", None)
    row.pop("source", None)
    row.pop("can_remove", None)
    # context_length: models.json wins, then preset, then upstream.
    # The preset figure is c / np, which undercounts under --kv-unified.
    cfg_ctx = cfg.get("context_length")
    upstream_ctx = row.get("context_length")
    if isinstance(cfg_ctx, int) and cfg_ctx > 0:
        row["context_length"] = cfg_ctx
    elif "context_window" in facts:
        row["context_length"] = facts["context_window"]
    elif isinstance(upstream_ctx, int) and upstream_ctx > 0:
        row["context_length"] = upstream_ctx
    # max_output_tokens: preset wins, then models.json, then upstream.
    cfg_out = cfg.get("max_output_tokens")
    upstream_out = row.get("max_output_tokens")
    if "max_output_tokens" in facts:
        row["max_output_tokens"] = facts["max_output_tokens"]
    elif isinstance(cfg_out, int) and cfg_out > 0:
        row["max_output_tokens"] = cfg_out
    elif isinstance(upstream_out, int) and upstream_out > 0:
        row["max_output_tokens"] = upstream_out
    # Architecture from models.json (tokenizer, modalities, etc.)
    arch_cfg = cfg.get("architecture")
    if isinstance(arch_cfg, dict) and arch_cfg:
        arch_row = dict(row.get("architecture") or {})
        arch_row.update(arch_cfg)
        row["architecture"] = arch_row
    # Reasoning-effort
    effort = reasoning_effort_report(row.get("id", "?"), cfg)
    if effort is not None:
        row["reasoning_effort"] = effort
    # Supported parameters: explicit list from models.json wins, else auto-derive.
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


def build_report(
    upstream: dict[str, Any] | None,
    models_config: dict[str, Any],
    created: int | None = None,
) -> dict[str, Any]:
    """
    Builds the addon /v1/models report (the module's single entry point)

    Args:
        upstream: The upstream {"object": "list", "data": [...]} response, or None
        models_config: The models.json content, mapping model id to its API addon entry
        created: The "created" timestamp for synthesized rows (default: now)

    Returns:
        An OpenAI-style {"object": "list", "data": [...]} dict
    """
    upstream_rows: dict[str, dict[str, Any]] = {}
    if isinstance(upstream, dict):
        for row in upstream.get("data", []):
            if isinstance(row, dict) and "id" in row:
                upstream_rows[row["id"]] = row
    if created is None:
        created = int(time.time())
    data = [
        _augment_row(
            upstream_rows.get(model_id)
            or {"id": model_id, "object": "model", "created": created, "owned_by": "llama-router"},
            cfg if isinstance(cfg, dict) else {},
        )
        for model_id, cfg in models_config.items()
    ]
    return {"object": "list", "data": data}


def ensure_openai_fields(row: dict[str, Any], created: int) -> dict[str, Any]:
    """
    Fills the four fields OpenAI's Model object requires, on a copy of a row

    Args:
        row (dict)    : Any report row (upstream, filtered, synthesized)
        created (int) : fallback "created" stamp for rows the upstream never stamped

    Returns:
        dict: The row with id/object/created/owned_by guaranteed

    Raises:
        KeyError: The row has no id. Every report path keys rows by configured
            model id, so this is a builder bug, never a blank row.
    """
    out = dict(row)
    if not out.get("id"):
        raise KeyError(f"report row has no id: {row!r}")
    out.setdefault("object", "model")
    out.setdefault("created", created)
    out.setdefault("owned_by", "llama-router")
    return out


def build_models_report(
    upstream: dict[str, Any] | None,
    models_config: dict[str, Any],
    configured: list[str],
    windows: dict[str, int],
    created: int,
) -> dict[str, Any]:
    """
    Builds the /v1/models report: the one builder behind all three source paths

    The addon layer (models.json) wins when present; else the upstream proxy rows
    are filtered to the configured models and overlaid with context_length; with
    no live supervisor at all, rows are synthesized from config + preset windows.
    Every row leaves with the four fields OpenAI's Model object requires.

    Args:
        upstream (dict | None)    : The upstream {"object": "list", "data": [...]} report, or None
        models_config (dict)      : models.json content (addon layer), possibly empty
        configured (list[str])    : model ids from the router config's LLM section
        windows (dict[str, int])  : per-model effective context (c / parallel)
        created (int)             : "created" stamp for rows this side synthesizes

    Returns:
        An OpenAI-style {"object": "list", "data": [...]} dict
    """
    if models_config:
        data = build_report(upstream, models_config, created)["data"]
    elif upstream is not None:
        upstream_rows = {row["id"]: row for row in upstream.get("data", [])
                         if isinstance(row, dict) and "id" in row}
        data = []
        for mid in configured:
            row = dict(upstream_rows.get(mid, {"id": mid, "object": "model"}))
            ctx = windows.get(mid)
            if ctx is not None:
                row["context_length"] = ctx
            data.append(row)
    else:
        data = []
        for mid in configured:
            entry: dict[str, Any] = {"id": mid, "object": "model",
                                     "created": created, "owned_by": "llama-router"}
            ctx = windows.get(mid)
            if ctx is not None:
                entry["context_length"] = ctx
                entry["meta"] = {"n_ctx_train": ctx, "n_ctx": ctx}
            data.append(entry)
    return {"object": "list", "data": [ensure_openai_fields(discovery_fields(row), created) for row in data]}


def discovery_fields(row: dict[str, Any]) -> dict[str, Any]:
    """
    Mirrors a row's context_length into the fields clients actually discover it by

    No client reads a top-level context_length from a generic OpenAI-compatible
    listing. llama.cpp-aware clients (Hermes, Crush, Zed, Goose) read meta.n_ctx,
    and vLLM-aware ones (Continue, LiteLLM, pi-local-models) read max_model_len;
    without them each falls back to its own default (128k, 1M, ...). meta.n_ctx is
    overwritten, not kept: llama.cpp's is the whole context across slots, which a
    client would overrun, and it is absent while a model is unloaded.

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
