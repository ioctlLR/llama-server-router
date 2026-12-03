"""
The /v1/models report: one row per configured model, built from config and files

No process is asked. What the engine and files decide is derived and wins:
meta, the input modalities and the tokenizer come from the weights' GGUF
headers (model_meta), the context from the preset (or Strata's --max-context)
capped at the training context, max_output_tokens from n-predict, supported_parameters from the engine's request
keys and what the chat template renders (chat_template). The [openai] table
fills what cannot be derived (pricing, reasoning effort, a max_output_tokens
without n-predict) and the derived fields only when nothing
was derived; config.overlay_warnings logs the ones it sets in vain. Its
tokenizer and instruct_type stay overrides. Report conventions follow
OpenRouter's /v1/models shape where the convention exists.
"""

from __future__ import annotations

import os
from decimal import Decimal
from typing import Any

from chat_template import TemplateCaps
from config import ModelCfg
from model_meta import FileMeta

# Standard effort vocabulary, least to most intensive. `options` must be a subset of this list
STANDARD_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")

# Disable keywords: how a client expresses thinking-off on the wire.
# "none" -> reasoning_effort "none"
# "lowest" -> the lowest available level
# "qwen" -> chat_template_kwargs.enable_thinking false
DISABLE_KEYWORDS: tuple[str, ...] = ("none", "lowest", "qwen")

# The request keys each engine honours, in OpenRouter's supported_parameters vocabulary, before the
# chat template adds tools and reasoning. llama.cpp: tools/server/server-schema.cpp and
# server-common.cpp (build 2ca15f540); it reads repeat_penalty, never repetition_penalty, so that
# one is not listed. Strata: serve/server.py, whose sampling dict is the request itself.
LLAMA_CPP_PARAMETERS: tuple[str, ...] = (
    "max_tokens", "stop", "temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
    "seed", "logit_bias", "logprobs", "top_logprobs", "response_format")
STRATA_PARAMETERS: tuple[str, ...] = (
    "max_tokens", "stop", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty",
    "presence_penalty", "seed", "response_format")


def engine_parameters(cfg: ModelCfg) -> list[str]:
    """The request keys the model's engine honours whatever its template (LLAMA_CPP_PARAMETERS, STRATA_PARAMETERS)."""
    return list(STRATA_PARAMETERS if cfg.is_strata else LLAMA_CPP_PARAMETERS)


def supported_parameters(cfg: ModelCfg, caps: TemplateCaps | None) -> list[str] | None:
    """
    The request keys a model honours: its engine's set plus what its chat template can carry

    tools and tool_choice when the template renders both a tool definition and
    a tool call; reasoning when it thinks (chat_template.probe); reasoning_effort
    when it reads the level or has an enable_thinking switch, which both
    engines drive from reasoning_effort ("none" turns thinking off).

    Args:
        cfg (ModelCfg)              : The model
        caps (TemplateCaps | None)  : Its template's caps (None: no template could be rendered)

    Returns:
        The list, or None when the engine renders a template the router could not (the report's
        [openai].parameters then stands, else the engine's own keys alone)
    """
    params = engine_parameters(cfg)
    if not cfg.jinja:
        return params
    if caps is None:
        return None
    if caps.tools and caps.tool_calls:
        params += ["tools", "tool_choice"]
    if caps.thinking:
        params.append("reasoning")
    if caps.reasoning_effort or caps.thinking_toggle:
        params.append("reasoning_effort")
    return params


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
    # Derived first: [openai] fills context_length and max_output_tokens only when the row has none
    for key in ("context_length", "max_output_tokens"):
        value = cfg.get(key)
        if key not in row and isinstance(value, int) and value > 0:
            row[key] = value
    # Architecture: the derived modalities stand; [openai] overrides tokenizer and instruct_type
    # and fills a modality key only when the files gave none
    arch_cfg = cfg.get("architecture")
    if isinstance(arch_cfg, dict) and arch_cfg:
        arch_row = dict(row.get("architecture") or {})
        for key, value in arch_cfg.items():
            if key in ("tokenizer", "instruct_type") or key not in arch_row:
                arch_row[key] = value
        row["architecture"] = arch_row
    # Reasoning-effort
    effort = reasoning_effort_report(row.get("id", "?"), cfg)
    if effort is not None:
        row["reasoning_effort"] = effort
    # Supported parameters: derived in model_row; [openai] only when no template could be rendered
    params_cfg = cfg.get("parameters")
    if "supported_parameters" not in row and isinstance(params_cfg, list) and params_cfg:
        row["supported_parameters"] = params_cfg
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
        dict: The row; context_length is the engine's per-request window when it is known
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
        if files.tokenizer:
            row["architecture"]["tokenizer"] = files.tokenizer
        if files.meta:
            row["meta"] = dict(files.meta)
    window = cfg.context_window((files.meta if files is not None else {}).get("n_ctx_train"))
    if window is not None:
        row["context_length"] = window
    if cfg.facts.n_predict is not None and cfg.facts.n_predict > 0:
        row["max_output_tokens"] = cfg.facts.n_predict
    params = supported_parameters(cfg, files.template if files is not None else None)
    if params is not None:
        row["supported_parameters"] = params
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

    Context resolves the preset's kv-unified-per-slot, else c / np (Strata's
    --max-context), capped at the weights' n_ctx_train unless rope-scaling is
    yarn, else [openai].context_length. Every row leaves with the four fields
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
        row.setdefault("supported_parameters", engine_parameters(cfg))
        data.append(ensure_openai_fields(discovery_fields(row), created))
    return {"object": "list", "data": data}


def props_report(cfg: ModelCfg, files: FileMeta | None, loaded: bool) -> dict[str, Any]:
    """
    llama.cpp's GET /props?model=X, built from the model's files like its /v1/models row

    Loaded or not, no process is asked, so a probe never loads the model. The
    keys are llama-server's (get_res_props) where the router knows the value:
    n_ctx is the row's per-request window, total_slots one replica's slots
    (absent when llama-server picks the count), is_sleeping true while no
    replica holds the model (llama.cpp's word for a model it will load on the
    next request).

    Args:
        cfg (ModelCfg)          : The configured model
        files (FileMeta | None) : What its files' headers say (None: not read)
        loaded (bool)           : Whether a replica holds the model now

    Returns:
        dict: The props object
    """
    row = discovery_fields(_augment_row(model_row(cfg, files, 0), cfg.openai.model_dump(exclude_unset=True)))
    inputs = (row.get("architecture") or {}).get("input_modalities") or ["text"]
    params: dict[str, Any] = {}
    if cfg.facts.n_predict is not None:
        params["n_predict"] = cfg.facts.n_predict
    props: dict[str, Any] = {
        "default_generation_settings": {"n_ctx": row.get("context_length") or 0, "params": params},
        "model_alias": cfg.id,
        # The file's name only: where the weights live is the box's business, not any client's (P2.8-3)
        "model_path": os.path.basename((cfg.strata.native if cfg.strata is not None else cfg.facts.model) or ""),
        "modalities": {"vision": "image" in inputs, "video": False, "audio": "audio" in inputs},
        "chat_template": (files.template_text if files is not None else None) or "",
        "is_sleeping": not loaded,
    }
    slots = cfg.strata.slots if cfg.strata is not None else (None if cfg.facts.auto_slots else cfg.facts.parallel)
    if slots:
        props["total_slots"] = slots
    ftype = (row.get("meta") or {}).get("ftype")
    if ftype:
        props["model_ftype"] = ftype
    return props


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
