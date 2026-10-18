#!/usr/bin/env python3
"""
P3-7 fit-oracle diff: what llama.cpp's own fit says vs what the router estimates.

For each named llama.cpp model this runs ``llama-fit-params`` (the binary
beside the model's engine ``llama-server``) with the same argv and env a
replica would be spawned with (the merged preset keys, minus the ones
llama-fit-params does not accept, and the replica's GPU mask), parses its
``memory breakdown`` (``footprint.fit_parse``) and diffs it against
``footprint.estimate``'s terms, tier by tier: the first device row's
weights/kv/compute against the estimate's vram tier, the Host row against
the host tier. The "mapped" tier is not compared (the oracle has no row for
it); estimate terms the oracle cannot see (mapped, misc, ngram_table, and
terms with no number) are listed as ``est-only``.

RUNNING this script takes the GPU for the duration of every fit (each one
loads the weights' metadata and projects a fit), so it is a hardware step
done by Andrew on the box, never by a build session. The tests inject a
runner and never start a binary.

Usage:
    scripts/fit-diff.py [--config PATH] [MODEL ...]
"""

# No ``from __future__ import annotations``: the tests load this module with
# importlib without registering it in sys.modules, and 3.14's dataclasses
# resolve string annotations through sys.modules (a plain class body is fine).
import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import ConfigError, LoadedConfig, load_config  # noqa: E402
from footprint.estimate import Estimate, estimate  # noqa: E402
from footprint.fit_parse import Fit, parse  # noqa: E402
from replicas import Placement  # noqa: E402

# The keys llama-fit-params does not accept, from the committed
# tests/fixtures/fit/*.skipped. mmproj and the MTP draft model do take VRAM,
# so a fit that skips them undercounts (the fixtures' README says so).
FIT_UNSUPPORTED = frozenset({
    "cache-ram", "jinja", "kv-unified", "kv-unified-per-slot", "md", "mmproj",
    "spec-draft-n-max", "spec-draft-sampling", "spec-type",
})

# The ngl key and every spelling of it: the fit decides the layer split
# itself, so a preset that pins layers makes it abort ("no oracle").
_NGL_KEYS = frozenset({"ngl", "n-gpu-layers", "gpu-layers"})

# Single-dash keys. Heuristic from llama.cpp's common/arg.cpp at 27c7a769d
# and the committed fixtures' commands, to be confirmed on the hardware run.
_SINGLE_DASH = frozenset({
    "fa", "np", "ctk", "ctv", "ctkd", "ctvd", "ub", "md", "lm", "lv", "dev",
    "ts", "sm", "mg", "ot", "cram", "fit", "fitc", "fitp", "fitt", "kvu",
    "ncmoe", "cmoe",
})

Runner = Callable[[list[str], dict[str, str]], str]

# The estimate term names that make up each oracle row of a tier.
_WEIGHTS = ("dense_weights", "experts", "mtp", "mmproj")
_KV = ("kv_full", "kv_swa", "kv_recurrent", "kv_draft")
_COMPUTE = ("compute",)


@dataclass(frozen=True)
class DiffRow:
    """One oracle row of one tier against the estimate's sum for it, MiB"""

    tier: str
    term: str
    fit_mib: float
    est_mib: float
    delta_mib: float



@dataclass(frozen=True)
class ModelDiff:
    """One model's fit-oracle diff"""

    model: str
    fit: Fit | None
    rows: list[DiffRow]
    skipped: list[str]
    error: str | None
    estimate: Estimate | None


def fit_binary(engine_binary: str) -> str:
    """
    The llama-fit-params path beside an engine's llama-server binary

    Args:
        engine_binary (str): the engine's ``binary`` (a llama-server path)

    Returns:
        str: the same directory, named ``llama-fit-params``
    """
    return str(Path(engine_binary).with_name("llama-fit-params"))


def _option(key: str) -> str:
    """The option spelling: a key already dashed is kept, else the dash heuristic."""
    if key.startswith("-"):
        return key
    return f"-{key}" if len(key) <= 2 or key in _SINGLE_DASH else f"--{key}"


def _value(value: Any) -> str:
    """The option's value: bools become llama.cpp's on/off, everything else str()."""
    if value is True:
        return "on"
    if value is False:
        return "off"
    return str(value)


def fit_argv(model_id: str, config: LoadedConfig) -> tuple[list[str], list[str]]:
    """
    The llama-fit-params argv for one model, and the keys it was not given

    Args:
        model_id (str): the model
        config (LoadedConfig): the loaded config

    Returns:
        tuple[list[str], list[str]]: the argv (binary, the merged preset
        options, ``-lv 4``) and the FIT_UNSUPPORTED keys, in merged order.
        ``ngl`` and its spellings are dropped without being reported: the fit
        decides the split itself.
    """
    mcfg = config.models[model_id]
    argv = [fit_binary(mcfg.engine_cfg.binary)]
    skipped: list[str] = []
    for key, value in mcfg.merged_args().items():
        bare = key.lstrip("-")
        if bare in _NGL_KEYS:
            continue
        if bare in FIT_UNSUPPORTED:
            skipped.append(bare)
            continue
        argv += [_option(key), _value(value)]
    argv += ["-lv", "4"]
    return argv, skipped


def fit_env(model_id: str, placement: Placement) -> dict[str, str]:
    """
    The environment for the fit: exactly the replica's

    Args:
        model_id (str): the model
        placement (Placement): the placement (for the GPU mask and engine env)

    Returns:
        dict[str, str]: ``placement.replica_env(model_id)``
    """
    return placement.replica_env(model_id)


def _est_sum(est: Estimate, tier: str, names: tuple[str, ...]) -> float:
    """The estimate's sum for an oracle row: the named terms on the tier, None counting 0."""
    return sum(t.mib for t in est.terms if t.tier == tier and t.name in names and t.mib is not None)


def diff_model(model_id: str, config: LoadedConfig, placement: Placement, runner: Runner,
               *, estimate_fn: Callable[[str, LoadedConfig], Estimate] = estimate) -> ModelDiff:
    """
    Run the fit for one model and diff it against the estimate

    Args:
        model_id (str): the model
        config (LoadedConfig): the loaded config
        placement (Placement): the placement (for the replica env)
        runner (Runner): argv+env -> the fit's output text (injected in tests)
        estimate_fn: (model_id, config) -> the estimate (injected in tests)

    Returns:
        ModelDiff: rows for the vram tier (the fit's first device row) and
        the host tier; ``skipped`` the keys the fit was not given; ``error``
        (one line, class and message) when the runner or the estimate
        failed, with no rows; a Strata model is not run at all.
    """
    mcfg = config.models[model_id]
    if mcfg.is_strata:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=[], error=None, estimate=None)
    argv, skipped = fit_argv(model_id, config)
    try:
        est = estimate_fn(model_id, config)
    except (OSError, ValueError, KeyError) as exc:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=list(skipped),
                         error=f"{type(exc).__name__}: {exc}", estimate=None)
    try:
        text = runner(argv, fit_env(model_id, placement))
    except (OSError, RuntimeError) as exc:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=list(skipped),
                         error=f"{type(exc).__name__}: {exc}", estimate=est)
    fit = parse(text)
    if fit.no_oracle:
        return ModelDiff(model=model_id, fit=fit, rows=[], skipped=list(skipped),
                         error=None, estimate=est)
    rows: list[DiffRow] = []
    if fit.devices:
        dev = fit.devices[0]
        for term, names in (("weights", _WEIGHTS), ("kv", _KV), ("compute", _COMPUTE)):
            fit_mib = dev.terms.get(term, 0)
            est_mib = _est_sum(est, "vram", names)
            rows.append(DiffRow("vram", term, fit_mib, est_mib, est_mib - fit_mib))
    if fit.host is not None:
        for term, names in (("weights", _WEIGHTS), ("kv", _KV), ("compute", _COMPUTE)):
            fit_mib = fit.host.get(term, 0)
            est_mib = _est_sum(est, "host", names)
            rows.append(DiffRow("host", term, fit_mib, est_mib, est_mib - fit_mib))
    return ModelDiff(model=model_id, fit=fit, rows=rows,
                     skipped=list(skipped), error=None, estimate=est)


def render(diffs: list[ModelDiff], free_vram_note: bool = False) -> str:
    """
    The diff as text: one block per model

    Args:
        diffs (list[ModelDiff]): the models' diffs
        free_vram_note (bool): accepted for the caller; the projected line
            already carries the free MiB

    Returns:
        str: ``== model ==`` blocks with the skipped/no-oracle/error lines,
        the projected line, the aligned rows and tier totals, and the
        ``est-only`` lines for terms the oracle has no row for.
    """
    lines: list[str] = []
    for md in diffs:
        lines.append(f"== {md.model} ==")
        if md.fit is None and md.error is None:
            lines.append("skipped: Strata model (no llama-fit-params oracle)")
        if md.fit is not None and md.fit.no_oracle:
            lines.append(f"no oracle: {md.fit.reason}")
        if md.error is not None:
            lines.append(f"error: {md.error}")
        if md.skipped:
            lines.append(f"not passed to llama-fit-params: {', '.join(md.skipped)}")
        if md.fit is not None and not md.fit.no_oracle and md.fit.projected_mib is not None:
            lines.append(f"fit: projected {md.fit.projected_mib} MiB vs {md.fit.free_mib} MiB free")
        rows = [(r.tier, r.term, r.fit_mib, r.est_mib, r.delta_mib) for r in md.rows]
        out_rows: list[tuple[str, str, float, float, float]] = []
        for tier in ("vram", "host"):
            tier_rows = [r for r in rows if r[0] == tier]
            out_rows.extend(tier_rows)
            if tier_rows:
                out_rows.append((tier, "total", sum(r[2] for r in tier_rows),
                                 sum(r[3] for r in tier_rows),
                                 sum(r[3] for r in tier_rows) - sum(r[2] for r in tier_rows)))
        for tier, term, fit_mib, est_mib, delta in out_rows:
            lines.append(f"{tier:<5} {term:<8} {fit_mib:>8.0f} {est_mib:>8.0f} {delta:>+9.0f}")
        if md.estimate is not None:
            for t in md.estimate.terms:
                if t.tier == "mapped" or t.name in ("misc", "ngram_table") or t.mib is None:
                    mib = "n/a" if t.mib is None else f"{t.mib:.0f}"
                    lines.append(f"est-only {t.tier} {t.name} {mib}")
    return "\n".join(lines) + "\n"


def run_fit_params(argv: list[str], env: dict[str, str]) -> str:
    """
    The default runner: run the fit and return its output

    Args:
        argv (list[str]): the fit's argv (binary first)
        env (dict[str, str]): the fit's environment

    Returns:
        str: stdout and stderr merged. A nonzero exit still returns the text
        (an aborted fit exits nonzero and ``parse`` reads that).

    Raises:
        OSError: If the binary cannot be started
        RuntimeError: If the fit does not finish within 600 s
    """
    try:
        proc = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"llama-fit-params timed out after 600 s: {exc}") from exc
    return proc.stdout + proc.stderr


def _num_gpus(config: LoadedConfig) -> int:
    """
    The GPU count for the placement: the max pinned id over all models + 1

    A model with ``gpus = "all"`` / -1 names no id, so it counts as 1 when
    nothing else says more (kept simple: the fit's mask only needs the pins
    to resolve, and the box's real count is what the router detects).
    """
    max_pin = 0
    for mcfg in config.models.values():
        raw = mcfg.gpus
        for v in raw if isinstance(raw, list) else [raw]:
            if isinstance(v, str) and v.strip().lower() in ("all", "*", "-1"):
                continue
            try:
                i = int(v)
            except (TypeError, ValueError):
                continue
            if i >= 0:
                max_pin = max(max_pin, i)
    return max_pin + 1


def main(argv: list[str] | None = None, *, runner: Runner = run_fit_params,
         estimate_fn: Callable[[str, LoadedConfig], Estimate] = estimate) -> int:
    """
    The command line: diff the named models (all of them when none are named)

    Args:
        argv (list[str] | None): the arguments after the program name
        runner: argv+env -> the fit's output text
        estimate_fn: (model_id, config) -> the estimate

    Returns:
        int: 0 when every model diffed, 1 when any model errored, 2 for a
        config or usage error (nothing run)
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config",
                        default=os.environ.get("ROUTER_CONFIG_PATH")
                        or str(Path(__file__).resolve().parent.parent / "configs" / "router.toml"))
    parser.add_argument("models", nargs="*", help="the model ids (default: every configured model)")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"[fit-diff] config: {exc}", file=sys.stderr)
        return 2
    ids = args.models or list(config.models)
    unknown = [mid for mid in ids if mid not in config.models]
    if unknown:
        for mid in unknown:
            print(f"[fit-diff] unknown model id: {mid}", file=sys.stderr)
        return 2
    placement = Placement.from_config(config, _num_gpus(config))
    diffs = [diff_model(mid, config, placement, runner, estimate_fn=estimate_fn) for mid in ids]
    print(render(diffs), end="")
    return 1 if any(d.error is not None for d in diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
