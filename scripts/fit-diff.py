#!/usr/bin/env python3
"""
P3-7 fit-oracle diff: what llama.cpp's own fit says vs what the router estimates.

For each named llama.cpp model this runs ``llama-fit-params`` (the binary
beside the model's engine ``llama-server``) with the same argv and env a
replica would be spawned with (the merged preset keys, minus the ones
llama-fit-params does not accept, and the replica's GPU mask), parses its
``memory breakdown`` (``footprint.fit_parse``) and diffs it against
``footprint.estimate``'s terms, tier by tier: the device rows'
weights/kv/compute against the estimate's vram tier, the Host row against
the host tier (the fit's Host model column is the host-side weights
whether mmap'd or read in, so the host row sums the estimate's "host" AND
"mapped" tiers). Estimate terms the oracle has no row for (misc,
ngram_table, terms with no number, and the terms of keys the fit was not
given) are listed as ``est-only``; a mapped term the Host row counts is not.

The argv is decided by OPTION against ``FIT_OPTIONS`` (the options
llama-fit-params accepts): a merged key matched by its bare name against a
row's spellings and negation spellings is rendered with the table's own
dashes (a flag with no argument when truthy), and a key that matches
nothing is dropped and reported in ``skipped``.

RUNNING this script takes the GPU for the duration of every fit (each one
loads the weights' metadata and projects a fit), so it is a hardware step
done by Andrew on the box, never by a build session. The tests inject a
runner and never start a binary.

Usage:
    scripts/fit-diff.py [--config PATH] [--save-dir DIR] [MODEL ...]

Stop the router first: the fit projects against the free VRAM of an empty card
(a warning line says so when the card is not empty). --save-dir writes each
model's raw output as <model>.fit.txt, headed by its argv and env lines, the
format of tests/fixtures/fit.
"""

# No ``from __future__ import annotations``: the tests load this module with
# importlib without registering it in sys.modules, and 3.14's dataclasses
# resolve string annotations through sys.modules (a plain class body is fine).
import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import ConfigError, LoadedConfig, MASK_KEYS, PRESET_KEYS, load_config  # noqa: E402
from footprint.estimate import Estimate, estimate  # noqa: E402
from footprint.fit_parse import Fit, parse  # noqa: E402
from replicas import Placement, detect_num_gpus  # noqa: E402

# The keys llama-fit-params does not accept, from the committed
# tests/fixtures/fit/*.skipped. mmproj and the MTP draft model do take VRAM,
# so a fit that skips them undercounts (the fixtures' README says so).
# Kept as documentation of what the fixtures showed rejected; the table
# below decides what is dropped.
FIT_UNSUPPORTED = frozenset({
    "cache-ram", "jinja", "kv-unified", "kv-unified-per-slot", "md", "mmproj",
    "spec-draft-n-max", "spec-draft-sampling", "spec-type",
})

# The options llama-fit-params accepts: (spellings, negation spellings,
# is_flag), extracted from llama.cpp 27c7a769d common/arg.cpp, the options
# of LLAMA_EXAMPLE_FIT_PARAMS or LLAMA_EXAMPLE_COMMON not excluded from
# fit-params; re-extract when the build moves. A flag takes no argument.
FIT_OPTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...], bool], ...] = (
    (("-h", "--help", "--usage"), (), True),
    (("--version",), (), True),
    (("-cl", "--cache-list"), (), True),
    (("--completion-bash",), (), True),
    (("-t", "--threads"), (), False),
    (("-tb", "--threads-batch"), (), False),
    (("-C", "--cpu-mask"), (), False),
    (("-Cr", "--cpu-range"), (), False),
    (("--cpu-strict",), (), False),
    (("--prio",), (), False),
    (("--poll",), (), False),
    (("-Cb", "--cpu-mask-batch"), (), False),
    (("-Crb", "--cpu-range-batch"), (), False),
    (("--cpu-strict-batch",), (), False),
    (("--prio-batch",), (), False),
    (("--poll-batch",), (), False),
    (("-c", "--ctx-size"), (), False),
    (("-n", "--predict", "--n-predict"), (), False),
    (("-b", "--batch-size"), (), False),
    (("-ub", "--ubatch-size"), (), False),
    (("--keep",), (), False),
    (("--swa-full",), (), True),
    (("-fa", "--flash-attn"), (), False),
    (("-p", "--prompt"), (), False),
    (("--perf",), ("--no-perf",), True),
    (("-f", "--file"), (), False),
    (("-bf", "--binary-file"), (), False),
    (("-e", "--escape"), ("--no-escape",), True),
    (("--samplers",), (), False),
    (("-s", "--seed"), (), False),
    (("--sampler-seq", "--sampling-seq"), (), False),
    (("--ignore-eos",), (), True),
    (("--temp", "--temperature"), (), False),
    (("--top-k",), (), False),
    (("--top-p",), (), False),
    (("--min-p",), (), False),
    (("--top-nsigma", "--top-n-sigma"), (), False),
    (("--xtc-probability",), (), False),
    (("--xtc-threshold",), (), False),
    (("--typical", "--typical-p"), (), False),
    (("--repeat-last-n",), (), False),
    (("--repeat-penalty",), (), False),
    (("--presence-penalty",), (), False),
    (("--frequency-penalty",), (), False),
    (("--dry-multiplier",), (), False),
    (("--dry-base",), (), False),
    (("--dry-allowed-length",), (), False),
    (("--dry-penalty-last-n",), (), False),
    (("--dry-sequence-breaker",), (), False),
    (("--adaptive-target",), (), False),
    (("--adaptive-decay",), (), False),
    (("--dynatemp-range",), (), False),
    (("--dynatemp-exp",), (), False),
    (("--mirostat",), (), False),
    (("--mirostat-lr",), (), False),
    (("--mirostat-ent",), (), False),
    (("-l", "--logit-bias"), (), False),
    (("--grammar",), (), False),
    (("--grammar-file",), (), False),
    (("-j", "--json-schema"), (), False),
    (("-jf", "--json-schema-file"), (), False),
    (("-bs", "--backend-sampling"), (), True),
    (("--rope-scaling",), (), False),
    (("--rope-scale",), (), False),
    (("--rope-freq-base",), (), False),
    (("--rope-freq-scale",), (), False),
    (("--yarn-orig-ctx",), (), False),
    (("--yarn-ext-factor",), (), False),
    (("--yarn-attn-factor",), (), False),
    (("--yarn-beta-slow",), (), False),
    (("--yarn-beta-fast",), (), False),
    (("-kvo", "--kv-offload"), ("-nkvo", "--no-kv-offload"), True),
    (("--repack",), ("-nr", "--no-repack"), True),
    (("--no-host",), (), True),
    (("-ctk", "--cache-type-k"), (), False),
    (("-ctv", "--cache-type-v"), (), False),
    (("-dt", "--defrag-thold"), (), False),
    (("-np", "--parallel"), (), False),
    (("--rpc",), (), False),
    (("-lm", "--load-mode"), (), False),
    (("-lzm", "--lazy-mode"), (), False),
    (("--numa",), (), False),
    (("-dev", "--device"), (), False),
    (("--list-devices",), (), True),
    (("-ot", "--override-tensor"), (), False),
    (("-cmoe", "--cpu-moe"), (), True),
    (("-ncmoe", "--n-cpu-moe"), (), False),
    (("--moe-cache-mib",), (), False),
    (("-ncffn", "--n-cpu-ffn"), (), False),
    (("-ngl", "--gpu-layers", "--n-gpu-layers"), (), False),
    (("-sm", "--split-mode"), (), False),
    (("-ts", "--tensor-split"), (), False),
    (("-mg", "--main-gpu"), (), False),
    (("-fit", "--fit"), (), False),
    (("-fitp", "--fit-print"), (), False),
    (("-fitt", "--fit-target"), (), False),
    (("-fitc", "--fit-ctx"), (), False),
    (("--check-tensors",), (), True),
    (("--override-kv",), (), False),
    (("--op-offload",), ("--no-op-offload",), True),
    (("--lora",), (), False),
    (("--lora-scaled",), (), False),
    (("--control-vector",), (), False),
    (("--control-vector-scaled",), (), False),
    (("--control-vector-layer-range",), (), False),
    (("-m", "--model"), (), False),
    (("-mu", "--model-url"), (), False),
    (("-dr", "--docker-repo"), (), False),
    (("-hf", "-hfr", "--hf-repo"), (), False),
    (("-hff", "--hf-file"), (), False),
    (("-hft", "--hf-token"), (), False),
    (("--log-disable",), (), True),
    (("--log-file",), (), False),
    (("--log-jsonl",), ("--no-log-jsonl",), True),
    (("--log-colors",), (), False),
    (("-v", "--verbose", "--log-verbose"), (), True),
    (("--offline",), (), True),
    (("-lv", "--verbosity", "--log-verbosity"), (), False),
    (("--log-prefix",), ("--no-log-prefix",), True),
    (("--log-timestamps",), ("--no-log-timestamps",), True),
    (("--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"), (), False),
    (("--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"), (), False),
)

# The ngl key and every spelling of it: the fit decides the layer split
# itself, so a preset that pins layers makes it abort ("no oracle").
_NGL_KEYS = frozenset({"ngl", "n-gpu-layers", "gpu-layers"})

# A flag's falsey values (case-insensitive).
_FALSEY = frozenset({"0", "false", "off", "no", "disabled"})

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
    left_out: frozenset[str] = frozenset()
    argv: list[str] = field(default_factory=list)  # what the fit was run with
    env_line: str = ""                             # the masks and engine env of that run, as `K=V ...`
    raw: str | None = None                        # the run's output text, for --save-dir


def fit_binary(engine_binary: str) -> str:
    """
    The llama-fit-params path beside an engine's llama-server binary

    Args:
        engine_binary (str): the engine's ``binary`` (a llama-server path)

    Returns:
        str: the same directory, named ``llama-fit-params``
    """
    return str(Path(engine_binary).with_name("llama-fit-params"))


def _truthy(value: Any) -> bool:
    """A flag's truthiness: bool True, or a string that is not falsey."""
    if isinstance(value, bool):
        return value
    return str(value).lower() not in _FALSEY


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
        options, ``-lv 4``) and the keys llama-fit-params does not accept,
        in merged order. ``ngl`` and its spellings are dropped without being
        reported: the fit decides the split itself.
    """
    mcfg = config.models[model_id]
    argv = [fit_binary(mcfg.engine_cfg.binary)]
    skipped: list[str] = []
    for key, value in mcfg.merged_args().items():
        bare = key.lstrip("-")
        if bare in _NGL_KEYS:
            continue
        row = next((r for r in FIT_OPTIONS
                    if bare in tuple(s.lstrip("-") for s in r[0] + r[1])), None)
        if row is None:
            skipped.append(bare)
            continue
        spellings, negations, is_flag = row
        spelling = next(s for s in spellings + negations if s.lstrip("-") == bare)
        if is_flag:
            if _truthy(value):
                argv.append(spelling)
            elif negations and spelling in spellings:
                # llama.cpp's common_preset::to_args: a falsey flag is its negation (the long form)
                argv.append(negations[-1])
        else:
            argv += [spelling, _value(value)]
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


def _left_out(skipped: list[str]) -> frozenset[str]:
    """
    The estimate terms of keys the fit was not given

    Args:
        skipped (list[str]): the keys llama-fit-params does not accept

    Returns:
        frozenset[str]: ``mmproj`` when an mmproj key was skipped, ``mtp``
        and ``kv_draft`` when a spec-type or draft-model key was skipped.
    """
    out: set[str] = set()
    if any(k in PRESET_KEYS["mmproj"] for k in skipped):
        out.add("mmproj")
    if any(k in PRESET_KEYS["spec_type"] + PRESET_KEYS["model_draft"] for k in skipped):
        out |= {"mtp", "kv_draft"}
    return frozenset(out)


def _est_sum(est: Estimate, tiers: tuple[str, ...], names: tuple[str, ...],
             left_out: frozenset[str]) -> float:
    """The estimate's sum for an oracle row: the named terms on the tiers, None counting 0."""
    return sum(t.mib for t in est.terms
               if t.tier in tiers and t.name in names and t.name not in left_out
               and t.mib is not None)


# a card with less than this share of its memory free is not empty
_EMPTY_CARD = 0.9
_TABLE_HEADER = "memory breakdown [MiB]"


def _first_table(text: str) -> str:
    """
    The text without the breakdown tables after the first

    llama.cpp prints a whole table on every measurement (again when ``c`` is
    unset with ``np`` > 1, and on every retry of a fit that did not fit);
    ``parse`` appends every table's rows, so the rows of the initial
    parameters' table are the ones to compare.
    """
    out: list[str] = []
    seen = 0
    skipping = False
    for line in text.splitlines():
        if _TABLE_HEADER in line:
            seen += 1
            skipping = seen > 1
        if skipping:
            if "common_memory_breakdown_print" in line:
                continue
            skipping = False
        out.append(line)
    return "\n".join(out) + "\n"


def _env_line(model_id: str, config: LoadedConfig, env: dict[str, str]) -> str:
    """The env that matters to the fit, as the fixtures print it: the masks, then the engine's env."""
    keys = [*MASK_KEYS, "GGML_VK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", *config.models[model_id].engine_cfg.env]
    seen: list[str] = []
    for k in keys:
        if k in env and k not in seen:
            seen.append(k)
    return " ".join(f"{k}={env[k]}" for k in seen)


def diff_model(model_id: str, config: LoadedConfig, placement: Placement, runner: Runner,
               *, estimate_fn: Callable[[str, LoadedConfig], Estimate] = estimate) -> ModelDiff:
    """
    Diff one model's fit against the estimate (see ``_diff_llama``), keeping what the fit was run with

    A Strata model is not run: no argv, no env, no output.
    """
    if config.models[model_id].is_strata:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=[], error=None, estimate=None)
    captured: list[str] = []

    def capture(argv: list[str], env: dict[str, str]) -> str:
        captured.append(runner(argv, env))
        return captured[-1]

    md = _diff_llama(model_id, config, placement, capture, estimate_fn=estimate_fn)
    argv, _ = fit_argv(model_id, config)
    return replace(md, argv=argv, env_line=_env_line(model_id, config, fit_env(model_id, placement)),
                   raw=captured[0] if captured else None)


def _diff_llama(model_id: str, config: LoadedConfig, placement: Placement, runner: Runner,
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
        ModelDiff: rows for the vram tier (the fit's device rows) and the
        host tier; ``skipped`` the keys the fit was not given; ``error``
        (one line, class and message) when the runner or the estimate
        failed, or the fit printed no table, with no rows; a Strata model
        is not run at all.
    """
    argv, skipped = fit_argv(model_id, config)
    left_out = _left_out(skipped)
    try:
        est = estimate_fn(model_id, config)
    except (OSError, ValueError, KeyError) as exc:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=list(skipped),
                         error=f"{type(exc).__name__}: {exc}", estimate=None,
                         left_out=left_out)
    try:
        text = runner(argv, fit_env(model_id, placement))
    except (OSError, RuntimeError) as exc:
        return ModelDiff(model=model_id, fit=None, rows=[], skipped=list(skipped),
                         error=f"{type(exc).__name__}: {exc}", estimate=est,
                         left_out=left_out)
    fit = parse(_first_table(text))
    if fit.no_oracle:
        if fit.reason is None:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            # the cause is the first error line (a rejected value is followed by the usage text); else the last line
            last = next((ln for ln in lines if ln.startswith("error")), lines[-1] if lines else "no output")
            return ModelDiff(model=model_id, fit=fit, rows=[], skipped=list(skipped),
                             error=f"llama-fit-params printed no memory table: {last}",
                             estimate=est, left_out=left_out)
        return ModelDiff(model=model_id, fit=fit, rows=[], skipped=list(skipped),
                         error=None, estimate=est, left_out=left_out)
    rows: list[DiffRow] = []
    if fit.devices:
        for term, names in (("weights", _WEIGHTS), ("kv", _KV), ("compute", _COMPUTE)):
            fit_mib = sum(dev.terms.get(term, 0) for dev in fit.devices)
            est_mib = _est_sum(est, ("vram",), names, left_out)
            rows.append(DiffRow("vram", term, fit_mib, est_mib, est_mib - fit_mib))
    if fit.host is not None:
        for term, names in (("weights", _WEIGHTS), ("kv", _KV), ("compute", _COMPUTE)):
            fit_mib = fit.host.get(term, 0)
            est_mib = _est_sum(est, ("host", "mapped"), names, left_out)
            rows.append(DiffRow("host", term, fit_mib, est_mib, est_mib - fit_mib))
    return ModelDiff(model=model_id, fit=fit, rows=rows,
                     skipped=list(skipped), error=None, estimate=est,
                     left_out=left_out)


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
        if md.argv:
            lines.append(f"argv: {' '.join(md.argv)}")
            lines.append(f"env: {md.env_line}")
        if md.fit is not None and md.fit.no_oracle and md.fit.reason is not None:
            lines.append(f"no oracle: {md.fit.reason}")
        if md.error is not None:
            lines.append(f"error: {md.error}")
        if md.skipped:
            lines.append(f"not passed to llama-fit-params: {', '.join(md.skipped)}")
        if md.fit is not None and not md.fit.no_oracle and md.fit.projected_mib is not None:
            lines.append(f"fit: projected {md.fit.projected_mib} MiB vs {md.fit.free_mib} MiB free")
        for dev in (md.fit.devices if md.fit is not None else []):
            if dev.total_mib and dev.free_mib is not None and dev.free_mib < _EMPTY_CARD * dev.total_mib:
                lines.append(f"warning: the card is not empty ({dev.name} has {dev.free_mib} of {dev.total_mib} MiB "
                             "free): stop the router first, the fit projects against what is free")
                break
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
                # a mapped term is compared in the Host row like any other, so it is est-only only
                # when it is not compared (misc, ngram_table, no number, or its key was not passed)
                if (t.name in ("misc", "ngram_table")
                        or t.mib is None or t.name in md.left_out):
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
    parser.add_argument("--save-dir", default=None,
                        help="write each model's raw fit as <model>.fit.txt here, in the tests/fixtures/fit format")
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
    placement = Placement.from_config(config, detect_num_gpus(config))
    diffs = [diff_model(mid, config, placement, runner, estimate_fn=estimate_fn) for mid in ids]
    print(render(diffs), end="")
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for d in diffs:
            if d.raw is not None:
                (save_dir / f"{d.model}.fit.txt").write_text(
                    f"# {' '.join(d.argv)}\n# env: {d.env_line}\n{d.raw}")
    return 1 if any(d.error is not None for d in diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
