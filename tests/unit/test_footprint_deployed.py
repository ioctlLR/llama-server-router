"""
P3-7: the estimator against the fresh fits of the deployed files

tests/fixtures/fit/2026-10-18/ holds ``llama-fit-params`` runs of the four
llama.cpp models as /opt had them on 2026-10-18 (``scripts/fit-diff.py
--save-dir``, an empty R9700), beside ``<model>.tables.json``: each deployed
GGUF's header (every tensor's bytes in file order, the ``<arch>.*`` keys the
estimator reads), dumped read-only by ``dump-gguf-tables.py``. The tests
rebuild a sparse GGUF from each table (``core/gguf_sparse.py``: the reader sees
the real tensor bytes, the disk holds a few KiB), load the deployed ``[args]``
through the real config loader and run ``scripts/fit-diff.py``'s ``diff_model``
with a runner that answers the recorded text. That is the run's own diff
(``fit-diff.out``), without a binary.

test_footprint_estimate.py pins the older fixtures (other presets, the 27B an
IQ3_S file no longer on disk); these four are the files and presets deployed.

Tolerance as there: weights and KV within 1 MiB of the fit. Compute is the
estimator's crude rule, pinned to the numbers fit-diff.out printed (the fit's
compute is 10% to 56% above it, P3-7's finding). What the fit was not given
(the MTP block and its KV, the mmproj: llama-fit-params takes neither) has no
oracle row; those terms are pinned to the estimate fit-diff.out printed, and
say so.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

from config import load_config
from core import tomlw
from core.gguf_sparse import MiB, mib, write_sparse
from footprint.estimate import Estimate, estimate
from replicas import Placement

pytestmark = pytest.mark.unit

FIT_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "fit" / "2026-10-18"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fit-diff.py"
TOL = 1.0 # MiB, weights and KV against the fit

MODELS = ("Qwen3-Coder-Next", "Qwen3.6-35B-A3B", "Qwen3.8-27B", "gpt-oss-20b")

# the [args] of /opt/llama-server-router/configs/models/<model>.toml on 2026-10-18, less the weights
# paths (the sparse files') and `ngl`, which fit-diff drops (llama-fit-params fits it itself)
DEPLOYED: dict[str, tuple[str, dict[str, Any]]] = {
    "Qwen3-Coder-Next": ("rocm", {
        "fa": "on", "n-cpu-moe": 26, "b": 4096, "ub": 4096, "t": 16, "c": 393216, "np": 2,
        "kv-unified": True, "kv-unified-per-slot": 200000, "lm": "none", "cache-ram": 24576,
        "temp": 0.7, "top-p": 0.8, "top-k": 20, "repeat-penalty": 1.05}),
    "Qwen3.6-35B-A3B": ("vulkan", {
        "fa": "on", "b": 4096, "ub": 2048, "c": 250000, "np": 5, "cache-ram": 24576,
        "ctk": "q8_0", "ctv": "q8_0", "spec-type": "draft-mtp", "spec-draft-n-max": 3,
        "spec-draft-sampling": "probabilistic", "temp": 0.6, "top-p": 0.95, "top-k": 20, "min-p": 0,
        "presence-penalty": 0, "repeat-penalty": 1.0}),
    "Qwen3.8-27B": ("vulkan", {
        "no-mmproj-offload": True, "fa": "on", "b": 4096, "ub": 1024, "c": 100000, "np": 2,
        "cache-ram": 24576, "ctk": "q8_0", "ctkd": "q8_0", "ctv": "q8_0", "ctvd": "q8_0",
        "spec-type": "ngram-mod,draft-mtp", "spec-draft-n-max": 2, "spec-draft-sampling": "probabilistic",
        "spec-ngram-mod-n-match": 24, "spec-ngram-mod-n-min": 16, "spec-ngram-mod-n-max": 48,
        "temp": 1.0, "top-p": 0.95, "top-k": 20, "min-p": 0, "presence-penalty": 0, "repeat-penalty": 1.0}),
    "gpt-oss-20b": ("vulkan", {
        "fa": "on", "b": 4096, "ub": 2048, "c": 655360, "np": 5, "cache-ram": 24576,
        "ctk": "q8_0", "ctv": "q8_0", "temp": 1.0, "top-p": 1.0, "top-k": 100, "min-p": 0}),
}

# the fit's rows, as fit-diff.out printed them: vram and host, weights / kv / compute (MiB)
FIT_ROWS: dict[str, dict[str, tuple[int, int, int]]] = {
    "Qwen3-Coder-Next": {"vram": (17816, 9366, 2608), "host": (18827, 0, 1664)},
    "Qwen3.6-35B-A3B": {"vram": (19399, 2917, 2440), "host": (515, 0, 260)},
    "Qwen3.8-27B": {"vram": (18882, 3631, 1372), "host": (833, 0, 178)},
    "gpt-oss-20b": {"vram": (10883, 8303, 2453), "host": (586, 0, 611)},
}

# the estimate's rows, as fit-diff.out printed them (est column; delta is est - fit)
EST_ROWS: dict[str, dict[str, tuple[int, int, int]]] = {
    "Qwen3-Coder-Next": {"vram": (17816, 9367, 2374), "host": (18827, 0, 0)},
    "Qwen3.6-35B-A3B": {"vram": (19399, 2917, 1940), "host": (515, 0, 0)},
    "Qwen3.8-27B": {"vram": (18883, 3631, 970), "host": (834, 0, 0)},
    "gpt-oss-20b": {"vram": (10884, 8303, 1571), "host": (587, 0, 0)},
}


def load_script() -> Any:
    spec = importlib.util.spec_from_file_location("fit_diff", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit_diff = load_script()


def fit_text(model: str) -> str:
    return (FIT_DIR / f"{model}.fit.txt").read_text()


def tables(model: str) -> dict[str, Any]:
    return json.loads((FIT_DIR / f"{model}.tables.json").read_text())


def layer_kinds(table: dict[str, Any]) -> list[str]:
    """The reader's rule: an ssm_* tensor makes a block recurrent, else attn_q/k/v/qkv makes it attention."""
    kinds = ["other"] * table["n_layer"]
    for name in table["tensors"]:
        m = re.match(r"blk\.(\d+)\.([^.]+)", name)
        if m is None:
            continue
        i, comp = int(m[1]), m[2]
        if comp.startswith("ssm_"):
            kinds[i] = "recurrent"
        elif comp in ("attn_q", "attn_k", "attn_v", "attn_qkv") and kinds[i] != "recurrent":
            kinds[i] = "attention"
    return kinds


def sparse_from_table(path: Path, table: dict[str, Any]) -> Path:
    """A GGUF the reader reads as the dumped file: the same tensor bytes by name, the same keys."""
    kv = {k: v for k, v in table["kv"].items() if k != "block_count"} # the writer adds it
    return write_sparse(path, table["arch"], kinds=layer_kinds(table), tensors=table["tensors"], kv=kv,
                        n_vocab=table["n_vocab"])


@pytest.fixture(scope="module")
def deployed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Placement]:
    """The deployed engines and models over sparse copies of the deployed weights."""
    root = tmp_path_factory.mktemp("deployed")
    (root / "models").mkdir()
    # the 27B's mmproj (F16, 927606912 B on disk): one tensor for its data section, less the header
    proj = write_sparse(root / "mmproj.gguf", "clip", kinds=[], tensors={"v.patch_embd.weight": mib(884.6)})
    for model, (engine, args) in DEPLOYED.items():
        weights = sparse_from_table(root / f"{model}.gguf", tables(model))
        extra = {"model": str(weights), **({"mmproj": str(proj)} if model == "Qwen3.8-27B" else {})}
        tomlw.write(root / "models" / f"{model}.toml",
                    {"engine": engine, "gpus": [0], "instances": 1, "args": {**extra, **args}})
    tomlw.write(root / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {
            "vulkan": {"type": "llama.cpp", "binary": "/opt/llama/vulkan/bin/llama-server",
                       "vulkan_devices": [1], "defaults": {"jinja": True}},
            "rocm": {"type": "llama.cpp", "binary": "/opt/llama/rocm/bin/llama-server",
                     "defaults": {"jinja": True}},
        },
    })
    config = load_config(str(root / "router.toml"))
    return config, Placement.from_config(config, 2)


def run_diff(deployed: tuple[Any, Placement], model: str) -> Any:
    config, placement = deployed
    return fit_diff.diff_model(model, config, placement, lambda argv, env: fit_text(model))


def deployed_estimate(deployed: tuple[Any, Placement], model: str) -> Estimate:
    return estimate(model, deployed[0])


# ---------------------------------------------------------------------------
# the rebuilt files and the recorded runs belong together
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_sparse_file_reads_as_the_dumped_header(tmp_path: Path, model: str) -> None:
    """The rebuild is exact: every tensor's bytes by name, the block kinds, the token count."""
    from footprint.gguf_meta import read_gguf_meta

    table = tables(model)
    meta = read_gguf_meta(sparse_from_table(tmp_path / "w.gguf", table))
    assert meta.tensor_bytes == table["tensors"]
    assert meta.layer_kinds == layer_kinds(table)
    assert meta.n_tokens == table["n_vocab"] and meta.n_layer == table["n_layer"]
    assert all(meta.arch_kv[f"{table['arch']}.{k}"] == v for k, v in table["kv"].items())


@pytest.mark.parametrize("model", MODELS)
def test_the_config_reproduces_the_recorded_argv_and_env(deployed: tuple[Any, Placement], model: str) -> None:
    """The deployed [args] give llama-fit-params the argv the fixture's header recorded, under the same masks."""
    config, placement = deployed
    header, env_line = fit_text(model).splitlines()[:2]
    recorded = shlex.split(header.removeprefix("# "))
    argv, _ = fit_diff.fit_argv(model, config)
    path = argv.index("--model") + 1
    assert argv[:path] == recorded[:path] and argv[path + 1:] == recorded[path + 1:]
    assert Path(argv[path]).name == f"{model}.gguf"
    assert Path(recorded[path]).suffix == ".gguf"
    assert recorded[0] == argv[0] # the fit binary beside the engine's llama-server
    # the box's own ROCR_VISIBLE_DEVICES (a GPU id) rides in from the environment, not the config
    env = {k: v for k, v in (kv.split("=", 1) for kv in env_line.removeprefix("# env: ").split())
           if k != "ROCR_VISIBLE_DEVICES"}
    got = fit_diff.fit_env(model, placement)
    assert {k: got[k] for k in env} == env


# ---------------------------------------------------------------------------
# the estimate against the fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_weights_and_kv_match_the_fit(deployed: tuple[Any, Placement], model: str) -> None:
    """Weights and KV, device and host, within 1 MiB of what the fit projected for the deployed file."""
    md = run_diff(deployed, model)
    assert md.error is None and md.fit is not None and not md.fit.no_oracle
    rows = {(r.tier, r.term): r for r in md.rows}
    assert len(rows) == 6
    for tier in ("vram", "host"):
        weights, kv, _ = FIT_ROWS[model][tier]
        assert rows[tier, "weights"].fit_mib == weights and rows[tier, "kv"].fit_mib == kv
        assert abs(rows[tier, "weights"].delta_mib) <= TOL, (model, tier, rows[tier, "weights"])
        assert abs(rows[tier, "kv"].delta_mib) <= TOL, (model, tier, rows[tier, "kv"])


@pytest.mark.parametrize("model", MODELS)
def test_the_diff_is_fit_diff_outs(deployed: tuple[Any, Placement], model: str) -> None:
    """Every row of the run's diff, compute included: the fit's numbers and the estimate's, as printed."""
    md = run_diff(deployed, model)
    rows = {(r.tier, r.term): r for r in md.rows}
    for tier in ("vram", "host"):
        for term, fit_mib, est_mib in zip(("weights", "kv", "compute"), FIT_ROWS[model][tier],
                                          EST_ROWS[model][tier]):
            assert rows[tier, term].fit_mib == fit_mib, (model, tier, term)
            assert rows[tier, term].est_mib == pytest.approx(est_mib, abs=0.5), (model, tier, term)


@pytest.mark.parametrize("model,n_vocab,ub", [("Qwen3-Coder-Next", 151936, 4096), ("Qwen3.6-35B-A3B", 248320, 2048),
                                              ("Qwen3.8-27B", 248320, 1024), ("gpt-oss-20b", 201088, 2048)])
def test_compute_is_the_crude_rule_and_under_the_fit(deployed: tuple[Any, Placement], model: str, n_vocab: int,
                                                     ub: int) -> None:
    """n_ubatch x n_vocab x 4 B, as stated; the fit's compute is 10% to 56% above it (fit-diff.out)."""
    e = deployed_estimate(deployed, model)
    t = e.term("compute", "vram")
    assert t.mib == pytest.approx(ub * n_vocab * 4 / MiB)
    fit = FIT_ROWS[model]["vram"][2]
    assert 0.5 * fit < t.mib < fit
    assert e.term("compute", "host").mib is None # the fit's Host compute (178 to 1664 MiB) is not estimated


def test_swa_and_hybrid_layers_of_the_deployed_files(deployed: tuple[Any, Placement]) -> None:
    """gpt-oss-20b writes a 128 window and no pattern: the 12 even layers are SWA, the other 12 full. The
    hybrids read their full-attention layers off the tensors: the MTP block counts only for the draft."""
    oss = deployed_estimate(deployed, "gpt-oss-20b")
    assert oss.term("kv_swa", "vram").inputs["layers"] == list(range(0, 24, 2))
    assert oss.term("kv_full", "vram").inputs["layers"] == list(range(1, 24, 2))
    assert oss.term("kv_recurrent", "vram").mib == 0
    coder = deployed_estimate(deployed, "Qwen3-Coder-Next")
    assert len(coder.term("kv_full", "vram").inputs["layers"]) == 12
    assert len(coder.term("kv_recurrent", "vram").inputs["layers"]) == 36
    assert coder.term("kv_swa", "vram").mib == 0


def test_terms_the_fit_was_not_given_are_pinned_to_the_printed_estimate(deployed: tuple[Any, Placement]) -> None:
    """llama-fit-params takes no spec-type, md or mmproj, so the MTP block, its KV and the 27B's mmproj have no
    oracle row: fit-diff.out lists them est-only. Pinned to those numbers, not verified against a fit."""
    e35 = deployed_estimate(deployed, "Qwen3.6-35B-A3B")
    assert e35.term("mtp", "vram").mib == pytest.approx(472, abs=0.5)
    assert e35.term("mtp", "mapped").mib == 0
    assert e35.term("kv_draft", "vram").mib == pytest.approx(490, abs=0.5)

    e27 = deployed_estimate(deployed, "Qwen3.8-27B")
    assert e27.term("mtp", "vram").mib == pytest.approx(228, abs=0.5)
    assert e27.term("mtp", "mapped").mib == 0
    assert e27.term("kv_draft", "vram").mib == pytest.approx(208, abs=0.5)
    assert e27.term("mmproj", "host").mib == pytest.approx(885, abs=1.0) # no-mmproj-offload
    assert [t.tier for t in e27.terms if t.name == "mmproj"] == ["host"] # one term, on the tier offload picks

    for model in ("Qwen3-Coder-Next", "gpt-oss-20b"):
        e = deployed_estimate(deployed, model)
        assert e.term("mtp", "vram").mib == 0 and e.term("kv_draft", "vram").mib == 0
