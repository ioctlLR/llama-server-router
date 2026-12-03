"""
P3-4 footprint estimator: ``src/footprint/estimate.py``

``estimate(model_id, config) -> Estimate`` projects a model's footprint as a
sum of terms, one per row of ``docs/scheduler-budgets.md``'s table, per tier
(``vram`` / ``host`` / ``mapped``), each with its rule, source and inputs.

The three llama.cpp models are reproduced against their fit oracle,
``tests/fixtures/fit/<model>.fit.txt`` (``llama-fit-params`` on the empty card
with the preset's args; its ``memory breakdown`` splits device MiB into
model + context + compute and the host's into model + compute), from sparse
GGUFs (``core/gguf_sparse.py``) carrying each model's real hparams, layer
pattern and tensor bytes: the 35B-A3B's and Coder-Next's bytes read off the
files on this box, the 27B's (an IQ3_S-mtp no longer on disk) from Andrew's
hand-checked reconciliation (11548.1 MiB of tensors, 388.4 of them
``token_embd``, 332.3 the MTP block).

Tolerance: weights and KV within 1 MiB of the fit (it prints integer MiB; the
KV's last few tenths are llama.cpp's own rounding). Compute is a stated crude
rule (the f32 logits of one ubatch), pinned to the rule here; the fit shows
its error (27B -4%, 35B-A3B -30%, Coder-Next -15%), which is P3-7's to diff.

| model | fit device (model / context / compute) | fit host (model / compute) |
|---|---|---|
| Qwen3.8-27B (dense FFN, 3:1 hybrid, IQ3_S-mtp) | 10827 / 13734 / 1010 | 388 / 301 |
| Qwen3.6-35B-A3B (MoE, 3:1) | 19399 / 4340 / 2753 | 515 / 553 |
| Qwen3-Coder-Next (MoE, 3:1, n-cpu-moe 26) | 17816 / 9366 / 2808 | 18827 / 1600 |
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from config import load_config
from core import tomlw
from core.gguf_sparse import MiB, mib, write_sparse
from footprint.estimate import CACHE_TYPE_BYTES, TERM_NAMES, Estimate, cache_type_bytes, estimate

pytestmark = pytest.mark.unit

FIT_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "fit"
TOL = 1.0 # MiB, weights and KV against the fit


# ---------------------------------------------------------------------------
# the fit oracle
# ---------------------------------------------------------------------------


def fit_breakdown(model: str) -> dict[str, dict[str, int]]:
    """The fit's memory breakdown: {"device": {model, context, compute}, "host": {model, compute}}."""
    text = (FIT_DIR / f"{model}.fit.txt").read_text()
    dev = re.search(r"\|\s+-\s+(?:Vulkan|ROCm)0 .*?\(\s*\d+ =\s*(\d+) \+\s*(\d+) \+\s*(\d+)\)", text)
    host = re.search(r"\|\s+-\s+Host\s+\|\s+\d+ =\s*(\d+) \+\s*(\d+) \+\s*(\d+)", text)
    assert dev and host, model
    return {"device": dict(zip(("model", "context", "compute"), map(int, dev.groups()))),
            "host": dict(zip(("model", "context", "compute"), map(int, host.groups())))}


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def hybrid_kinds(n_main: int, nextn: int = 0) -> list[str]:
    """Qwen's 3:1 pattern (every 4th block full attention) plus trailing MTP blocks (full attention)."""
    return ["attention" if (i + 1) % 4 == 0 else "recurrent" for i in range(n_main)] + ["attention"] * nextn


def spread(total: int, names: list[str]) -> dict[str, int]:
    """total bytes over the names in aligned parts, the remainder on the last."""
    part = total // len(names) // 32 * 32
    out = {n: part for n in names}
    out[names[-1]] += total - part * len(names)
    return out


def qwen_kv(*, n_head: int, n_head_kv: int, embd: int, inner: int, v_heads: int, nextn: int = 0,
            experts: int | None = None) -> dict[str, Any]:
    kv: dict[str, Any] = {
        "context_length": 262144, "embedding_length": embd,
        "attention.head_count": n_head, "attention.head_count_kv": n_head_kv,
        "attention.key_length": 256, "attention.value_length": 256,
        "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16,
        "ssm.time_step_rank": v_heads, "ssm.inner_size": inner, "full_attention_interval": 4,
    }
    if nextn:
        kv["nextn_predict_layers"] = nextn
    if experts:
        kv["expert_count"] = experts
        kv["expert_used_count"] = 8
    return kv


def write_27b(path: Path) -> Path:
    """Qwen3.8-27B, the fit's IQ3_S-mtp: 64 blocks + 1 MTP, 16 full attention outside it."""
    kinds = hybrid_kinds(64, nextn=1)
    tensors = {"token_embd.weight": mib(388.4), "output.weight": mib(1000.0),
               "blk.64.attn_q.weight": mib(332.3)}
    tensors.update(spread(mib(11548.1 - 388.4 - 332.3 - 1000.0), [f"blk.{i}.ffn_up.weight" for i in range(64)]))
    return write_sparse(path, "qwen35", kinds=kinds, tensors=tensors, n_vocab=248320,
                        kv=qwen_kv(n_head=24, n_head_kv=4, embd=5120, inner=6144, v_heads=48, nextn=1))


def write_35b(path: Path) -> Path:
    """Qwen3.6-35B-A3B: 40 blocks + 1 MTP (with its own experts), 10 full attention outside it."""
    kinds = hybrid_kinds(40, nextn=1)
    per_layer = [498 if i in (34, 38, 39) else 432 for i in range(40)]
    tensors = {"token_embd.weight": 540344320, "output.weight": 417177600,
               "blk.40.ffn_up_exps.weight": mib(432.0),
               "blk.40.nextn.eh_proj.weight": 495302656 - mib(432.0)}
    tensors.update({f"blk.{i}.ffn_up_exps.weight": mib(x) for i, x in enumerate(per_layer)})
    tensors.update(spread(2014669312 - 417177600, [f"blk.{i}.ffn_gate_inp.weight" for i in range(40)]))
    return write_sparse(path, "qwen35moe", kinds=kinds, tensors=tensors, n_vocab=248320,
                        kv=qwen_kv(n_head=16, n_head_kv=2, embd=2048, inner=4096, v_heads=32, nextn=1,
                                   experts=256))


def write_coder_next(path: Path) -> Path:
    """Qwen3-Coder-Next: 48 blocks, 12 full attention, 712 MiB of routed experts per block."""
    kinds = hybrid_kinds(48)
    tensors = {"token_embd.weight": 330612736, "output.weight": 255252480}
    tensors.update({f"blk.{i}.ffn_up_exps.weight": 746586112 for i in range(48)})
    tensors.update(spread(2256536576 - 255252480, [f"blk.{i}.ffn_up_shexp.weight" for i in range(48)]))
    return write_sparse(path, "qwen3next", kinds=kinds, tensors=tensors, n_vocab=151936,
                        kv=qwen_kv(n_head=16, n_head_kv=2, embd=2048, inner=4096, v_heads=32, experts=512))


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("weights")
    return {"27b": write_27b(d / "27b.gguf"), "35b": write_35b(d / "35b.gguf"),
            "coder": write_coder_next(d / "coder.gguf")}


def configure(tmp_path: Path, models: dict[str, dict[str, Any]], defaults: dict[str, Any] | None = None) -> Any:
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    for mid, body in models.items():
        tomlw.write(tmp_path / "models" / f"{mid}.toml", body)
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": {"vk": {"type": "llama.cpp", "binary": "/bin/llama-server", "defaults": defaults or {"jinja": True}},
                    "strata": {"type": "strata", "venv": "/opt/strata/.venv"}},
    })
    return load_config(str(tmp_path / "router.toml"))


def llama(model: Path, **args: Any) -> dict[str, Any]:
    """A llama.cpp model file; np = 1 unless the case sets the slots (np unset needs kv-unified-per-slot)."""
    if "np" not in args and "kv-unified-per-slot" not in args:
        args["np"] = 1
    return {"engine": "vk", "args": {"model": str(model), **args}}


# the fit runs' argv, as preset keys (tests/fixtures/fit/*.fit.txt, first line). These are the
# fixtures' own recorded args and, for the 27B, the benchmark-era IQ3_S-mtp's tensor bytes: the key's
# numbers and the fixtures agree with each other for that file and preset. They are deliberately NOT
# the deployed presets (/opt's 27B is now a Q5_K_M at c 100000, np 2; the 35B-A3B at c 250000, np 5),
# which have no fit fixture yet: producing one is a hardware step (P3-7).
FIT_ARGS = {
    "27b": {"fa": "on", "b": 4096, "ub": 1024, "c": 400000, "np": 3, "ctk": "q8_0", "ctkd": "q8_0",
            "ctv": "q8_0", "ctvd": "q8_0"},
    "35b": {"fa": "on", "b": 4096, "ub": 2048, "c": 400000, "np": 3, "ctk": "q8_0", "ctv": "q8_0"},
    "coder": {"fa": "on", "n-cpu-moe": 26, "b": 4096, "ub": 4096, "t": 16, "c": 393216, "np": 2, "lm": "none"},
}
FIT_NAMES = {"27b": "Qwen3.8-27B", "35b": "Qwen3.6-35B-A3B", "coder": "Qwen3-Coder-Next"}


def fit_estimate(tmp_path: Path, weights: dict[str, Path], key: str) -> Estimate:
    config = configure(tmp_path, {FIT_NAMES[key]: llama(weights[key], **FIT_ARGS[key])})
    return estimate(FIT_NAMES[key], config)


def host_side(e: Estimate, name: str) -> float:
    """A term's MiB on the host side, whichever of host / mapped it landed on."""
    return sum(t.mib or 0.0 for t in e.terms if t.name == name and t.tier in ("host", "mapped"))


def kv_total(e: Estimate) -> float:
    return sum(e.term(n, "vram").mib for n in ("kv_full", "kv_swa", "kv_recurrent", "kv_draft"))


# ---------------------------------------------------------------------------
# the three llama.cpp models against the fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["27b", "35b", "coder"])
def test_weights_match_the_fit(tmp_path: Path, weights: dict[str, Path], key: str) -> None:
    """Device model = tensor bytes - token_embd (host) - the MTP blocks (not loaded) - n-cpu-moe experts (host)."""
    e = fit_estimate(tmp_path, weights, key)
    fit = fit_breakdown(FIT_NAMES[key])
    device = e.term("dense_weights", "vram").mib + e.term("experts", "vram").mib + e.term("mtp", "vram").mib
    host = host_side(e, "dense_weights") + host_side(e, "experts")
    assert device == pytest.approx(fit["device"]["model"], abs=TOL)
    assert host == pytest.approx(fit["host"]["model"], abs=TOL)


def test_weights_by_term(tmp_path: Path, weights: dict[str, Path]) -> None:
    """Hand-computed, per term (MiB)."""
    e27 = fit_estimate(tmp_path / "27", weights, "27b")
    assert e27.term("dense_weights", "vram").mib == pytest.approx(11548.1 - 388.4 - 332.3, abs=0.01)
    assert e27.term("dense_weights", "mapped").mib == pytest.approx(388.4, abs=0.01) # mmap: the default load mode
    assert e27.term("experts", "vram").mib == 0
    assert e27.term("mtp", "vram").mib == 0 # no spec-type draft-mtp in the fit's argv
    assert e27.term("mtp", "mapped").mib == 0

    e35 = fit_estimate(tmp_path / "35", weights, "35b")
    assert e35.term("experts", "vram").mib == pytest.approx(17478.0, abs=0.01) # not the MTP block's 432
    assert e35.term("experts", "mapped").mib == 0

    coder = fit_estimate(tmp_path / "coder", weights, "coder")
    assert coder.term("experts", "vram").mib == pytest.approx(22 * 712.0, abs=0.01)
    assert coder.term("experts", "host").mib == pytest.approx(26 * 712.0, abs=0.01) # lm none: read in, anon
    assert coder.term("dense_weights", "host").mib == pytest.approx(330612736 / MiB, abs=0.01)
    assert coder.term("experts", "vram").inputs["n_cpu_moe"] == 26


@pytest.mark.parametrize("key", ["27b", "35b", "coder"])
def test_kv_matches_the_fit(tmp_path: Path, weights: dict[str, Path], key: str) -> None:
    e = fit_estimate(tmp_path, weights, key)
    assert kv_total(e) == pytest.approx(fit_breakdown(FIT_NAMES[key])["device"]["context"], abs=TOL)


def test_kv_by_term(tmp_path: Path, weights: dict[str, Path]) -> None:
    """
    Hand-computed. cells: pad256(400000) = 400128, three streams of 133376; 393216 is already a multiple.
    27B: 16 x 4 x (256 + 256) x 34/32 B x 400128 = 13285.5 MiB; 48 x 3 x 817152 x 4 B = 448.875 MiB
         (n_embd_r = 3 x (6144 + 2 x 16 x 128) = 30720, n_embd_s = 128 x 6144 = 786432)
    35B: 10 x 2 x 512 x 34/32 x 400128 = 4151.72; 30 x 3 x 548864 x 4 = 188.4375
         (n_embd_r = 3 x (4096 + 4096) = 24576, n_embd_s = 524288)
    Coder-Next: 12 x 2 x 512 x 2 B (f16) x 393216 = 9216.0; 36 x 2 x 548864 x 4 = 150.75
    """
    e27 = fit_estimate(tmp_path / "27", weights, "27b")
    assert e27.term("kv_full", "vram").mib == pytest.approx(16 * 4 * 512 * 34 / 32 * 400128 / MiB)
    assert e27.term("kv_full", "vram").mib == pytest.approx(13285.5, abs=0.05)
    assert e27.term("kv_recurrent", "vram").mib == pytest.approx(448.875)
    assert e27.term("kv_swa", "vram").mib == 0
    assert e27.term("kv_draft", "vram").mib == 0
    full = e27.term("kv_full", "vram").inputs
    assert full["layers"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63] # not block 64 (MTP)
    assert full["cells"] == 400128
    rec = e27.term("kv_recurrent", "vram").inputs
    assert len(rec["layers"]) == 48 and rec["parallel"] == 3 and rec["state_bytes"] == 817152 * 4

    e35 = fit_estimate(tmp_path / "35", weights, "35b")
    assert e35.term("kv_full", "vram").mib == pytest.approx(4151.72, abs=0.01)
    assert e35.term("kv_recurrent", "vram").mib == pytest.approx(188.4375)
    assert 40 not in e35.term("kv_full", "vram").inputs["layers"]

    coder = fit_estimate(tmp_path / "coder", weights, "coder")
    assert coder.term("kv_full", "vram").mib == pytest.approx(9216.0)
    assert coder.term("kv_recurrent", "vram").mib == pytest.approx(150.75)


def test_hybrid_is_not_four_times_high(tmp_path: Path, weights: dict[str, Path]) -> None:
    """The uniform n_layer x n_kv_head formula over all 65 blocks would give the 27B ~3.9x the fit's KV."""
    e = fit_estimate(tmp_path, weights, "27b")
    fit = fit_breakdown("Qwen3.8-27B")["device"]["context"]
    uniform = 65 * 4 * 512 * 34 / 32 * 400128 / MiB
    assert uniform > 3.5 * fit
    assert kv_total(e) < 1.01 * fit


@pytest.mark.parametrize("key,n_vocab", [("27b", 248320), ("35b", 248320), ("coder", 151936)])
def test_compute_is_the_stated_crude_rule(tmp_path: Path, weights: dict[str, Path], key: str, n_vocab: int) -> None:
    """n_ubatch x n_vocab x 4 B, pinned to the rule; within a factor 1.5 of the fit, whose error P3-7 shows."""
    e = fit_estimate(tmp_path, weights, key)
    t = e.term("compute", "vram")
    assert t.mib == pytest.approx(FIT_ARGS[key]["ub"] * n_vocab * 4 / MiB)
    assert t.inputs["n_ubatch"] == FIT_ARGS[key]["ub"] and t.inputs["n_vocab"] == n_vocab
    assert "crude" in t.rule
    fit = fit_breakdown(FIT_NAMES[key])["device"]["compute"]
    assert fit / 1.5 < t.mib < fit * 1.5
    host = e.term("compute", "host")
    assert host.mib is None # not estimated
    assert host in e.unknown("host")


@pytest.mark.parametrize("key", ["27b", "35b", "coder"])
def test_device_total_against_the_fit(tmp_path: Path, weights: dict[str, Path], key: str) -> None:
    """The known VRAM terms sum to the fit's projection less the compute rule's error; misc is unknown."""
    e = fit_estimate(tmp_path, weights, key)
    fit = fit_breakdown(FIT_NAMES[key])["device"]
    known = e.total("vram") - e.term("compute", "vram").mib
    assert known == pytest.approx(fit["model"] + fit["context"], abs=2 * TOL)
    assert [t.name for t in e.unknown("vram")] == ["misc"]


# ---------------------------------------------------------------------------
# the shape P3-6 and P3-7 read
# ---------------------------------------------------------------------------


def llama_shape(host_tier: str, mmproj_tier: str = "vram") -> set[tuple[str, str]]:
    return {("dense_weights", "vram"), ("dense_weights", host_tier), ("experts", "vram"), ("experts", host_tier),
            ("mtp", "vram"), ("mtp", host_tier), ("mmproj", mmproj_tier), ("kv_full", "vram"), ("kv_swa", "vram"),
            ("kv_recurrent", "vram"), ("kv_draft", "vram"), ("compute", "vram"), ("compute", "host"),
            ("misc", "vram")}


@pytest.mark.parametrize("key,host_tier", [("27b", "mapped"), ("35b", "mapped"), ("coder", "host")])
def test_every_llama_estimate_has_the_same_terms(tmp_path: Path, weights: dict[str, Path], key: str,
                                                 host_tier: str) -> None:
    e = fit_estimate(tmp_path, weights, key)
    keys = [(t.name, t.tier) for t in e.terms]
    assert len(keys) == len(set(keys))
    assert set(keys) == llama_shape(host_tier)
    assert e.engine == "llama.cpp" and e.model == FIT_NAMES[key]
    for t in e.terms:
        assert t.name in TERM_NAMES
        assert t.rule and t.source
        assert t.mib is None or t.mib >= 0


def test_to_dict_is_json(tmp_path: Path, weights: dict[str, Path]) -> None:
    e = fit_estimate(tmp_path, weights, "35b")
    d = json.loads(json.dumps(e.to_dict()))
    assert d["model"] == "Qwen3.6-35B-A3B" and d["engine"] == "llama.cpp"
    assert d["totals"]["vram"] == pytest.approx(e.total("vram"))
    assert d["unknown"]["vram"] == ["misc"]
    assert {(t["name"], t["tier"]) for t in d["terms"]} == llama_shape("mapped")


def test_cache_type_bytes() -> None:
    assert cache_type_bytes(None) == 2.0
    assert cache_type_bytes("q8_0") == 34 / 32
    assert cache_type_bytes("Q8_0") == 34 / 32
    assert cache_type_bytes("q4_0") == 18 / 32
    assert CACHE_TYPE_BYTES["f32"] == 4.0
    with pytest.raises(ValueError, match="q3_k"):
        cache_type_bytes("q3_k")


# ---------------------------------------------------------------------------
# the preset's knobs
# ---------------------------------------------------------------------------


def test_mtp_draft_loads_the_nextn_block_and_its_kv(tmp_path: Path, weights: dict[str, Path]) -> None:
    """
    spec-type naming draft-mtp loads the MTP block as its own draft context: its weights, and one
    full-attention layer of KV at ctkd/ctvd over the main context's cells
    (common_base_params_to_speculative: same n_ctx and slots).
    27B: 1 x 4 x 512 x 34/32 x 400128 = 830.34 MiB; 35B with f16 draft cache: 1 x 2 x 512 x 2 x 400128 = 781.5.
    """
    e27 = estimate("m", configure(tmp_path / "27", {"m": llama(weights["27b"], **FIT_ARGS["27b"],
                                                                **{"spec-type": "ngram-mod,draft-mtp"})}))
    assert e27.term("mtp", "vram").mib == pytest.approx(332.3, abs=0.01)
    assert e27.term("kv_draft", "vram").mib == pytest.approx(4 * 512 * 34 / 32 * 400128 / MiB)
    assert e27.term("kv_full", "vram").mib == pytest.approx(13285.5, abs=0.05) # unchanged

    e35 = estimate("m", configure(tmp_path / "35", {"m": llama(weights["35b"], **FIT_ARGS["35b"],
                                                                **{"spec-type": "draft-mtp"})}))
    assert e35.term("mtp", "vram").mib == pytest.approx(495302656 / MiB) # its experts included
    assert e35.term("experts", "vram").mib == pytest.approx(17478.0, abs=0.01)
    assert e35.term("kv_draft", "vram").mib == pytest.approx(2 * 512 * 2 * 400128 / MiB)

    no_mtp = estimate("m", configure(tmp_path / "ng", {"m": llama(weights["27b"], **FIT_ARGS["27b"],
                                                                   **{"spec-type": "ngram-mod"})}))
    assert no_mtp.term("mtp", "vram").mib == 0 and no_mtp.term("kv_draft", "vram").mib == 0


def test_draft_model_file(tmp_path: Path, weights: dict[str, Path]) -> None:
    """A separate draft model (md): its tensor bytes (its token_embd on the host, like the main model's), and its
    own attention layers' KV at ctkd/ctvd over the main context's cells."""
    draft = write_sparse(tmp_path / "draft.gguf", "llama", kinds=["attention"] * 4,
                         tensors={"token_embd.weight": mib(100.0), "output.weight": mib(50.0)},
                         kv={"attention.head_count": 16, "attention.head_count_kv": 8, "embedding_length": 2048,
                             "attention.key_length": 128, "attention.value_length": 128})
    e = estimate("m", configure(tmp_path, {"m": llama(weights["35b"], **FIT_ARGS["35b"],
                                                      **{"md": str(draft), "spec-type": "draft-simple",
                                                         "ctkd": "q8_0", "ctvd": "q8_0"})}))
    assert e.term("mtp", "vram").mib == pytest.approx(50.0 + 4 * 32 / MiB, abs=0.001)
    assert e.term("mtp", "mapped").mib == pytest.approx(100.0)
    # 4 layers x 8 x (128 + 128) x 34/32 x 400128 cells
    assert e.term("kv_draft", "vram").mib == pytest.approx(4 * 8 * 256 * 34 / 32 * 400128 / MiB)


def test_kv_sharing_draft_model(tmp_path: Path, weights: dict[str, Path]) -> None:
    """Gemma 4's MTP assistant (md, arch gemma4-assistant) reads the main model's KV: its tensors
    count, its layers add no KV (the deployed drafter's header, 4 blocks, 2026-10-22)."""
    draft = write_sparse(tmp_path / "mtp.gguf", "gemma4-assistant", kinds=["attention"] * 4,
                         tensors={"token_embd.weight": mib(272.0), "output.weight": mib(200.0)},
                         kv={"attention.head_count": 32, "attention.head_count_kv": [16, 16, 16, 4],
                             "embedding_length": 1024, "attention.key_length": 512, "attention.value_length": 512,
                             "attention.key_length_swa": 256, "attention.value_length_swa": 256,
                             "attention.sliding_window": 1024,
                             "attention.sliding_window_pattern": [True, True, True, False],
                             "attention.shared_kv_layers": 4})
    args = {**FIT_ARGS["35b"], "spec-type": "ngram-mod,draft-mtp", "ctkd": "q8_0", "ctvd": "q8_0"}
    alone = estimate("m", configure(tmp_path / "alone", {"m": llama(weights["35b"], **args)}))
    e = estimate("m", configure(tmp_path / "md", {"m": llama(weights["35b"], **args, md=str(draft))}))
    assert e.term("mtp", "vram").mib - alone.term("mtp", "vram").mib == pytest.approx(200.0 + 4 * 32 / MiB, abs=0.001)
    assert e.term("mtp", "mapped").mib == pytest.approx(272.0)
    kv = e.term("kv_draft", "vram")
    assert kv.mib == 0 and kv.inputs["shared"] and kv.inputs["layers"] == [0, 1, 2, 3]
    assert "reads the main model's KV" in kv.rule


def test_cells_follow_the_slots(tmp_path: Path, weights: dict[str, Path]) -> None:
    """
    c set: pad256(c), one unified stream or np streams of pad256(c // np).
    c unset with kv-unified-per-slot: np x per-slot. np unset: 4 unified slots.
    Coder-Next per cell: 12 x 2 x 512 x 2 B = 24576 B of full-attention KV.
    """
    per_cell = 12 * 2 * 512 * 2
    cases = [
        ({"c": 100000, "np": 3}, 3 * 33536, 3), # 100096 // 3 = 33365 -> 33536
        ({"c": 100000, "np": 3, "kvu": True, "kv-unified-per-slot": 30000}, 100096, 3),
        ({"np": 2, "kvu": True, "kv-unified-per-slot": 200000}, 400128, 2),
        ({"kv-unified-per-slot": 1000}, 4096, 4),
        ({"np": 1}, 262144, 1), # c unset: the training context
    ]
    for i, (args, cells, slots) in enumerate(cases):
        e = estimate("m", configure(tmp_path / str(i), {"m": llama(weights["coder"], **args)}))
        assert e.term("kv_full", "vram").inputs["cells"] == cells, args
        assert e.term("kv_full", "vram").mib == pytest.approx(per_cell * cells / MiB), args
        assert e.term("kv_recurrent", "vram").mib == pytest.approx(36 * slots * 548864 * 4 / MiB), args


def test_dense_transformer_kv(tmp_path: Path) -> None:
    """Every block full attention, per-layer n_head_kv: Σ 8,8,4,4 x (128 + 128) x 2 B x 8192 = 96 MiB."""
    w = write_sparse(tmp_path / "dense.gguf", "llama", kinds=["attention"] * 4, n_vocab=1000,
                     tensors={"token_embd.weight": mib(10.0), "blk.0.ffn_up.weight": mib(20.0)},
                     kv={"attention.head_count": 16, "attention.head_count_kv": [8, 8, 4, 4],
                         "embedding_length": 2048, "attention.key_length": 128, "attention.value_length": 128,
                         "context_length": 8192})
    e = estimate("m", configure(tmp_path, {"m": llama(w, c=8192, np=1)}))
    assert e.term("kv_full", "vram").mib == pytest.approx(24 * 256 * 2 * 8192 / MiB)
    assert e.term("kv_full", "vram").mib == pytest.approx(96.0)
    assert e.term("kv_recurrent", "vram").mib == 0
    # no output.weight: token_embd's 10 MiB is also the device's tied output layer
    assert e.term("dense_weights", "vram").mib == pytest.approx(20.0 + 10.0 + 4 * 32 / MiB)
    assert e.term("compute", "vram").mib == pytest.approx(512 * 1000 * 4 / MiB) # ub default 512


def test_tied_embeddings_are_duplicated_on_the_device(tmp_path: Path) -> None:
    """
    No output.weight: llama.cpp creates the output layer from token_embd with TENSOR_DUPLICATED
    (src/models/llama.cpp:45), and the loader allocates the copy in the offloaded output's buffer
    (src/llama-model-loader.cpp:1371-1386): token_embd counts on the host (input) and on the device.
    """
    kv = {"attention.head_count": 8, "attention.head_count_kv": 8, "embedding_length": 1024,
          "attention.key_length": 128, "attention.value_length": 128}
    tensors = {"token_embd.weight": mib(100.0), "blk.0.ffn_up.weight": mib(40.0)}
    tied = write_sparse(tmp_path / "tied.gguf", "llama", kinds=["attention"] * 2, tensors=tensors, kv=kv)
    untied = write_sparse(tmp_path / "untied.gguf", "llama", kinds=["attention"] * 2, kv=kv,
                          tensors={**tensors, "output.weight": mib(100.0)})
    config = configure(tmp_path, {"t": llama(tied, c=4096), "u": llama(untied, c=4096)})
    t, u = estimate("t", config), estimate("u", config)
    markers = 2 * 32 / MiB
    assert t.term("dense_weights", "vram").mib == pytest.approx(40.0 + 100.0 + markers)
    assert t.term("dense_weights", "vram").inputs["tied_output_bytes"] == mib(100.0)
    assert t.term("dense_weights", "mapped").mib == pytest.approx(100.0)
    assert u.term("dense_weights", "vram").mib == pytest.approx(40.0 + 100.0 + markers) # its own output.weight
    assert u.term("dense_weights", "vram").inputs["tied_output_bytes"] == 0
    assert u.term("dense_weights", "mapped").mib == pytest.approx(100.0)


def test_mtp_draft_layers_when_the_kinds_run_short(tmp_path: Path, weights: dict[str, Path]) -> None:
    """A layer_kinds shorter than block_count leaves the MTP block's kind unread: it counts as attention, as in the
    main loop, so its draft KV is kept while its weights count."""
    import dataclasses

    from footprint.gguf_meta import read_gguf_meta

    def short(path: str) -> Any:
        m = read_gguf_meta(path)
        return dataclasses.replace(m, layer_kinds=m.layer_kinds[:64])

    config = configure(tmp_path, {"m": llama(weights["27b"], **FIT_ARGS["27b"], **{"spec-type": "draft-mtp"})})
    e = estimate("m", config, read=short)
    assert e.term("kv_draft", "vram").inputs["layers"] == [64]
    assert e.term("kv_draft", "vram").mib == pytest.approx(4 * 512 * 34 / 32 * 400128 / MiB)
    assert e.term("mtp", "vram").mib == pytest.approx(332.3, abs=0.01)


def test_ctk_and_ctv_apply_to_k_and_v(tmp_path: Path) -> None:
    """K at q8_0 and V at f16: 2 layers x 4 x (128 x 34/32 + 128 x 2) x 4096."""
    w = write_sparse(tmp_path / "d.gguf", "llama", kinds=["attention"] * 2, tensors={},
                     kv={"attention.head_count": 8, "attention.head_count_kv": 4, "embedding_length": 1024,
                         "attention.key_length": 128, "attention.value_length": 128})
    e = estimate("m", configure(tmp_path, {"m": llama(w, c=4096, np=1, ctk="q8_0")}))
    assert e.term("kv_full", "vram").mib == pytest.approx(2 * 4 * (128 * 34 / 32 + 128 * 2) * 4096 / MiB)


def swa_model(tmp_path: Path, pattern: Any) -> Path:
    return write_sparse(tmp_path / "swa.gguf", "gemma3", kinds=["attention"] * 6, tensors={},
                        kv={"attention.head_count": 8, "attention.head_count_kv": 4, "embedding_length": 2048,
                            "attention.key_length": 256, "attention.value_length": 256,
                            "attention.sliding_window": 1024, "attention.sliding_window_pattern": pattern})


@pytest.mark.parametrize("pattern", [[True] * 5 + [False], 6])
def test_sliding_window_layers_are_capped(tmp_path: Path, pattern: Any) -> None:
    """
    Five SWA layers (bool array, True = SWA, or the int pattern 6: SWA when i % 6 < 5) and one full.
    c 32768, np 2, not unified, ub 512: streams of 16384; an SWA stream is pad256(min(16384, 1024 + 512))
    = 1536, so 3072 cells. Per cell per layer: 4 x 512 x 2 B = 4096 B.
    """
    e = estimate("m", configure(tmp_path, {"m": llama(swa_model(tmp_path, pattern), c=32768, np=2)}))
    assert e.term("kv_full", "vram").inputs["layers"] == [5]
    assert e.term("kv_full", "vram").mib == pytest.approx(4096 * 32768 / MiB) # 128 MiB
    assert e.term("kv_swa", "vram").inputs["layers"] == [0, 1, 2, 3, 4]
    assert e.term("kv_swa", "vram").inputs["cells"] == 3072
    assert e.term("kv_swa", "vram").mib == pytest.approx(5 * 4096 * 3072 / MiB) # 60 MiB


def test_sliding_window_unified_and_full(tmp_path: Path) -> None:
    """Unified, np 2: one stream, the window times the slots plus a ubatch: pad256(1024 x 2 + 512) = 2560."""
    w = swa_model(tmp_path, 6)
    e = estimate("m", configure(tmp_path / "u", {"m": llama(w, c=32768, np=2, kvu=True,
                                                           **{"kv-unified-per-slot": 16384})}))
    assert e.term("kv_swa", "vram").inputs["cells"] == 2560
    full = estimate("m", configure(tmp_path / "f", {"m": llama(w, c=32768, np=2, **{"swa-full": True})}))
    assert full.term("kv_swa", "vram").inputs["cells"] == 32768


def test_window_without_a_pattern_takes_the_arch_default(tmp_path: Path) -> None:
    """gpt-oss writes a 128 window and no pattern: llama.cpp's openai-moe.cpp alternates (pattern 2, even layers SWA)."""
    w = write_sparse(tmp_path / "oss.gguf", "gpt-oss", kinds=["attention"] * 4, tensors={},
                     kv={"attention.head_count": 64, "attention.head_count_kv": 8, "embedding_length": 2880,
                         "attention.key_length": 64, "attention.value_length": 64, "attention.sliding_window": 128})
    e = estimate("m", configure(tmp_path, {"m": llama(w, c=8192, np=1)}))
    assert e.term("kv_swa", "vram").inputs["layers"] == [0, 2]
    assert e.term("kv_full", "vram").inputs["layers"] == [1, 3]
    assert e.term("kv_swa", "vram").inputs["cells"] == 768 # pad256(128 + 512)
    assert not e.notes


def test_window_without_a_pattern_counts_as_full(tmp_path: Path) -> None:
    """No pattern in the file nor for the arch: the layers count as full (an overestimate) and say so."""
    w = write_sparse(tmp_path / "swa.gguf", "somearch", kinds=["attention"] * 6, tensors={},
                     kv={"attention.head_count": 8, "attention.head_count_kv": 4, "embedding_length": 2048,
                         "attention.key_length": 256, "attention.value_length": 256,
                         "attention.sliding_window": 1024})
    e = estimate("m", configure(tmp_path, {"m": llama(w, c=32768, np=2)}))
    assert e.term("kv_full", "vram").inputs["layers"] == [0, 1, 2, 3, 4, 5]
    assert e.term("kv_swa", "vram").mib == 0
    assert any("sliding" in n for n in e.notes)


def test_mmproj_tier_follows_offload(tmp_path: Path, weights: dict[str, Path]) -> None:
    proj = write_sparse(tmp_path / "mmproj.gguf", "clip", kinds=[], tensors={"v.patch_embd.weight": mib(888.0)})
    on = estimate("m", configure(tmp_path / "on", {"m": llama(weights["27b"], mmproj=str(proj))}))
    assert on.term("mmproj", "vram").mib == pytest.approx(888.0)
    for i, off in enumerate(({"no-mmproj-offload": True}, {"mmproj-offload": False})):
        e = estimate("m", configure(tmp_path / f"off{i}", {"m": llama(weights["27b"], mmproj=str(proj), **off)}))
        assert e.term("mmproj", "host").mib == pytest.approx(888.0)
        assert {(t.name, t.tier) for t in e.terms} == llama_shape("mapped", mmproj_tier="host")
    none = estimate("m", configure(tmp_path / "none", {"m": llama(weights["27b"])}))
    assert none.term("mmproj", "vram").mib == 0


def test_cpu_moe_and_load_mode(tmp_path: Path, weights: dict[str, Path]) -> None:
    """cpu-moe keeps every block's routed experts on the host; mmap maps them, none / mlock / dio read them in."""
    e = estimate("m", configure(tmp_path / "a", {"m": llama(weights["coder"], cmoe=True, np=1, c=4096)}))
    assert e.term("experts", "vram").mib == 0
    assert e.term("experts", "mapped").mib == pytest.approx(48 * 712.0)
    for i, mode in enumerate(("mmap", "auto", "mmap+mlock")):
        e = estimate("m", configure(tmp_path / f"m{i}", {"m": llama(weights["coder"], lm=mode, np=1, c=4096)}))
        assert e.term("dense_weights", "mapped").mib == pytest.approx(330612736 / MiB)
    for i, mode in enumerate(("none", "mlock", "dio")):
        e = estimate("m", configure(tmp_path / f"n{i}", {"m": llama(weights["coder"], lm=mode, np=1, c=4096)}))
        assert e.term("dense_weights", "host").mib == pytest.approx(330612736 / MiB)


def test_engine_defaults_reach_the_estimate(tmp_path: Path, weights: dict[str, Path]) -> None:
    """The preset facts are the router's merged view: the engine's defaults under the model's [args]."""
    config = configure(tmp_path, {"m": llama(weights["35b"], c=400000, np=3)},
                       defaults={"ctk": "q8_0", "ctv": "q8_0", "ub": 2048})
    e = estimate("m", config)
    assert e.term("kv_full", "vram").mib == pytest.approx(4151.72, abs=0.01)
    assert e.term("compute", "vram").inputs["n_ubatch"] == 2048


def test_ubatch_is_capped_by_the_batch(tmp_path: Path, weights: dict[str, Path]) -> None:
    e = estimate("m", configure(tmp_path, {"m": llama(weights["35b"], ub=4096, b=1024, c=8192, np=1)}))
    assert e.term("compute", "vram").inputs["n_ubatch"] == 1024


def test_errors(tmp_path: Path, weights: dict[str, Path]) -> None:
    config = configure(tmp_path, {"m": llama(weights["35b"], ctk="q3_k"),
                                  "gone": llama(tmp_path / "missing.gguf"),
                                  "nofile": {"engine": "vk", "args": {"c": 4096, "np": 1}}})
    with pytest.raises(KeyError):
        estimate("absent", config)
    with pytest.raises(ValueError, match="q3_k"):
        estimate("m", config)
    with pytest.raises(FileNotFoundError):
        estimate("gone", config)
    with pytest.raises(ValueError):
        estimate("nofile", config)


def test_reader_is_injectable(tmp_path: Path, weights: dict[str, Path]) -> None:
    """P3-6 passes a cached reader; every file goes through it."""
    from footprint.gguf_meta import read_gguf_meta

    seen: list[str] = []

    def read(path: str) -> Any:
        seen.append(str(path))
        return read_gguf_meta(path)

    estimate("m", configure(tmp_path, {"m": llama(weights["35b"], c=4096, np=1)}), read=read)
    assert seen == [str(weights["35b"])]


# ---------------------------------------------------------------------------
# Strata: the fixed terms, the residual its reserve implies, the expert term the engine reports
# ---------------------------------------------------------------------------

NGRAM_MIB = 27465.95 # Flash-Next's per_layer_token_embd (the n-gram / PLE table)
EXPERT_TABLE_MIB = 47962.5
DENSE_MIB = 31891.24 - NGRAM_MIB # every other dense tensor, token_embd and output included


def write_flash_next(path: Path) -> Path:
    """Qwen3.8-Flash-Next's --native GGUF (qwen4exp): 48 blocks, 12 full attention, compressed by 4."""
    kinds = hybrid_kinds(48)
    tensors = {"token_embd.weight": mib(322.07), "output.weight": mib(497.31),
               "per_layer_token_embd.weight": mib(NGRAM_MIB)}
    tensors.update({f"blk.{i}.ffn_up_exps.weight": mib(EXPERT_TABLE_MIB / 48) for i in range(48)})
    # the 48 blocks' 32-byte kind markers (core/gguf_sparse.py) are dense too
    tensors.update(spread(mib(DENSE_MIB - 322.07 - 497.31) - 48 * 32,
                          [f"blk.{i}.ffn_up_shexp.weight" for i in range(48)]))
    kv = qwen_kv(n_head=24, n_head_kv=2, embd=2560, inner=6144, v_heads=48, experts=512)
    kv["attention.compress_ratios"] = [4 if k == "attention" else 0 for k in kinds]
    kv["attention.indexer.head_count"] = 4
    return write_sparse(path, "qwen4exp", kinds=kinds, tensors=tensors, kv=kv, n_vocab=1000)


def strata_args(native: Path, *extra: str) -> list[str]:
    """The deployed Flash-Next's engine args (its strata JSON), --native and --ple-gguf on the test file."""
    return ["--pack", "/srv/pack", "--native", str(native), "--ple-gguf", str(native), "--max-context", "50000",
            *extra]


def strata_estimate(tmp_path: Path, args: list[str], parallel: int | None = 1) -> Estimate:
    tmp_path.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {"model_name": "F", "args": args}
    if parallel is not None:
        body["parallel"] = parallel
    (tmp_path / "f.json").write_text(json.dumps(body))
    return estimate("F", configure(tmp_path, {"F": {"engine": "strata", "config": str(tmp_path / "f.json")}}))


@pytest.fixture(scope="module")
def flash_next(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_flash_next(tmp_path_factory.mktemp("flash") / "flash-next.gguf")


DEPLOYED = ("--expert-cache", "auto", "--mtp", "/srv/mtp/rt", "--kv", "int8", "--resident-experts",
            "--vram-reserve-mib", "620")


def strata_shape(expert_tier: str) -> set[tuple[str, str]]:
    return {("dense_weights", "vram"), ("experts", "vram"), ("experts", expert_tier), ("mtp", "vram"),
            ("ngram_table", "mapped"), ("kv_full", "vram"), ("kv_recurrent", "vram"), ("compute", "vram"),
            ("misc", "vram")}


def test_strata_deployed_flash_next(tmp_path: Path, flash_next: Path) -> None:
    """
    The deployed Flash-Next (expert cache auto, int8 KV at 50000 cells, one slot, 620 MiB reserve):
    - dense weights 4425.29 MiB on the card; the n-gram table 27465.95 MiB mapped, never VRAM
    - KV: int8 is 1 B per value plus an fp16 scale per 64 (Strata's 1,056 B per cell for 2 x 512 values):
      12 x 1056 B x 50000 = 604.25 MiB; recurrent: 36 x 1 x 817152 x 4 B = 112.22 MiB
    - compute: the reserve, what the auto cache leaves for graphs, the hit scratch and the head
    - experts: engine-reported (P3-5); the VRAM cache is the residual of what is free at its start
    """
    e = strata_estimate(tmp_path, strata_args(flash_next, *DEPLOYED))
    assert e.engine == "strata"
    keys = [(t.name, t.tier) for t in e.terms]
    assert len(keys) == len(set(keys)) and set(keys) == strata_shape("host")
    assert e.term("dense_weights", "vram").mib == pytest.approx(DENSE_MIB, abs=0.01)
    assert e.term("ngram_table", "mapped").mib == pytest.approx(NGRAM_MIB, abs=0.01)
    assert e.term("kv_full", "vram").mib == pytest.approx(12 * 1056 * 50000 / MiB)
    assert e.term("kv_full", "vram").inputs["cells"] == 50000
    assert e.term("kv_recurrent", "vram").mib == pytest.approx(36 * 817152 * 4 / MiB)
    assert e.term("compute", "vram").mib == 620
    experts = e.term("experts", "vram")
    assert experts.mib is None and experts.source == "engine (P3-5)"
    assert "P3-5" in experts.rule
    resident = e.term("experts", "host") # --resident-experts: the uncached ones copied into RAM
    assert resident.mib is None and resident.inputs["expert_table_mib"] == pytest.approx(EXPERT_TABLE_MIB, abs=0.01)
    assert e.term("mtp", "vram").mib is None # the draft head, reported by the sizing line
    assert {t.name for t in e.unknown("vram")} == {"experts", "mtp", "misc"}
    assert e.vram_reserve_mib == 620
    assert any("compress" in n for n in e.notes), "compressed attention's effect on the KV is Strata's: say so"
    fixed = DENSE_MIB + 12 * 1056 * 50000 / MiB + 36 * 817152 * 4 / MiB + 620
    assert e.total("vram") == pytest.approx(fixed, abs=0.01)
    assert e.expert_residual_mib(32000.0) == pytest.approx(32000.0 - fixed, abs=0.01)
    assert e.expert_residual_mib(1000.0) == 0.0


def test_strata_without_the_expert_tier(tmp_path: Path, flash_next: Path) -> None:
    """Expert cache off (the default): no expert VRAM, the table mapped from the files; fp16 KV; reserve default 700."""
    e = strata_estimate(tmp_path, strata_args(flash_next), parallel=None)
    assert set((t.name, t.tier) for t in e.terms) == strata_shape("mapped")
    assert e.term("experts", "vram").mib == 0
    assert e.term("experts", "mapped").mib == pytest.approx(EXPERT_TABLE_MIB, abs=0.01)
    assert e.term("mtp", "vram").mib == 0 # no --mtp
    assert e.term("kv_full", "vram").mib == pytest.approx(12 * 2 * 512 * 2 * 50000 / MiB) # fp16, one slot
    compute = e.term("compute", "vram") # the reserve shapes only the auto cache: not booked here
    assert compute.mib is None and compute.source == "measured"
    assert e.vram_reserve_mib is None and e.expert_residual_mib(32000.0) is None


def test_strata_slots_and_kv_types(tmp_path: Path, flash_next: Path) -> None:
    """parallel slots multiply the KV and the state; q4_0 is 18 B per 32 values, k8v4 int8 K + q4_0 V (816 B/cell)."""
    e = strata_estimate(tmp_path / "p", strata_args(flash_next, "--kv", "int8"), parallel=3)
    assert e.term("kv_full", "vram").mib == pytest.approx(12 * 1056 * 50000 * 3 / MiB)
    assert e.term("kv_recurrent", "vram").mib == pytest.approx(36 * 3 * 817152 * 4 / MiB)
    q4 = strata_estimate(tmp_path / "q", strata_args(flash_next, "--kv", "q4"))
    assert q4.term("kv_full", "vram").mib == pytest.approx(12 * 1024 * 18 / 32 * 50000 / MiB)
    k8v4 = strata_estimate(tmp_path / "k", strata_args(flash_next, "--kv", "k8v4"))
    assert k8v4.term("kv_full", "vram").mib == pytest.approx(12 * 816 * 50000 / MiB)
    fixed = strata_estimate(tmp_path / "n", strata_args(flash_next, "--expert-cache", "4096"))
    assert fixed.term("experts", "vram").mib is None and fixed.vram_reserve_mib is None
    assert fixed.term("compute", "vram").mib is None
    capped = strata_estimate(tmp_path / "c", strata_args(flash_next), parallel=12) # the engine runs at most 8
    assert capped.term("kv_recurrent", "vram").mib == pytest.approx(36 * 8 * 817152 * 4 / MiB)
    with pytest.raises(ValueError, match="INT8"):
        strata_estimate(tmp_path / "u", strata_args(flash_next, "--kv", "INT8")) # the engine refuses it too


@pytest.mark.parametrize("value,on,auto", [
    ("auto", True, True), ("-1", True, True), ("4096", True, False),
    ("0", False, False), ("off", False, False), ("none", False, False),
    ("--mtp", False, False), # a bare flag: the engine's next() takes the following option, atoi reads 0
])
def test_strata_expert_cache_values(tmp_path: Path, flash_next: Path, value: str, on: bool, auto: bool) -> None:
    """--expert-cache as generate.cpp:1753-1755 parses it: "auto" is -1, anything else atoi(); < 0 sizes itself."""
    e = strata_estimate(tmp_path, strata_args(flash_next, "--expert-cache", value, "/srv/mtp"))
    assert (e.term("experts", "vram").mib is None) == on
    assert (e.vram_reserve_mib == 700) == auto and (e.vram_reserve_mib is None) == (not auto)


def test_strata_needs_its_native_gguf(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        strata_estimate(tmp_path, ["--max-context", "4096"])
