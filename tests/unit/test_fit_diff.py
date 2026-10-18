"""
scripts/fit-diff.py (P3-7): the fit-oracle diff

The script runs ``llama-fit-params`` per llama.cpp model (argv and env built
from the config, exactly as a replica would be spawned) and diffs its
``memory breakdown`` against ``footprint.estimate``'s terms. The tests pin
the contract the script is written to: the argv/env builders, the row and
model shapes, ``render``'s lines, and ``main``'s exit codes. No test runs a
real binary: every test injects a runner, and the estimate is hand-built
(``estimate_fn``), so no weights file is ever opened.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from config import load_config
from core import tomlw
from footprint.estimate import Estimate, Term
from replicas import Placement

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "fit-diff.py"
FIT_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "fit"
FIT_TEXT = (FIT_DIR / "Qwen3.8-27B.fit.txt").read_text()
ABORT_TEXT = (FIT_DIR / "abort.router-tail.txt").read_text()


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("fit_diff", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit_diff = _load()


# ---------------------------------------------------------------------------
# config building (tests/unit/test_footprint_estimate.py's pattern)
# ---------------------------------------------------------------------------


def configure(tmp_path: Path, models: dict[str, dict[str, Any]],
              defaults: dict[str, Any] | None = None,
              engines: dict[str, dict[str, Any]] | None = None) -> Any:
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    for mid, body in models.items():
        tomlw.write(tmp_path / "models" / f"{mid}.toml", body)
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000},
        "engines": engines or {
            "vk": {"type": "llama.cpp", "binary": "/opt/llama/vulkan/bin/llama-server",
                   "defaults": defaults or {}},
            "strata": {"type": "strata", "venv": "/opt/strata/.venv"},
        },
    })
    return load_config(str(tmp_path / "router.toml"))


def llama_model(tmp_path: Path, name: str, **args: Any) -> dict[str, Any]:
    """A llama.cpp model file; the weights file is never opened (estimate_fn is injected)."""
    weights = tmp_path / f"{name}.gguf"
    weights.touch()
    if "np" not in args:
        args["np"] = 1
    return {"engine": "vk", "args": {"model": str(weights), **args}}


def strata_model(tmp_path: Path, name: str) -> dict[str, Any]:
    cfg = tmp_path / f"{name}.json"
    cfg.write_text(json.dumps({"model_name": name, "args": ["--native", "/n.gguf"]}))
    return {"engine": "strata", "config": str(cfg)}


def term(name: str, tier: str, mib: float | None) -> Term:
    return Term(name=name, tier=tier, mib=mib, rule="rule", source="test")


def hand_estimate(model: str, terms: list[Term]) -> Estimate:
    return Estimate(model=model, engine="llama.cpp", terms=tuple(terms))


def qwen_terms(compute_mib: float | None = 1010.0) -> list[Term]:
    """The 27B's shape: weights split over dense + mtp + mmproj, kv over full + recurrent."""
    return [
        term("dense_weights", "vram", 9000.0), term("mtp", "vram", 500.0), term("mmproj", "vram", 500.0),
        term("kv_full", "vram", 13000.0), term("kv_recurrent", "vram", 734.0),
        term("compute", "vram", compute_mib),
        term("dense_weights", "host", 388.0), term("kv_recurrent", "host", 0.0),
        term("compute", "host", 301.0),
    ]


def placement_for(config: Any, num_gpus: int = 1) -> Placement:
    return Placement.from_config(config, num_gpus)


# ---------------------------------------------------------------------------
# the argv and env builders
# ---------------------------------------------------------------------------


def test_fit_binary_sits_beside_the_engine_binary() -> None:
    assert fit_diff.fit_binary("/opt/llama/vulkan/bin/llama-server") == "/opt/llama/vulkan/bin/llama-fit-params"
    assert fit_diff.fit_binary("/bin/llama-server") == "/bin/llama-fit-params"


def test_fit_argv_exact_order_and_dashes(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", fa=True, c=400000, np=3,
                                                   ctk="q8_0", temp=1.0, **{"n-cpu-moe": 26})})
    argv, skipped = fit_diff.fit_argv("m", config)
    weights = config.models["m"].args["model"]
    assert argv == ["/opt/llama/vulkan/bin/llama-fit-params",
                    "--model", weights,
                    "-fa", "on",
                    "-c", "400000",
                    "-np", "3",
                    "-ctk", "q8_0",
                    "--temp", "1.0",
                    "--n-cpu-moe", "26",
                    "-lv", "4"]
    assert skipped == []


def test_ngl_and_its_spellings_are_dropped(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{"n-gpu-layers": 40, "gpu-layers": 7})},
                       defaults={"ngl": 99})
    argv, _ = fit_diff.fit_argv("m", config)
    assert "99" not in argv and "40" not in argv and "7" not in argv
    assert not any("gpu-layers" in a or a in ("-ngl", "--ngl") for a in argv)


def test_args_override_defaults_appear_once(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", ctk="q8_0")}, defaults={"ctk": "q4_0"})
    argv, _ = fit_diff.fit_argv("m", config)
    assert argv.count("-ctk") == 1
    assert argv[argv.index("-ctk") + 1] == "q8_0"
    assert "q4_0" not in argv


def test_unsupported_keys_land_in_skipped_in_merged_order(tmp_path: Path) -> None:
    assert fit_diff.FIT_UNSUPPORTED == frozenset(
        {"cache-ram", "jinja", "kv-unified", "kv-unified-per-slot", "md", "mmproj",
         "spec-draft-n-max", "spec-draft-sampling", "spec-type"})
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{
        "cache-ram": 8192, "jinja": True, "kv-unified": True, "kv-unified-per-slot": 4096,
        "md": "/d.gguf", "mmproj": "/m.mmproj", "spec-type": "draft-mtp"})})
    argv, skipped = fit_diff.fit_argv("m", config)
    assert skipped == ["cache-ram", "jinja", "kv-unified", "kv-unified-per-slot", "md", "mmproj", "spec-type"]
    assert "8192" not in argv and "4096" not in argv and "/d.gguf" not in argv and "/m.mmproj" not in argv
    assert "draft-mtp" not in argv


def test_fit_env_is_the_replica_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIT_DIFF_SENTINEL", "abc")
    config = configure(tmp_path, {"m": {**llama_model(tmp_path, "m"), "gpus": [1]}}, engines={
        "vk": {"type": "llama.cpp", "binary": "/opt/llama/vulkan/bin/llama-server",
               "defaults": {}, "vulkan_devices": [0, 2], "env": {"GGML_VK_FOO": "x"}},
        "strata": {"type": "strata", "venv": "/opt/strata/.venv"},
    })
    placement = placement_for(config, num_gpus=2)
    env = fit_diff.fit_env("m", placement)
    assert env == placement.replica_env("m")
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HIP_VISIBLE_DEVICES"] == "1"
    assert env["GGML_VK_VISIBLE_DEVICES"] == "2"
    assert env["GGML_VK_FOO"] == "x"
    assert env["FIT_DIFF_SENTINEL"] == "abc"


# ---------------------------------------------------------------------------
# diff_model
# ---------------------------------------------------------------------------


def test_diff_model_rows_against_the_fit(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    placement = placement_for(config)
    calls: list[tuple[list[str], dict[str, str]]] = []

    def runner(argv: list[str], env: dict[str, str]) -> str:
        calls.append((argv, env))
        return FIT_TEXT

    md = fit_diff.diff_model("m", config, placement, runner,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    assert len(calls) == 1
    assert calls[0][0] == fit_diff.fit_argv("m", config)[0]
    assert calls[0][1] == placement.replica_env("m")
    assert md.fit is not None and not md.fit.no_oracle
    assert md.error is None
    assert [(r.tier, r.term, r.fit_mib, r.est_mib, r.delta_mib) for r in md.rows] == [
        ("vram", "weights", 10827, 10000.0, -827.0),   # dense 9000 + mtp 500 + mmproj 500
        ("vram", "kv", 13734, 13734.0, 0.0),           # kv_full 13000 + kv_recurrent 734
        ("vram", "compute", 1010, 1010.0, 0.0),
        ("host", "weights", 388, 388.0, 0.0),
        ("host", "kv", 0, 0.0, 0.0),
        ("host", "compute", 301, 301.0, 0.0),
    ]


def test_none_mib_counts_zero_and_is_est_only(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    terms = qwen_terms(compute_mib=None) + [term("dense_weights", "mapped", 100.0)]
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, terms))
    vram_compute = [r for r in md.rows if (r.tier, r.term) == ("vram", "compute")][0]
    assert vram_compute.est_mib == 0.0 and vram_compute.delta_mib == -1010.0
    text = fit_diff.render([md])
    assert "est-only vram compute n/a" in text.splitlines()
    # (review 2: the mapped term is counted in the Host row, so it is no longer est-only;
    # test_a_mapped_term_counted_in_the_host_row_is_not_est_only pins that)


def test_no_oracle_fit_has_no_rows_and_no_error(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: ABORT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    assert md.fit is not None and md.fit.no_oracle
    assert md.fit.reason == "n_gpu_layers already set by user to 99, abort"
    assert md.rows == [] and md.error is None
    assert "no oracle: n_gpu_layers already set by user to 99, abort" in fit_diff.render([md])


def test_runner_and_estimate_failures_become_errors(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    placement = placement_for(config)
    ok = lambda mid, cfg: hand_estimate(mid, qwen_terms())

    md = fit_diff.diff_model("m", config, placement,
                             lambda a, e: (_ for _ in ()).throw(OSError("no such binary")), estimate_fn=ok)
    assert md.rows == [] and md.error is not None and "OSError" in md.error
    assert "error:" in fit_diff.render([md])

    md = fit_diff.diff_model("m", config, placement, lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: (_ for _ in ()).throw(OSError("gone")))
    assert md.rows == [] and md.error is not None and "OSError" in md.error

    md = fit_diff.diff_model("m", config, placement, lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: (_ for _ in ()).throw(KeyError("no model")))
    assert md.rows == [] and md.error is not None and "KeyError" in md.error


def test_strata_model_is_not_run(tmp_path: Path) -> None:
    config = configure(tmp_path, {"s": strata_model(tmp_path, "s")})
    md = fit_diff.diff_model("s", config, placement_for(config),
                             lambda a, e: pytest.fail("the runner must not run for a Strata model"),
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    assert md.fit is None and md.rows == [] and md.error is None and md.skipped == []
    assert "skipped: Strata model (no llama-fit-params oracle)" in fit_diff.render([md])


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def test_render_rows_and_totals_are_exact_tokens(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    text = fit_diff.render([md])
    lines = text.splitlines()
    assert "== m ==" in lines
    assert "fit: projected 25571 MiB vs 32106 MiB free" in lines
    rows = [ln.split() for ln in lines if ln.split()[:2] in
            (["vram", "weights"], ["vram", "kv"], ["vram", "compute"], ["vram", "total"],
             ["host", "weights"], ["host", "kv"], ["host", "compute"], ["host", "total"])]
    assert rows == [
        ["vram", "weights", "10827", "10000", "-827"],
        ["vram", "kv", "13734", "13734", "+0"],
        ["vram", "compute", "1010", "1010", "+0"],
        ["vram", "total", "25571", "24744", "-827"],
        ["host", "weights", "388", "388", "+0"],
        ["host", "kv", "0", "0", "+0"],
        ["host", "compute", "301", "301", "+0"],
        ["host", "total", "689", "689", "+0"],
    ]


def test_render_skipped_keys_line(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{"cache-ram": 8192, "jinja": True})})
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    assert "not passed to llama-fit-params: cache-ram, jinja" in fit_diff.render([md]).splitlines()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main_config(tmp_path: Path) -> Path:
    configure(tmp_path, {"Llama": llama_model(tmp_path, "Llama"), "Strata": strata_model(tmp_path, "Strata")})
    return tmp_path / "router.toml"


def test_main_runs_llama_models_and_skips_strata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = main_config(tmp_path)
    calls: list[list[str]] = []
    rc = fit_diff.main(["--config", str(cfg)],
                       runner=lambda a, e: (calls.append(a), FIT_TEXT)[1],
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    out = capsys.readouterr().out
    assert rc == 0
    assert calls, "the injected runner must run the llama.cpp model"
    assert "== Llama ==" in out.splitlines() and "== Strata ==" in out.splitlines()
    assert "skipped: Strata model (no llama-fit-params oracle)" in out


def test_main_unknown_model_id_is_2_and_runs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = main_config(tmp_path)
    calls: list[list[str]] = []
    rc = fit_diff.main(["--config", str(cfg), "ghost"],
                       runner=lambda a, e: (calls.append(a), FIT_TEXT)[1],
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    err = capsys.readouterr().err
    assert rc == 2 and calls == []
    assert "ghost" in err


def test_main_error_is_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = main_config(tmp_path)
    rc = fit_diff.main(["--config", str(cfg), "Llama"],
                       runner=lambda a, e: (_ for _ in ()).throw(OSError("no such binary")),
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    assert rc == 1
    assert "error:" in capsys.readouterr().out


def test_default_runner_exists_and_is_not_called_when_injected(tmp_path: Path) -> None:
    assert callable(fit_diff.run_fit_params)
    assert fit_diff.run_fit_params.__name__ == "run_fit_params"
    cfg = main_config(tmp_path)
    calls: list[list[str]] = []
    rc = fit_diff.main(["--config", str(cfg)],
                       runner=lambda a, e: (calls.append(a), FIT_TEXT)[1],
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    assert rc == 0 and len(calls) == 1


# ---------------------------------------------------------------------------
# P3-7 review 1: each test pins one defect (the option facts are llama.cpp's
# common/arg.cpp and common/preset.cpp at 27c7a769d; see
# docs/reviews/p3-7-review-1.md)
# ---------------------------------------------------------------------------


def _bare(argv: list[str]) -> list[str]:
    return [a.lstrip("-") for a in argv[1:]]


@pytest.mark.parametrize("key, value", [
    ("cram", 8192),                   # examples/router.toml's engine defaults spell it so
    ("mm", "/m.mmproj"),
    ("kvu", True),
    ("model-draft", "/d.gguf"),
    ("spec-draft-model", "/d.gguf"),
])
def test_an_unsupported_option_is_dropped_by_every_spelling(tmp_path: Path, key: str, value: Any) -> None:
    """llama-fit-params rejects the option, not a spelling: `-cram 8192` is 'error: invalid argument: -cram'."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")}, defaults={key: value})
    argv, skipped = fit_diff.fit_argv("m", config)
    assert key not in _bare(argv)
    assert len(skipped) == 1


@pytest.mark.parametrize("key, value", [
    ("chat-template", "chatml"),
    ("chat-template-file", "/t.jinja"),
    ("no-jinja", True),
    ("no-mmproj-offload", True),
    ("mmproj-offload", False),
    ("no-kv-unified", True),
])
def test_every_preset_key_fit_params_rejects_is_dropped(tmp_path: Path, key: str, value: Any) -> None:
    """Router preset keys outside llama-fit-params' option table (mmproj_examples, server-only) never reach its argv."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{key: value})})
    argv, skipped = fit_diff.fit_argv("m", config)
    assert key not in _bare(argv)
    assert skipped == [key]


@pytest.mark.parametrize("key, value, spellings", [
    ("swa-full", True, ("--swa-full",)),
    ("cmoe", True, ("-cmoe", "--cpu-moe")),
    ("swa-full", False, ()),
])
def test_a_flag_option_takes_no_value(tmp_path: Path, key: str, value: bool, spellings: tuple[str, ...]) -> None:
    """A flag consumes no argument (arg.cpp handler_void): `--swa-full on` makes 'on' an invalid argument.
    preset.cpp's to_args: truthy -> the flag alone; falsey -> its negation, else nothing."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{key: value})})
    argv, _ = fit_diff.fit_argv("m", config)
    assert "on" not in argv and "off" not in argv
    assert any(a in spellings for a in argv) == bool(spellings)


def test_a_single_dash_option_outside_the_list_is_spelled_as_llama_cpp_accepts(tmp_path: Path) -> None:
    """arg.cpp has `-ncffn` / `--n-cpu-ffn`; `--ncffn` is 'error: invalid argument: --ncffn'."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", ncffn=4)})
    argv, _ = fit_diff.fit_argv("m", config)
    assert "--ncffn" not in argv
    assert "-ncffn" in argv or "--n-cpu-ffn" in argv


def test_the_host_row_counts_mapped_weights(tmp_path: Path) -> None:
    """The fit's Host model column is the host-side weights whether mmap'd or read in (P3-4 compares it to
    host + mapped: test_footprint_estimate.host_side); under the default load mode they are 'mapped'."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    terms = [
        term("dense_weights", "vram", 10827.0), term("dense_weights", "mapped", 388.0),
        term("kv_full", "vram", 13000.0), term("kv_recurrent", "vram", 734.0),
        term("compute", "vram", 1010.0), term("compute", "host", None),
    ]
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, terms))
    host_weights = [r for r in md.rows if (r.tier, r.term) == ("host", "weights")][0]
    assert host_weights.est_mib == 388.0 and host_weights.delta_mib == 0.0


def test_terms_of_keys_the_fit_was_not_given_are_not_compared(tmp_path: Path) -> None:
    """mmproj and spec-type are not passed, so the fit counts neither the mmproj, the MTP blocks nor the
    draft KV: an estimate row holding them reports their whole size as the estimate's error."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", mmproj="/m.mmproj", **{"spec-type": "draft-mtp"})})
    terms = qwen_terms() + [term("kv_draft", "vram", 200.0)]
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, terms))
    assert {"mmproj", "spec-type"} <= set(md.skipped)
    rows = {(r.tier, r.term): r for r in md.rows}
    assert rows[("vram", "weights")].est_mib == 9000.0   # dense only: not mtp 500, not mmproj 500
    assert rows[("vram", "kv")].est_mib == 13734.0       # not kv_draft 200


def test_every_device_row_is_counted(tmp_path: Path) -> None:
    """A model pinned to two GPUs is masked to both; the fit prints a row per device and the estimate's vram
    tier is the model's whole VRAM, so the vram rows must sum the devices, not take the first."""
    second = ("0.00.267.665 I common_memory_breakdown_print: |   - Vulkan1 (AI PRO R9700 (RADV GFX1201)) "
              "| 32624 = 32106 + (1000 = 500 + 400 + 100) + -1000 |")
    lines = FIT_TEXT.splitlines()
    i = next(n for n, ln in enumerate(lines) if "- Vulkan0" in ln)
    text = "\n".join(lines[:i + 1] + [second] + lines[i + 1:]) + "\n"
    assert len(fit_diff.parse(text).devices) == 2
    config = configure(tmp_path, {"m": {**llama_model(tmp_path, "m"), "gpus": [0, 1]}})
    md = fit_diff.diff_model("m", config, placement_for(config, num_gpus=2), lambda a, e: text,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    rows = {(r.tier, r.term): r.fit_mib for r in md.rows}
    assert rows[("vram", "weights")] == 10827 + 500
    assert rows[("vram", "kv")] == 13734 + 400
    assert rows[("vram", "compute")] == 1010 + 100


def test_main_counts_gpus_as_the_router_does(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The router's count is [router] NUM_GPUS first (replicas.detect_num_gpus); a gpus = "all" model's mask
    must be the one its replica gets, not the highest pin + 1."""
    (tmp_path / "models").mkdir()
    tomlw.write(tmp_path / "models" / "m.toml", {**llama_model(tmp_path, "m"), "gpus": "all"})
    tomlw.write(tmp_path / "router.toml", {
        "router": {"llm_base_port": 30000, "NUM_GPUS": 2},
        "engines": {"vk": {"type": "llama.cpp", "binary": "/opt/llama/vulkan/bin/llama-server", "defaults": {}}},
    })
    envs: list[dict[str, str]] = []
    rc = fit_diff.main(["--config", str(tmp_path / "router.toml")],
                       runner=lambda a, e: (envs.append(e), FIT_TEXT)[1],
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    capsys.readouterr()
    assert rc == 0 and len(envs) == 1
    assert envs[0]["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_a_run_that_printed_no_table_is_an_error(tmp_path: Path) -> None:
    """A rejected argv prints the parser's error and no table; parse() calls that no_oracle with no reason,
    and the diff then reads 'no oracle: None' and exits 0, hiding the binary's own words."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    failed = "error: invalid argument: -cram\n"
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: failed,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    assert md.error is not None
    text = fit_diff.render([md])
    assert "no oracle: None" not in text
    assert "invalid argument: -cram" in text


# ---------------------------------------------------------------------------
# P3-7 review 2 (docs/reviews/p3-7-review-2.md)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key, negations", [
    ("kv-offload", ("-nkvo", "--no-kv-offload")),
    ("kvo", ("-nkvo", "--no-kv-offload")),
    ("op-offload", ("--no-op-offload",)),
])
def test_a_false_flag_with_a_negation_renders_the_negation(tmp_path: Path, key: str,
                                                           negations: tuple[str, ...]) -> None:
    """preset.cpp's to_args: a falsey flag becomes its negation when it has one (only a flag without one is
    left out). `kv-offload = false` puts the replica's KV on the host; a fit without -nkvo projects it on the card."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **{key: False})})
    argv, skipped = fit_diff.fit_argv("m", config)
    assert any(a in negations for a in argv)
    assert skipped == []


def test_a_mapped_term_counted_in_the_host_row_is_not_est_only(tmp_path: Path) -> None:
    """est-only means the oracle has no row for the term; a mapped weights term is now in the Host row's sum,
    so listing it again as est-only says the oracle cannot see what it was just compared against."""
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    terms = [
        term("dense_weights", "vram", 10827.0), term("dense_weights", "mapped", 388.0),
        term("kv_full", "vram", 13734.0), term("compute", "vram", 1010.0), term("compute", "host", 301.0),
    ]
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, terms))
    host_weights = [r for r in md.rows if (r.tier, r.term) == ("host", "weights")][0]
    assert host_weights.est_mib == 388.0
    assert not any(ln.startswith("est-only mapped dense_weights") for ln in fit_diff.render([md]).splitlines())


# ---------------------------------------------------------------------------
# P3-7 review 3 (docs/reviews/p3-7-review-3.md)
# ---------------------------------------------------------------------------


def test_a_fit_that_measures_twice_is_not_counted_twice(tmp_path: Path) -> None:
    """common/fit.cpp prints a whole breakdown table on every measurement (common_get_device_memory_data_impl
    -> common_memory_breakdown_print, fit.cpp:147): again when c is unset with np > 1 (fit.cpp:276) and on
    every retry when the initial parameters do not fit (fit.cpp:415, 596, 625). parse() appends every table's
    device rows, so summing fit.devices counts the one card once per table. Two identical tables of one device:
    any one table gives the card's 10827 / 13734 / 1010, the sum gives twice that."""
    lines = FIT_TEXT.splitlines()
    first = next(n for n, ln in enumerate(lines) if "memory breakdown [MiB]" in ln)
    table = lines[first:first + 3]                        # header, Vulkan0, Host
    text = "\n".join(lines[:first + 3] + table + lines[first + 3:]) + "\n"
    assert len(fit_diff.parse(text).devices) == 2       # one card, two tables
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m")})
    md = fit_diff.diff_model("m", config, placement_for(config), lambda a, e: text,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    rows = {(r.tier, r.term): r.fit_mib for r in md.rows}
    assert rows[("vram", "weights")] == 10827
    assert rows[("vram", "kv")] == 13734
    assert rows[("vram", "compute")] == 1010


# ---------------------------------------------------------------------------
# P3-7 review 3: the items to fix before the hardware run (docs/reviews/p3-7-review-3.md)
# ---------------------------------------------------------------------------


def one_diff(tmp_path: Path, text: str, **args: Any) -> Any:
    config = configure(tmp_path, {"m": llama_model(tmp_path, "m", **args)})
    return fit_diff.diff_model("m", config, placement_for(config), lambda a, e: text,
                               estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))


def test_a_failed_run_quotes_the_error_line_not_the_usage_hint(tmp_path: Path) -> None:
    """A rejected value prints 'error while handling argument ...', the usage, then 'to show complete usage,
    run with -h' (arg.cpp): the cause is the first error line."""
    failed = ('error while handling argument "-ctk": unsupported cache type\n\nusage:\n'
              '-ctk, --cache-type-k TYPE   KV type\n\nto show complete usage, run with -h\n')
    md = one_diff(tmp_path, failed)
    assert md.error is not None
    assert "error while handling argument" in md.error and "run with -h" not in md.error
    # no error line at all: the last line, as before
    md = one_diff(tmp_path, "something odd\nthe last line\n")
    assert md.error is not None and md.error.endswith("the last line")


def test_render_prints_the_argv_and_the_env_the_fit_ran_with(tmp_path: Path) -> None:
    config = configure(tmp_path, {"m": {**llama_model(tmp_path, "m"), "gpus": [1]}}, engines={
        "vk": {"type": "llama.cpp", "binary": "/opt/llama/vulkan/bin/llama-server", "defaults": {},
               "vulkan_devices": [0, 2], "env": {"GGML_VK_FOO": "x"}},
        "strata": {"type": "strata", "venv": "/opt/strata/.venv"},
    })
    md = fit_diff.diff_model("m", config, placement_for(config, num_gpus=2), lambda a, e: FIT_TEXT,
                             estimate_fn=lambda mid, cfg: hand_estimate(mid, qwen_terms()))
    lines = fit_diff.render([md]).splitlines()
    argv, _ = fit_diff.fit_argv("m", config)
    assert f"argv: {' '.join(argv)}" in lines
    env_line = next(ln for ln in lines if ln.startswith("env: "))
    assert "CUDA_VISIBLE_DEVICES=1" in env_line and "HIP_VISIBLE_DEVICES=1" in env_line
    assert "GGML_VK_VISIBLE_DEVICES=2" in env_line and "GGML_VK_FOO=x" in env_line


def test_save_dir_writes_each_models_raw_fit_in_the_fixture_format(tmp_path: Path) -> None:
    """The fixtures start with '# <argv>' and '# env: ...', then the raw text: so a run can make them."""
    cfg = main_config(tmp_path)
    out = tmp_path / "fits" / "nested"
    rc = fit_diff.main(["--config", str(cfg), "--save-dir", str(out)],
                       runner=lambda a, e: FIT_TEXT,
                       estimate_fn=lambda mid, c: hand_estimate(mid, qwen_terms()))
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == ["Llama.fit.txt"], "a Strata model has no fit to save"
    lines = (out / "Llama.fit.txt").read_text().splitlines()
    config = load_config(str(cfg))
    argv, _ = fit_diff.fit_argv("Llama", config)
    assert lines[0] == f"# {' '.join(argv)}"
    assert lines[1].startswith("# env: ") and "CUDA_VISIBLE_DEVICES=0" in lines[1]
    assert "\n".join(lines[2:]) + "\n" == FIT_TEXT


def test_a_card_that_is_not_empty_is_warned_about(tmp_path: Path) -> None:
    """The projection line's free MiB is what is free: with a model resident it reads as a failed fit."""
    busy = FIT_TEXT.replace("= 32106 +", "= 20000 +")
    assert busy != FIT_TEXT
    lines = fit_diff.render([one_diff(tmp_path, busy)]).splitlines()
    assert any(ln.startswith("warning: the card is not empty") for ln in lines)
    assert not any(ln.startswith("warning") for ln in fit_diff.render([one_diff(tmp_path, FIT_TEXT)]).splitlines())
