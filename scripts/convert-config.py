#!/usr/bin/env python3
"""One-shot conversion of the old 3-file config format into the new router.toml + per-model files.

The old format spread a model over config.json (its LLM entry), models.json
(its /v1/models overlay) and presets.ini (its llama.cpp section, under [*]).
This writes NEWDIR/router.toml ([router] + one engine per llama-server binary,
each carrying [*] as its defaults, and one per Strata venv) and one
NEWDIR/models/<id>.toml per model. The INI's comment lines are carried across
in place (best effort; --check counts them). Strata models reference their
existing engine JSON, by absolute path: a relative strata-config is resolved
against --old-cwd, the directory the old router ran from (run.sh cd's into its
checkout; the default is the converter's own cwd).

Usage:
    scripts/convert-config.py --config OLD/config.json --presets OLD/presets.ini \
        [--models-json OLD/models.json] --out NEWDIR [--force] [--check]

--check reloads the written set with the router's own loader and compares,
per model, the two sections the router will hand llama-server against the old
file's: the engine's defaults against [*], the model's [args] against its own
section, key for key, plus instances, gpus, binary and the Strata JSON path.
The generated preset has the old file's shape for that model ([*] + [<id>]),
so llama.cpp's own cascade merges it by option exactly as it did.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# INI parser (line-by-line, preserves comments and their positions)
# ---------------------------------------------------------------------------

def parse_ini(text: str) -> dict[str, list[tuple[str, ...]]]:
    """Parse a llama.cpp preset INI file line by line.

    Args:
        text: Raw INI file content.

    Returns:
        Dict mapping section name to a list of items. Each item is
        ("comment", text), ("blank",) or ("keyval", key, value). Lines before
        the first section are kept under the "" key, a key=value line there as
        ("stray", key, value): llama.cpp read those as a preset named
        "default", not as globals, so they are not carried as keys.
    """
    sections: dict[str, list[tuple[str, ...]]] = {"": []}
    current: str = ""

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            items = sections[current]
            if items and items[-1] != ("blank",):
                items.append(("blank",))
            continue
        if stripped.startswith("#") or stripped.startswith(";"):
            sections[current].append(("comment", stripped))
            continue
        m = re.match(r"^\[(.+?)\](?:\s*(#.*)?)?\s*$", stripped)
        if m:
            current = m.group(1)
            sections[current] = []
            if m.group(2):
                sections[current].append(("comment", m.group(2)))
            continue
        if not current and "=" in stripped:
            key, _, value = stripped.partition("=")
            sections[""].append(("stray", key.strip(), value.strip()))
            continue
        if current and "=" in stripped:
            key, _, value = stripped.partition("=")
            key, value = key.strip(), value.strip()
            inline = ""
            for i in range(1, len(value)):
                if value[i] in ("#", ";") and value[i - 1] == " ":
                    inline = value[i:].strip()
                    value = value[:i].rstrip()
                    break
            if inline:
                sections[current].append(("comment", inline))
            sections[current].append(("keyval", key, value))
    for items in sections.values():
        while items and items[-1] == ("blank",):
            items.pop()
    return sections


def emit_items(lines: list[str], items: list[tuple[str, ...]]) -> None:
    """Emit one INI section's items as TOML lines: comments, blank lines and keys, in order."""
    for item in items:
        if item[0] == "comment":
            emit_comment(lines, item[1])
        elif item[0] == "blank":
            lines.append("")
        elif item[0] == "stray":
            lines.append(f"# not carried (a key before any section): {item[1]} = {item[2]}")
        else:
            lines.append(f"{toml_key(item[1])} = {toml_value(ini_value_to_toml(item[2]))}")


def comment_count(items: list[tuple[str, ...]]) -> int:
    return sum(1 for it in items if it[0] == "comment")


# ---------------------------------------------------------------------------
# TOML formatting helpers
# ---------------------------------------------------------------------------

def toml_string(s: str) -> str:
    """Format a string as a TOML basic (double-quoted) string."""
    out: list[str] = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def toml_value(v: Any) -> str:
    """Format a Python value as a TOML value string."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return toml_string(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(v).__name__}")


def toml_key(k: str) -> str:
    """Format a TOML key (bare if possible, else quoted)."""
    if re.match(r"^[A-Za-z0-9_-]+$", k):
        return k
    return toml_string(k)


def ini_value_to_toml(v: str) -> Any:
    """Convert an INI string value to the appropriate Python type for TOML.

    Lossless: the router writes TOML values back to INI with str() for numbers
    and true/false for bools, so the text must round-trip identically.
    """
    if v == "true":
        return True
    if v == "false":
        return False
    if v == "":
        return ""
    try:
        iv = int(v)
        if str(iv) == v:
            return iv
    except ValueError:
        pass
    try:
        fv = float(v)
        if repr(fv) == v:
            return fv
    except ValueError:
        pass
    return v


def emit_comment(lines: list[str], text: str) -> None:
    """Emit a TOML comment line, normalising ; to #."""
    if text.startswith(";"):
        text = "#" + text[1:]
    elif not text.startswith("#"):
        text = "# " + text
    lines.append(text)


# ---------------------------------------------------------------------------
# Engine naming
# ---------------------------------------------------------------------------

def engine_name_from_path(path: str) -> str:
    """Derive an engine name from a llama-server binary path."""
    m = re.match(r"^(.+)/bin/llama-server$", path)
    if m:
        name = m.group(1).rsplit("/", 1)[-1]
        name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        return name if name else "llama.cpp"
    return "llama.cpp"


def dedup_name(name: str, used: set[str]) -> str:
    """Return a unique name, appending -2, -3, ... if needed."""
    if name not in used:
        used.add(name)
        return name
    i = 2
    while f"{name}-{i}" in used:
        i += 1
    result = f"{name}-{i}"
    used.add(result)
    return result


# ---------------------------------------------------------------------------
# OpenAI table emission
# ---------------------------------------------------------------------------

# models.json keys the router now derives (the preset and the GGUF headers decide them): not carried
DERIVED_KEYS = ("context_length", "parameters")
DERIVED_ARCH_KEYS = ("modality", "input_modalities", "output_modalities")


def emit_openai(mlines: list[str], data: dict[str, Any], mid: str = "") -> None:
    """Emit [openai] and its sub-tables, omitting null values and the keys the router derives."""
    data = dict(data)
    dropped = [k for k in DERIVED_KEYS if data.pop(k, None) is not None]
    if isinstance(data.get("architecture"), dict):
        data["architecture"] = dict(data["architecture"])
        dropped += [f"architecture.{k}" for k in DERIVED_ARCH_KEYS if data["architecture"].pop(k, None) is not None]
    if dropped:
        print(f"[convert] {mid}: not carried, the router derives them: {', '.join(dropped)}", flush=True)
    filtered = {k: v for k, v in data.items() if v is not None}
    if not filtered:
        return
    scalars = {k: v for k, v in filtered.items() if not isinstance(v, dict)}
    dicts = {k: v for k, v in filtered.items() if isinstance(v, dict)}

    if scalars:
        mlines.append("[openai]")
        for k, v in scalars.items():
            mlines.append(f"{toml_key(k)} = {toml_value(v)}")
        mlines.append("")

    for dk, dv in dicts.items():
        sub = {k: v for k, v in dv.items() if v is not None}
        if not sub:
            continue
        mlines.append(f"[openai.{toml_key(dk)}]")
        for k, v in sub.items():
            mlines.append(f"{toml_key(k)} = {toml_value(v)}")
        mlines.append("")


# ---------------------------------------------------------------------------
# Check mode
# ---------------------------------------------------------------------------

def resolve_strata_config(path: str, old_cwd: Path) -> str:
    """A strata-config as the old router opened it: relative paths against its working directory."""
    if not path:
        return path
    p = Path(path)
    return str(p if p.is_absolute() else (old_cwd / p).resolve())


def do_check(
    out_dir: Path,
    presets_path: Path,
    llm: dict[str, Any],
    config: dict[str, Any],
    presets: dict[str, list[tuple[str, ...]]],
    old_cwd: Path,
) -> int:
    """Verify the converted config preserves effective options and carried the comments. Returns exit code."""
    import configparser

    cp = configparser.ConfigParser(
        interpolation=None, inline_comment_prefixes=("#", ";"), strict=False
    )
    cp.optionxform = str  # type: ignore[assignment]
    # Keys before the first section (warned about, not carried) would stop configparser.
    cp.read_string("[__before_any_section__]\n" + presets_path.read_text())

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from config import load_config

        loaded = load_config(str(out_dir / "router.toml"), str(out_dir / "models"))
    except Exception as e:
        print(f"[convert] CHECK FAILED: load_config raised: {e}", flush=True)
        return 1

    ok = True
    global_binary = config.get("llama-server-executable", "")

    for mid, mcfg in llm.items():
        engine_type = mcfg.get("engine", "llama.cpp")
        if engine_type == "strata":
            # Check strata config path
            new_cfg = loaded.models[mid].strata.config
            old_cfg = resolve_strata_config(mcfg.get("strata-config", ""), old_cwd)
            if new_cfg != old_cfg:
                print(f"[convert] CHECK FAIL {mid}: strata.config {new_cfg!r} != {old_cfg!r}", flush=True)
                ok = False
            else:
                print(f"[convert] OK {mid}", flush=True)
            continue

        # Section for section: old [*] vs the engine's defaults, old [<id>] vs the model's [args]
        from config import ini_value

        model = loaded.models[mid]
        diffs: list[str] = []
        for label, old_sec, new in (("[*]", "*", model.defaults()), (f"[{mid}]", mid, model.args)):
            old_map = {k: v.strip() for k, v in cp.items(old_sec)} if cp.has_section(old_sec) else {}
            new_map = {k: ini_value(v) for k, v in new.items()}
            for k in sorted(set(old_map) | set(new_map)):
                if k not in new_map:
                    diffs.append(f"  {label} only in old: {k} = {old_map[k]!r}")
                elif k not in old_map:
                    diffs.append(f"  {label} only in new: {k} = {new_map[k]!r}")
                elif old_map[k] != new_map[k]:
                    diffs.append(f"  {label} {k}: old={old_map[k]!r} new={new_map[k]!r}")

        # Check instances, gpus, engine binary
        expected_instances = mcfg.get("num_instance", 1)
        if loaded.models[mid].instances != expected_instances:
            diffs.append(f"  instances: old={expected_instances} new={loaded.models[mid].instances}")

        expected_gpus = mcfg.get("gpus")
        if loaded.models[mid].gpus != expected_gpus:
            diffs.append(f"  gpus: old={expected_gpus!r} new={loaded.models[mid].gpus!r}")

        eng_name = loaded.models[mid].engine
        bin_path = mcfg.get("llama-server-executable", global_binary)
        actual_binary = loaded.engines[eng_name].binary
        if actual_binary != bin_path:
            diffs.append(f"  binary: old={bin_path!r} new={actual_binary!r}")

        # Comments: every one of the model's INI comment lines is in its file
        written = (out_dir / "models" / f"{mid}.toml").read_text().splitlines()
        carried = sum(1 for line in written if line.lstrip().startswith("#"))
        if carried < comment_count(presets.get(mid, [])):
            diffs.append(f"  comments: {comment_count(presets.get(mid, []))} in the INI section, {carried} carried")

        if diffs:
            print(f"[convert] CHECK FAIL {mid}:", flush=True)
            for d in diffs:
                print(d, flush=True)
            ok = False
        else:
            print(f"[convert] OK {mid}", flush=True)

    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """
    Runs the conversion (and the check, with --check)

    Returns:
        The exit code: 0, or 1 on refusal or a failed check
    """
    parser = argparse.ArgumentParser(description="Convert old config to new format.")
    parser.add_argument("--config", required=True, type=Path, help="Path to old config.json")
    parser.add_argument("--presets", required=True, type=Path, help="Path to old presets.ini")
    parser.add_argument("--models-json", type=Path, default=None, help="Path to old models.json")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output")
    parser.add_argument("--check", action="store_true", help="Verify after writing")
    parser.add_argument("--old-cwd", type=Path, default=Path.cwd(),
                        help="the directory the old router ran from, for a relative strata-config (default: here)")
    args = parser.parse_args()

    config_path: Path = args.config
    presets_path: Path = args.presets
    models_json_path: Path | None = args.models_json
    if models_json_path is None:
        models_json_path = config_path.parent / "models.json"
    out_dir: Path = args.out

    # Read inputs
    config: dict[str, Any] = json.loads(config_path.read_text())
    presets_text: str = presets_path.read_text()
    presets: dict[str, list[tuple[str, ...]]] = parse_ini(presets_text)

    models_data: dict[str, Any] = {}
    if models_json_path and models_json_path.exists():
        models_data = json.loads(models_json_path.read_text())

    llm: dict[str, Any] = config.get("LLM", {})
    router_cfg: dict[str, Any] = config.get("ROUTER", {})
    api_port: int = config.get("API-port", 8000)
    llm_base_port: int = config.get("LLM-base-port", 30000)
    global_binary: str = config.get("llama-server-executable", "")

    # Determine llama.cpp engines (distinct binaries)
    binaries: dict[str, str] = {}  # path -> engine_name
    used_names: set[str] = set()
    if global_binary:
        binaries[global_binary] = dedup_name(engine_name_from_path(global_binary), used_names)
    for mid, mcfg in llm.items():
        if mcfg.get("engine", "llama.cpp") == "llama.cpp":
            bp = mcfg.get("llama-server-executable", global_binary)
            if bp and bp not in binaries:
                binaries[bp] = dedup_name(engine_name_from_path(bp), used_names)

    # Determine strata engines (distinct venv+server pairs)
    strata_pairs: dict[tuple[str, str], str] = {}
    for mid, mcfg in llm.items():
        if mcfg.get("engine") == "strata":
            pair = (mcfg.get("venv", ""), mcfg.get("strata-server", ""))
            if pair not in strata_pairs:
                strata_pairs[pair] = "strata" if not strata_pairs else f"strata-{len(strata_pairs) + 1}"

    # VULKAN_DEVICES placement
    vulkan_devices = router_cfg.get("VULKAN_DEVICES")
    vulkan_targets: list[str] = []
    if vulkan_devices is not None:
        for bp, en in binaries.items():
            if "vulkan" in bp.lower():
                vulkan_targets.append(en)
        if not vulkan_targets and global_binary:
            vulkan_targets.append(binaries[global_binary])
        if vulkan_targets:
            print(f"[convert] WARNING: VULKAN_DEVICES={vulkan_devices} assigned to {vulkan_targets} (guessed from binary path)", flush=True)
        else:
            print(f"[convert] WARNING: VULKAN_DEVICES={vulkan_devices} set but no llama.cpp engine found", flush=True)

    # Guard output directory
    router_toml_path = out_dir / "router.toml"
    models_dir = out_dir / "models"
    if router_toml_path.exists() or models_dir.exists():
        if not args.force:
            print(f"[convert] ERROR: {router_toml_path} or {models_dir} already exists; use --force", flush=True)
            return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # --- Build router.toml ---
    lines: list[str] = []
    lines.append(f"# Converted from config.json + presets.ini + models.json by scripts/convert-config.py on {date.today().isoformat()}")
    lines.append("")
    if presets.get(""):
        lines.append("# (from the top of presets.ini)")
        emit_items(lines, presets[""])
        lines.append("")
    lines.append("[router]")
    lines.append(f"api_port = {api_port}")
    lines.append(f"llm_base_port = {llm_base_port}")
    for k, v in router_cfg.items():
        if k == "VULKAN_DEVICES":
            continue
        lines.append(f"{toml_key(k)} = {toml_value(v)}")
    lines.append("")

    global_items = presets.get("*", [])

    for bp, en in binaries.items():
        lines.append(f"[engines.{toml_key(en)}]")
        lines.append('type = "llama.cpp"')
        lines.append(f"binary = {toml_string(bp)}")
        if en in vulkan_targets:
            lines.append(f"vulkan_devices = {toml_value(vulkan_devices)}")
        lines.append("")
        lines.append(f"[engines.{toml_key(en)}.defaults]")
        emit_items(lines, global_items)
        lines.append("")

    for (venv, server), en in strata_pairs.items():
        lines.append(f"[engines.{toml_key(en)}]")
        lines.append('type = "strata"')
        lines.append(f"venv = {toml_string(venv)}")
        if server:
            lines.append(f"server = {toml_string(server)}")
        lines.append("")

    router_toml_path.write_text("\n".join(lines) + "\n")
    print(f"[convert] wrote {router_toml_path}", flush=True)

    # --- Build model files ---
    for mid, mcfg in llm.items():
        engine_type = mcfg.get("engine", "llama.cpp")
        num_instance = mcfg.get("num_instance", 1)
        gpus = mcfg.get("gpus")
        mlines: list[str] = []

        if engine_type == "strata":
            venv = mcfg.get("venv", "")
            server = mcfg.get("strata-server", "")
            en = strata_pairs[(venv, server)]
            mlines.append(f"engine = {toml_string(en)}")
            if gpus is not None:
                mlines.append(f"gpus = {toml_value(gpus)}")
            mlines.append(f"instances = {num_instance}")
            mlines.append("")
            scfg_path = resolve_strata_config(mcfg.get("strata-config", ""), args.old_cwd)
            if scfg_path != mcfg.get("strata-config", ""):
                print(f"[convert] model '{mid}': relative strata-config {mcfg.get('strata-config')!r} written as "
                      f"{scfg_path!r} (resolved against --old-cwd {str(args.old_cwd)!r})", flush=True)
            mlines.append(f"config = {toml_string(scfg_path)}")
            mlines.append("")
            ini_items = presets.get(mid, [])
            if any(it[0] == "keyval" for it in ini_items):
                print(f"[convert] WARNING: model '{mid}' is strata but has INI keys; dropped", flush=True)
            if scfg_path:
                sp = Path(scfg_path)
                if sp.exists():
                    try:
                        scfg = json.loads(sp.read_text())
                        if scfg.get("model_name") != mid:
                            print(f"[convert] WARNING: strata config for '{mid}' has model_name={scfg.get('model_name')!r} != id; loader will refuse", flush=True)
                    except (json.JSONDecodeError, OSError):
                        pass
        else:
            bp = mcfg.get("llama-server-executable", global_binary)
            en = binaries[bp]
            mlines.append(f"engine = {toml_string(en)}")
            if gpus is not None:
                mlines.append(f"gpus = {toml_value(gpus)}")
            mlines.append(f"instances = {num_instance}")
            mlines.append("")
            mlines.append("[args]")
            ini_items = presets.get(mid)
            if ini_items is None:
                print(f"[convert] WARNING: model '{mid}' has no INI section; [args] empty", flush=True)
                ini_items = []
            emit_items(mlines, ini_items)
            mlines.append("")

        if mid in models_data:
            emit_openai(mlines, models_data[mid], mid)

        model_path = models_dir / f"{mid}.toml"
        model_path.write_text("\n".join(mlines) + "\n")
        print(f"[convert] wrote {model_path}", flush=True)

    # Warnings for unused sections/entries
    for item in presets.get("", []):
        if item[0] == "stray":
            print(f"[convert] WARNING: '{item[1]} = {item[2]}' comes before any section in presets.ini; llama.cpp "
                  f"read it as a preset named 'default', not a global, so it is not carried (left as a comment in "
                  f"router.toml)", flush=True)
    for sec in presets:
        if sec not in ("", "*") and sec not in llm:
            print(f"[convert] WARNING: INI section '[{sec}]' not in config.json LLM; skipped", flush=True)
    for mid in models_data:
        if mid not in llm:
            print(f"[convert] WARNING: models.json entry '{mid}' not in config.json LLM; skipped", flush=True)

    if args.check:
        return do_check(out_dir, presets_path, llm, config, presets, args.old_cwd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
