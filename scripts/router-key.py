#!/usr/bin/env python3
"""
Manages the router's API keys file (P2.8-3): add, remove and list named keys

The file holds each key's name, scope and SHA-256, never the key: `add` prints
a new key once, and only the client it is given to keeps it. The router reads
the file at start and on each reload (POST /router/reload with an admin key, or
SIGHUP when it runs without a terminal), so a change applies without a restart.

    scripts/router-key.py add esa --scope client       # prints the new key
    scripts/router-key.py add proxy-ui --scope admin
    scripts/router-key.py list
    scripts/router-key.py remove esa                   # revoked at the next reload

The file is found through router.toml's [router] api_keys_file
(ROUTER_CONFIG_PATH, default configs/router.toml in the checkout), or given
with --file. It is created mode 0600; the router refuses one readable by group
or other. `remove` rewrites the file, dropping its comments; `add` appends.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import secrets
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KEY_NAME = re.compile(r"[A-Za-z0-9_.-]+")
KEY_PREFIX = "lrk-" # a router key is recognizable in a config or a log


def keys_file(args: argparse.Namespace) -> Path:
    """--file, else router.toml's api_keys_file resolved against router.toml's directory."""
    if args.file:
        return Path(args.file).expanduser()
    router_path = Path(os.environ.get("ROUTER_CONFIG_PATH") or REPO_ROOT / "configs" / "router.toml")
    try:
        with open(router_path, "rb") as f:
            configured = tomllib.load(f).get("router", {}).get("api_keys_file")
    except OSError as exc:
        sys.exit(f"{router_path}: cannot be read ({exc}); pass --file")
    if not configured:
        sys.exit(f"{router_path}: [router] sets no api_keys_file; set one, or pass --file")
    return router_path.resolve().parent / Path(configured).expanduser()


def read_keys(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f).get("keys", {})


def entry(name: str, scope: str, digest: str) -> str:
    return f'[keys."{name}"]\nscope = "{scope}"\nsha256 = "{digest}"\n'


def open_private(path: Path, mode: str):
    """Opens path for writing, creating it 0600 (an existing file keeps its mode)."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
    return os.fdopen(os.open(path, flags, 0o600), mode)


def add(args: argparse.Namespace) -> None:
    path = keys_file(args)
    if not KEY_NAME.fullmatch(args.name):
        sys.exit(f"{args.name!r}: a key name may hold only letters, digits, '_', '.' and '-'")
    if args.name in read_keys(path):
        sys.exit(f"{path}: a key named {args.name!r} exists; remove it first to rotate it")
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_private(path, "a") as f:
        f.write(("\n" if path.stat().st_size else "") + entry(args.name, args.scope,
                                                              hashlib.sha256(key.encode()).hexdigest()))
    print(key)
    print(f"[router-key] {args.name} ({args.scope}) added to {path}; this is the only time the key is shown. "
          f"Reload the router to apply it.", file=sys.stderr)


def remove(args: argparse.Namespace) -> None:
    path = keys_file(args)
    keys = read_keys(path)
    if args.name not in keys:
        sys.exit(f"{path}: no key named {args.name!r}")
    del keys[args.name]
    with open_private(path, "w") as f:
        f.write("\n".join(entry(n, k["scope"], k["sha256"]) for n, k in keys.items()))
    print(f"[router-key] {args.name} removed from {path}; it stops working at the next reload.", file=sys.stderr)


def list_keys(args: argparse.Namespace) -> None:
    path = keys_file(args)
    for name, k in read_keys(path).items():
        print(f"{name}\t{k.get('scope')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--file", help="the keys file (default: router.toml's api_keys_file)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add", parents=[common], help="create a key and print it once")
    p.add_argument("name")
    p.add_argument("--scope", choices=("client", "admin"), required=True)
    p.set_defaults(func=add)
    p = sub.add_parser("remove", parents=[common], help="drop a key (revoked at the next reload)")
    p.add_argument("name")
    p.set_defaults(func=remove)
    p = sub.add_parser("list", parents=[common], help="names and scopes")
    p.set_defaults(func=list_keys)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
