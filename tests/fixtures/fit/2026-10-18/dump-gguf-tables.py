"""
Dump a GGUF's header into the table tests/unit/test_footprint_deployed.py rebuilds a sparse file from

    .venv/bin/python tests/fixtures/fit/2026-10-18/dump-gguf-tables.py <file.gguf> > <model>.tables.json

Read-only: the header and the file size only, through src/footprint/gguf_meta.py. The table keeps
what the estimator reads: the architecture, its integer / bool / string / list-of-int-or-bool keys
(floats such as rope scales are dropped), the tokenizer's token count and every tensor's bytes in
file order.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from footprint.gguf_meta import read_gguf_meta  # noqa: E402


def main(path: str) -> None:
    m = read_gguf_meta(path)
    prefix = f"{m.architecture}."
    kv = {}
    for k, v in m.arch_kv.items():
        simple = isinstance(v, (bool, int, str)) or (
            isinstance(v, list) and all(isinstance(x, (bool, int)) for x in v))
        if simple and k.startswith(prefix):
            kv[k[len(prefix):]] = v
    out = {"file": Path(path).name, "arch": m.architecture, "n_layer": m.n_layer, "n_vocab": m.n_tokens,
           "kv": kv, "tensors": m.tensor_bytes}
    # one tensor per line keeps the diff readable
    head = json.dumps({k: v for k, v in out.items() if k != "tensors"}, indent=1)[:-2]
    body = ",\n".join(f"  {json.dumps(n)}: {b}" for n, b in m.tensor_bytes.items())
    print(f'{head},\n "tensors": {{\n{body}\n }}\n}}')


if __name__ == "__main__":
    main(sys.argv[1])
