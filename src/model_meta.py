"""
What /v1/models says about a model's weights, read from the files, not a process

Every configured model gets llama.cpp's rich `meta` all the time, loaded or
not, Strata's included: it comes from the GGUF header (footprint.gguf_meta,
P3-3's reader) of the llama.cpp preset's `model` or the Strata JSON's
`--native` file, as does the tokenizer (tokenizer.ggml.pre, raw) and the
chat template's capabilities (chat_template.probe, of the template the engine
renders: a chat-template-file or Strata pack template, else the header's). Input
modalities come from the mmproj file's own header (clip.has_vision_encoder /
clip.has_audio_encoder) or Strata's `vision` key. Nothing here starts or asks
a process.

A header that cannot be read (a missing file, not GGUF) is logged once and the
model's row simply carries no rich meta; the report never fails over it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from chat_template import TemplateCaps, probe
from config import ModelCfg
from footprint.gguf_meta import read_gguf_meta

# llama_ftype_name (src/llama-model-loader.cpp), by general.file_type: the same string
# llama-server's /v1/models meta.ftype carries for a loaded model.
FTYPE_NAMES: dict[int, str] = {
    0: "all F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K - Medium", 11: "Q3_K - Small", 12: "Q3_K - Medium", 13: "Q3_K - Large",
    14: "Q4_K - Small", 15: "Q4_K - Medium", 16: "Q5_K - Small", 17: "Q5_K - Medium", 18: "Q6_K",
    19: "IQ2_XXS - 2.0625 bpw", 20: "IQ2_XS - 2.3125 bpw", 21: "Q2_K - Small", 22: "IQ3_XS - 3.3 bpw",
    23: "IQ3_XXS - 3.0625 bpw", 24: "IQ1_S - 1.5625 bpw", 25: "IQ4_NL - 4.5 bpw", 26: "IQ3_S - 3.4375 bpw",
    27: "IQ3_S mix - 3.66 bpw", 28: "IQ2_S - 2.5 bpw", 29: "IQ2_M - 2.7 bpw", 30: "IQ4_XS - 4.25 bpw",
    31: "IQ1_M - 1.75 bpw", 32: "BF16", 36: "TQ1_0 - 1.69 bpw ternary", 37: "TQ2_0 - 2.06 bpw ternary",
    38: "MXFP4 MoE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0",
}

# llama_vocab_type (include/llama.h), by tokenizer.ggml.model (src/llama-vocab.cpp)
VOCAB_TYPES: dict[str, int] = {
    "no_vocab": 0, "none": 0, "llama": 1, "gpt2": 2, "hybriddna": 2, "whitespace": 2, "bert": 3,
    "t5": 4, "rwkv": 5, "plamo2": 6, "test": 7, "plamo3": 8,
}


@dataclass(frozen=True)
class FileMeta:
    """
    One model's file-derived report fields

    meta holds llama.cpp's keys (vocab_type, n_vocab, n_ctx_train, n_embd,
    n_params, size, ftype), only those the header carries; input_modalities
    starts with "text".
    """
    meta: dict[str, Any]
    input_modalities: tuple[str, ...] = ("text",)
    tokenizer: str | None = None # tokenizer.ggml.pre as the header writes it ("qwen35", "llama-bpe", ...)
    template: TemplateCaps | None = None # None: no template the router could render
    template_text: str | None = None # that template's source, for /props


def _weights_meta(path: str) -> tuple[dict[str, Any], str | None, TemplateCaps | None, str | None]:
    """llama.cpp's meta keys, the tokenizer name and the embedded chat template's caps and source from one GGUF header."""
    m = read_gguf_meta(path)
    meta: dict[str, Any] = {}
    if m.tokenizer_model is not None and m.tokenizer_model in VOCAB_TYPES:
        meta["vocab_type"] = VOCAB_TYPES[m.tokenizer_model]
    if m.n_tokens is not None:
        meta["n_vocab"] = m.n_tokens
    if m.context_length is not None:
        meta["n_ctx_train"] = m.context_length
    if m.embedding_length is not None:
        meta["n_embd"] = m.embedding_length
    if m.n_params:
        meta["n_params"] = m.n_params
    meta["size"] = sum(m.tensor_bytes.values())
    if m.file_type is not None:
        meta["ftype"] = FTYPE_NAMES.get(m.file_type, f"unknown ({m.file_type})")
    return meta, m.tokenizer_pre, probe(m.chat_template) if m.chat_template else None, m.chat_template or None


def _template_file(path: str) -> tuple[TemplateCaps, str]:
    """The caps and source of a chat template kept in its own file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return probe(text), text


def _mmproj_modalities(path: str) -> tuple[str, ...]:
    """The inputs an mmproj file adds, from its own header: a vision encoder, an audio one, or both."""
    kv = read_gguf_meta(path).arch_kv
    added: list[str] = []
    if kv.get("clip.has_vision_encoder") or any(k.startswith("clip.vision.") for k in kv):
        added.append("image")
    if kv.get("clip.has_audio_encoder") or any(k.startswith("clip.audio.") for k in kv):
        added.append("audio")
    return tuple(added)


class MetaCache:
    """
    File metadata per model, read once per file version (path, size, mtime)

    read() is blocking file I/O (a 27B header reads in ~0.3 s); the router runs
    it off the event loop.
    """

    def __init__(self) -> None:
        self._files: dict[tuple[str, str], tuple[tuple[int, int], Any]] = {}
        self._warned: set[tuple[str, str]] = set()

    def _cached(self, kind: str, path: str, read: Any) -> Any:
        """read(path) through the cache; None (logged once) when the file cannot be read."""
        key = (kind, path)
        try:
            st = os.stat(path)
            version = (st.st_size, st.st_mtime_ns)
            hit = self._files.get(key)
            if hit is not None and hit[0] == version:
                return hit[1]
            value = read(path)
        except (OSError, ValueError) as exc:
            if key not in self._warned:
                self._warned.add(key)
                print(f"[ROUTER] no {kind} metadata from {path!r}: {exc}", flush=True)
            return None
        self._files[key] = (version, value)
        self._warned.discard(key)
        return value

    def read(self, cfg: ModelCfg) -> FileMeta | None:
        """
        The file-derived fields for one model

        Args:
            cfg (ModelCfg): The model

        Returns:
            FileMeta; its meta is empty when the model names no readable weights file
        """
        if cfg.strata is not None:
            weights = cfg.strata.native
            extra: tuple[str, ...] = ("image",) if cfg.strata.vision else ()
        else:
            weights = cfg.facts.model
            extra = ()
            if cfg.facts.mmproj:
                extra = self._cached("mmproj", cfg.facts.mmproj, _mmproj_modalities) or ()
        meta, tokenizer, header_caps, header_text = (
            self._cached("weights", weights, _weights_meta) if weights else None) or ({}, None, None, None)
        source = cfg.template_source()
        if source is None:
            caps, text = None, None
        elif source[0] == "file":
            caps, text = self._cached("template", source[1], _template_file) or (None, None)
        else:
            caps, text = header_caps, header_text
        return FileMeta(meta=dict(meta), input_modalities=("text", *extra), tokenizer=tokenizer, template=caps,
                        template_text=text)
