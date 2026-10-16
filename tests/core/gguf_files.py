"""
Tiny GGUF files for the tests that read weights' headers (/v1/models metadata)

Built with gguf.GGUFWriter, a test dependency only; the router reads them with
its own parser (footprint.gguf_meta).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_model(path: Path, *, n_tokens: int = 6, file_type: int = 17, tokenizer: str = "gpt2",
                pre: str | None = "qwen35", n_ctx_train: int = 262144, chat_template: str | None = None) -> Path:
    """A tiny model GGUF: arch qwen35, two f32 tensors of 4x8 and 8 elements (40 parameters)"""
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "qwen35")
    w.add_context_length(n_ctx_train)
    w.add_embedding_length(5120)
    w.add_block_count(1)
    w.add_file_type(file_type)
    w.add_tokenizer_model(tokenizer)
    if pre is not None:
        w.add_tokenizer_pre(pre)
    if chat_template is not None:
        w.add_chat_template(chat_template)
    w.add_token_list([f"t{i}" for i in range(n_tokens)])
    w.add_tensor("token_embd.weight", np.zeros((4, 8), dtype=np.float32))
    w.add_tensor("output_norm.weight", np.zeros((8,), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_mmproj(path: Path, *, vision: bool = True, audio: bool = False) -> Path:
    """A tiny mmproj GGUF: arch clip, flagged as a vision and/or audio encoder"""
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "clip")
    w.add_bool("clip.has_vision_encoder", vision)
    w.add_bool("clip.has_audio_encoder", audio)
    w.add_tensor("v.patch_embd.weight", np.zeros((8,), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
