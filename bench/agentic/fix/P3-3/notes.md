Planted in fdba18c's src/footprint/gguf_meta.py (bugs.patch; the session never sees this file):
1. The MTP-block boundary is `i > n_layer - nextn`: the first MTP block counts as dense/expert, not nextn.
2. The cut-file check is `data_start + off >= size`: a zero-byte last tensor (data starts at EOF) is refused as truncated.
3. A multiarchitecture tie goes to the last declared namespace (`arch_names.index(a)` lost its minus sign).
Red on the planted tree: 8 of 66 in tests/unit/test_gguf_meta.py (3 real-file tests skip: the 27B and 35B files are gone); the rest passes.
