# `ctok` (Python bindings)

Fast Rust-backed Python bindings and Hugging Face `PreTrainedTokenizer` wrapper for
[combu-tokenizer (`CTOK`)](https://github.com/Altena-Works/combu-tokenizer) — a Japanese-first
Picky-SuperToken + Minimum-Token DP tokenizer (`16k / 32k / 64k`).

## Install

```sh
pip install ./python
# Optional: Hugging Face `transformers` wrapper
pip install "./python[hf]"
```

## Quick start

```python
import ctok

# Load from lineup alias ('16k', '32k', '64k') or explicit .ctok path
tok = ctok.load("64k")

# Standard tiktoken / Hugging Face style API
ids = tok.encode("日本語のテキストを高速にトークナイズします。")
text = tok.decode(ids)

# Lossless v2 API (preserves emoji, IVS, CJK Ext-B via <UTF8_VEC>)
enc = tok.encode_v2("𰻞𰻞亭で🦀を食べる。")
assert tok.decode_v2(enc) == "𰻞𰻞亭で🦀を食べる。"

# Parallel batch encoding (releases GIL, uses Rust Rayon threads)
batch_ids = tok.encode_batch(["文1", "文2"])

# Callable HF-style dict output (no transformers dependency required)
out = tok(["短い", "少し長めの日本語テキストです。"], padding=True)
# -> {"input_ids": [[...], [...]], "attention_mask": [[1, ..., 0], [1, ..., 1]]}
```

## Hugging Face `transformers` wrapper

```python
from ctok.hf import CtokHFTokenizer

tok = CtokHFTokenizer.from_pretrained("models/ctok_64k")
batch = tok(["日本語の文章です。", "CTOK is fast."], padding=True, return_tensors="pt")
```
