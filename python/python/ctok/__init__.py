"""CTOK — Japanese-first Picky-SuperToken + Minimum-Token DP tokenizer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from ctok._ctok import (
    CtokDirBasis,
    CtokEncoded,
    CtokTokenizer as _RustCtokTokenizer,
)

__version__ = "1.0.0"
__all__ = [
    "CtokTokenizer",
    "CtokEncoded",
    "CtokDirBasis",
    "load",
    "resolve_model_path",
]

_LINEUP_ALIASES = {
    "8k": "ctok_8k",
    "ctok_8k": "ctok_8k",
    "ctok-8k": "ctok_8k",
    "16k": "ctok_16k",
    "ctok_16k": "ctok_16k",
    "ctok-16k": "ctok_16k",
    "32k": "ctok_32k",
    "ctok_32k": "ctok_32k",
    "ctok-32k": "ctok_32k",
    "64k": "ctok_64k",
    "ctok_64k": "ctok_64k",
    "ctok-64k": "ctok_64k",
    "128k": "ctok_128k",
    "ctok_128k": "ctok_128k",
    "ctok-128k": "ctok_128k",
    "256k": "ctok_256k",
    "ctok_256k": "ctok_256k",
    "ctok-256k": "ctok_256k",
}


def resolve_model_path(model_or_path: Union[str, os.PathLike[str]]) -> Path:
    """Resolve a lineup alias (`'16k'`, `'32k'`, `'64k'`), directory, or `.ctok` file path."""
    raw = str(model_or_path)
    p = Path(raw)
    if p.is_file():
        return p
    if p.is_dir():
        ctok_files = sorted(p.glob("*.ctok"))
        if ctok_files:
            return ctok_files[0]

    canonical = _LINEUP_ALIASES.get(raw.lower())
    if canonical is not None:
        rel = Path(canonical) / f"{canonical}.ctok"
        candidates: List[Path] = []
        env_dir = os.environ.get("CTOK_MODELS_DIR")
        if env_dir:
            candidates.append(Path(env_dir) / rel)
            candidates.append(Path(env_dir) / f"{canonical}.ctok")
        candidates.append(Path.cwd() / "models" / rel)
        # Editable / repo-checkout layout: python/python/ctok/__init__.py -> repo/models/...
        repo_root = Path(__file__).resolve().parents[3]
        candidates.append(repo_root / "models" / rel)
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"Could not locate prebuilt model '{raw}'. Pass an explicit path to a .ctok file "
            f"or set CTOK_MODELS_DIR to the directory containing ctok_16k/ctok_32k/ctok_64k."
        )

    raise FileNotFoundError(f"CTOK model file not found: {raw}")


class CtokTokenizer:
    """Fast Rust-backed CTOK tokenizer with tiktoken / Hugging Face style API.

    Examples:
        >>> import ctok
        >>> tok = ctok.load("64k")
        >>> ids = tok.encode("日本語のテキスト")
        >>> tok.decode(ids)
        '日本語のテキスト'
        >>> enc = tok.encode_v2("𰻞𰻞亭で🦀")
        >>> tok.decode_v2(enc)
        '𰻞𰻞亭で🦀'
    """

    __slots__ = ("_tok", "model_path")

    def __init__(self, path: Union[str, os.PathLike[str]]) -> None:
        resolved = resolve_model_path(path)
        self._tok = _RustCtokTokenizer(str(resolved))
        self.model_path: Optional[Path] = resolved

    @classmethod
    def from_pretrained(cls, name_or_path: Union[str, os.PathLike[str]]) -> "CtokTokenizer":
        """Load a CTOK tokenizer from a lineup name (`'16k'`, `'32k'`, `'64k'`), directory, or `.ctok` file."""
        return cls(name_or_path)

    @classmethod
    def from_bytes(cls, data: bytes) -> "CtokTokenizer":
        """Load a CTOK tokenizer directly from raw `.ctok` bytes."""
        inst = cls.__new__(cls)
        inst._tok = _RustCtokTokenizer.from_bytes(data)
        inst.model_path = None
        return inst

    @property
    def vocab_size(self) -> int:
        return self._tok.vocab_size

    @property
    def version(self) -> int:
        return self._tok.version

    @property
    def pad_token_id(self) -> int:
        return self._tok.pad_token_id

    @property
    def bos_token_id(self) -> int:
        return self._tok.bos_token_id

    @property
    def rev_bos_token_id(self) -> int:
        return self._tok.rev_bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._tok.eos_token_id

    @property
    def utf8_vec_token_id(self) -> int:
        return self._tok.utf8_vec_token_id

    @property
    def unk_token_id(self) -> int:
        return self._tok.utf8_vec_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encode a string into token IDs."""
        return self._tok.encode(text, add_special_tokens)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into a string."""
        return self._tok.decode(list(ids), skip_special_tokens)

    def encode_v2(self, text: str, add_special_tokens: bool = False) -> CtokEncoded:
        """Losslessly encode text into `CtokEncoded(ids, utf8_codepoints)`."""
        return self._tok.encode_v2(text, add_special_tokens)

    def decode_v2(self, encoded: CtokEncoded, skip_special_tokens: bool = False) -> str:
        """Losslessly decode a `CtokEncoded` object back to the exact original string."""
        return self._tok.decode_v2(encoded, skip_special_tokens)

    def encode_batch(
        self, texts: Sequence[str], add_special_tokens: bool = False
    ) -> List[List[int]]:
        """Parallel batch encode (releases the GIL and uses Rust Rayon threads)."""
        return self._tok.encode_batch(list(texts), add_special_tokens)

    def encode_v2_batch(
        self, texts: Sequence[str], add_special_tokens: bool = False
    ) -> List[CtokEncoded]:
        """Parallel lossless batch encode (releases the GIL)."""
        return self._tok.encode_v2_batch(list(texts), add_special_tokens)

    def decode_batch(
        self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> List[str]:
        """Parallel batch decode."""
        return self._tok.decode_batch([list(s) for s in sequences], skip_special_tokens)

    def tokenize(self, text: str) -> List[str]:
        """Split text into token piece strings."""
        return self._tok.tokenize(text)

    def id_to_piece(self, token_id: int) -> str:
        return self._tok.id_to_piece(token_id)

    def piece_to_id(self, piece: str) -> Optional[int]:
        return self._tok.piece_to_id(piece)

    def get_vocab(self) -> Dict[str, int]:
        return self._tok.get_vocab()

    def __call__(
        self,
        text: Union[str, Sequence[str]],
        *,
        add_special_tokens: bool = False,
        padding: bool = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, Union[List[int], List[List[int]]]]:
        """Hugging Face style call interface returning `input_ids` and `attention_mask`."""
        single = isinstance(text, str)
        seqs = (
            [self.encode(text, add_special_tokens=add_special_tokens)]
            if single
            else self.encode_batch(text, add_special_tokens=add_special_tokens)
        )
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]

        masks = [[1] * len(s) for s in seqs]
        if padding and len(seqs) > 1:
            target = max((len(s) for s in seqs), default=0)
            if max_length is not None and truncation:
                target = min(target, max_length)
            pad_id = self.pad_token_id
            seqs = [s + [pad_id] * (target - len(s)) for s in seqs]
            masks = [m + [0] * (target - len(m)) for m in masks]

        if single:
            return {"input_ids": seqs[0], "attention_mask": masks[0]}
        return {"input_ids": seqs, "attention_mask": masks}

    def __len__(self) -> int:
        return self._tok.vocab_size

    def __repr__(self) -> str:
        return repr(self._tok)


def load(model_or_path: Union[str, os.PathLike[str]] = "64k") -> CtokTokenizer:
    """Convenience loader: `ctok.load('64k')` or `ctok.load('path/to/model.ctok')`."""
    return CtokTokenizer.from_pretrained(model_or_path)
