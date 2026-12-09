"""Hugging Face `transformers.PreTrainedTokenizer` wrapper for CTOK.

Requires `transformers` (`pip install 'ctok[hf]'` or `pip install transformers`).

Example:
    >>> from ctok.hf import CtokHFTokenizer
    >>> tok = CtokHFTokenizer.from_pretrained("models/ctok_64k")
    >>> batch = tok(["日本語の文章です。", "CTOK is fast."], padding=True, return_tensors="pt")
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ctok import CtokEncoded, CtokTokenizer, resolve_model_path

try:
    from transformers import PreTrainedTokenizer
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "ctok.hf requires `transformers`. Install it with: pip install transformers"
    ) from exc


class CtokHFTokenizer(PreTrainedTokenizer):
    """Hugging Face `PreTrainedTokenizer` backed by the Rust `ctok` engine."""

    vocab_files_names = {"vocab_file": "model.ctok"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file: Union[str, os.PathLike[str]],
        pad_token: Optional[str] = None,
        bos_token: Optional[str] = None,
        eos_token: Optional[str] = None,
        unk_token: Optional[str] = None,
        **kwargs,
    ) -> None:
        resolved = resolve_model_path(vocab_file)
        self.vocab_file = str(resolved)
        self._ctok = CtokTokenizer(resolved)
        self._vocab_cache: Optional[Dict[str, int]] = None
        super().__init__(
            pad_token=pad_token or self._ctok.id_to_piece(self._ctok.pad_token_id),
            bos_token=bos_token or self._ctok.id_to_piece(self._ctok.bos_token_id),
            eos_token=eos_token or self._ctok.id_to_piece(self._ctok.eos_token_id),
            unk_token=unk_token or self._ctok.id_to_piece(self._ctok.utf8_vec_token_id),
            **kwargs,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike[str]],
        *init_inputs,
        **kwargs,
    ) -> "CtokHFTokenizer":
        """Load from a lineup alias (`'16k'`, `'32k'`, `'64k'`), `.ctok` file, or HF directory."""
        p = Path(str(pretrained_model_name_or_path))
        if p.is_file() and p.suffix == ".ctok":
            return cls(vocab_file=str(p), **kwargs)
        if p.is_dir():
            ctok_files = sorted(p.glob("*.ctok"))
            if ctok_files:
                return cls(vocab_file=str(ctok_files[0]), **kwargs)
        if str(pretrained_model_name_or_path).lower() in {
            "8k",
            "ctok_8k",
            "ctok-8k",
            "16k",
            "32k",
            "64k",
            "ctok_16k",
            "ctok_32k",
            "ctok_64k",
            "ctok-16k",
            "ctok-32k",
            "ctok-64k",
            "128k",
            "ctok_128k",
            "ctok-128k",
        }:
            return cls(vocab_file=str(resolve_model_path(pretrained_model_name_or_path)), **kwargs)
        return super().from_pretrained(pretrained_model_name_or_path, *init_inputs, **kwargs)

    @property
    def vocab_size(self) -> int:
        return self._ctok.vocab_size

    def get_vocab(self) -> Dict[str, int]:
        if self._vocab_cache is None:
            self._vocab_cache = self._ctok.get_vocab()
        return dict(self._vocab_cache)

    def _tokenize(self, text: str, **kwargs) -> List[str]:
        ids = self._ctok.encode(text, add_special_tokens=False)
        return [self._ctok.id_to_piece(i) for i in ids]

    def _convert_token_to_id(self, token: str) -> int:
        tid = self._ctok.piece_to_id(token)
        return self._ctok.utf8_vec_token_id if tid is None else tid

    def _convert_id_to_token(self, index: int) -> str:
        return self._ctok.id_to_piece(index)

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        return "".join(tokens)

    def build_inputs_with_special_tokens(
        self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        bos = [self._ctok.bos_token_id]
        eos = [self._ctok.eos_token_id]
        if token_ids_1 is None:
            return bos + token_ids_0 + eos
        return bos + token_ids_0 + eos + token_ids_1 + eos

    def save_vocabulary(
        self, save_directory: str, filename_prefix: Optional[str] = None
    ) -> Tuple[str]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{filename_prefix + '-' if filename_prefix else ''}model.ctok"
        dst = out_dir / name
        if Path(self.vocab_file).resolve() != dst.resolve():
            shutil.copy2(self.vocab_file, dst)
        return (str(dst),)

    def encode_v2(self, text: str, add_special_tokens: bool = False) -> CtokEncoded:
        """Lossless CTOK v2 encoding preserving `<UTF8_VEC>` codepoints."""
        return self._ctok.encode_v2(text, add_special_tokens=add_special_tokens)

    def decode_v2(self, encoded: CtokEncoded, skip_special_tokens: bool = False) -> str:
        """Lossless CTOK v2 decoding."""
        return self._ctok.decode_v2(encoded, skip_special_tokens=skip_special_tokens)
