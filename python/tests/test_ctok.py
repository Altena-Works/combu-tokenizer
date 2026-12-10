from pathlib import Path

import pytest

import ctok
from ctok import CtokDirBasis, CtokEncoded, CtokTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "size,expected_v",
    [
        ("8k", 8192),
        ("16k", 16384),
        ("32k", 32768),
        ("64k", 65536),
        ("128k", 131072),
        ("256k", 262144),
    ],
)
def test_lineup_load_and_basic_roundtrip(size: str, expected_v: int) -> None:
    tok = ctok.load(size)
    assert tok.vocab_size == expected_v
    assert len(tok) == expected_v
    assert tok.version == 5
    assert tok.pad_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 3
    assert tok.utf8_vec_token_id == 4

    sample = "日本語の自然言語処理では、CTOK 64k が高い圧縮率を達成します。"
    ids = tok.encode(sample)
    assert len(ids) > 0
    assert tok.decode(ids) == sample


def test_lossless_v2_roundtrip_emoji_and_oov() -> None:
    tok = CtokTokenizer.from_pretrained("64k")
    cases = [
        "𰻞𰻞亭で🦀を食べる。",
        "家族👨‍👩‍👧‍👦とカフェ☕へ行く\r\nタブ\t区切り",
        "が\u3099 (NFD) と 葛\U000E0100 (IVS) と \u200bZWSP",
        "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }",
    ]
    for text in cases:
        enc = tok.encode_v2(text)
        assert isinstance(enc, CtokEncoded)
        assert tok.decode_v2(enc) == text


def test_special_tokens_and_call_interface() -> None:
    tok = ctok.load("64k")
    ids = tok.encode("こんにちは", add_special_tokens=True)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert tok.decode(ids, skip_special_tokens=True) == "こんにちは"

    single = tok("日本語テスト")
    assert single["input_ids"] == tok.encode("日本語テスト")
    assert single["attention_mask"] == [1] * len(single["input_ids"])

    batch = tok(["短い", "これは少し長めの日本語テキストです。"], padding=True)
    assert len(batch["input_ids"]) == 2
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1])
    assert sum(batch["attention_mask"][0]) < len(batch["input_ids"][0])
    assert all(m == 1 for m in batch["attention_mask"][1])


def test_parallel_batch_matches_single() -> None:
    tok = ctok.load("32k")
    texts = [
        "東京都渋谷区で会議があります。",
        "Rust + CUDA で高速に動作します。",
        "𰻞𰻞亭で🦀を食べる。",
        "",
    ]
    batch_ids = tok.encode_batch(texts)
    assert batch_ids == [tok.encode(t) for t in texts]
    assert tok.decode_batch(batch_ids[:2]) == texts[:2]

    batch_v2 = tok.encode_v2_batch(texts)
    assert [tok.decode_v2(e) for e in batch_v2] == texts


def test_vocab_and_tokenize() -> None:
    tok = ctok.load("64k")
    pieces = tok.tokenize("日本のmeetingで🦀を処理します。")
    assert "".join(pieces) == "日本のmeetingで🦀を処理します。"
    assert tok.id_to_piece(tok.pad_token_id) == "[PAD]"
    assert tok.piece_to_id("[PAD]") == tok.pad_token_id
    assert tok.id_to_piece(tok.utf8_vec_token_id) == "<UTF8_VEC>"
    vocab = tok.get_vocab()
    assert len(vocab) == tok.vocab_size


def test_from_bytes_and_dir_basis(tmp_path: Path) -> None:
    ctok_path = REPO_ROOT / "models" / "ctok_16k" / "ctok_16k.ctok"
    glyph_path = REPO_ROOT / "models" / "ctok_16k" / "ctok_16k.glyph"

    tok_bytes = CtokTokenizer.from_bytes(ctok_path.read_bytes())
    assert tok_bytes.vocab_size == 16384
    assert tok_bytes.decode(tok_bytes.encode("テスト")) == "テスト"

    if glyph_path.exists():
        basis = CtokDirBasis(str(glyph_path))
        assert basis.vocab_size == 16384
        assert basis.dim == 32
        vec = basis.token_dir_vec(100)
        assert len(vec) == 32
    else:
        import struct

        synth = tmp_path / "synth.glyph"
        v_sz, dim = 16, 32
        header = b"KGLY" + struct.pack("<III", 1, v_sz, dim)
        body = struct.pack(f"<{v_sz * dim}f", *([0.25] * (v_sz * dim)))
        synth.write_bytes(header + body)
        basis = CtokDirBasis(str(synth))
        assert basis.vocab_size == v_sz
        assert basis.dim == dim
        assert len(basis.token_dir_vec(0)) == dim


def test_bit_packed_multi_digit_arithmetic_v2() -> None:
    tok = ctok.load("64k")
    enc = tok.encode_v2("2026")
    assert enc.ids == [tok.utf8_vec_token_id]
    assert len(enc.utf8_codepoints) == 1
    assert tok.decode_v2(enc) == "2026"
    assert tok.tokenize("2026年12月10日") == ["2026", "年", "12", "月", "10", "日"]

    for expr in [
        "12345 + 67890 = 80235",
        "007 0000 3.1415926535 12345678 1234567890123",
        "a 5 b 123456 c 1234567 d 12345678",
    ]:
        e = tok.encode_v2(expr)
        assert tok.decode_v2(e) == expr
        assert "".join(tok.tokenize(expr)) == expr


def test_hangul_bit_pack_crlf_and_edge_cases() -> None:
    for size in ("8k", "64k", "256k"):
        tok = ctok.load(size)
        assert tok.piece_to_id("") is None
        cases = [
            "안녕하세요 대한민국 한 한국 한국어",
            " 가나다라마바사아자차카타파하가나다라마바사아자차카타파하가나다라마바사아자차카타파하",
            "line1\r\n 5\r\n 123456\r\n 한\r\n    let x = 42;\r\n",
            "自然语言处理，机器学习；“深度”学习与《算法》导论。",
            "가힣 \uABFF\uAC00\uD7A3\uD7A4",
        ]
        for s in cases:
            enc = tok.encode_v2(s)
            assert tok.decode_v2(enc) == s
            assert "".join(tok.tokenize(s)) == s
