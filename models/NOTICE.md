# Third-Party Data Notices for Prebuilt CTOK Models

The source code in this repository is licensed under the **Apache License 2.0**
(see [`../LICENSE`](../LICENSE)).

The prebuilt vocabulary and glyph files in `models/ctok_{8k,16k,32k,64k,128k}/` (`*.ctok`, `*.glyph`)
were constructed using publicly available third-party linguistic resources. If you redistribute
these model files, please review and comply with the upstream terms below:

1. **Japanese Wikipedia**
   - Used for Japanese subword frequency statistics and vocabulary training.
   - License: Creative Commons Attribution-ShareAlike (CC BY-SA 4.0)
   - Source: https://dumps.wikimedia.org/jawiki/

2. **FineWeb-Edu (HuggingFaceFW)**
   - Used for general English 2-word SuperToken and sentence-punctuation frequency statistics.
   - License: ODC-By 1.0
   - Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu

2. **Mozc Open-Source Japanese Input Method Dictionary**
   - Used for single-kanji JIS coverage checks and rare/advanced kanji compound harvesting.
   - License: BSD-3-Clause (with accompanying dictionary-data notices; see the Mozc repository).
   - Source: https://github.com/google/mozc

3. **Qwen Tokenizer Vocabulary**
   - Used as a reference list for harvesting high-frequency English words and ASCII identifiers.
   - License: Apache License 2.0 (Qwen open-weight releases; see the corresponding model card).
   - Source: https://huggingface.co/Qwen

4. **JIS X 0208 / JIS X 0213 Character Lists (`crates/ctok-train/data/`)**
   - Standard Japanese Industrial Standards kanji level 1–3 codepoint lists and variant mappings
     used to guarantee single-token kanji coverage.

> Note: Neither the raw training corpus snapshots nor any proprietary dictionary (such as the
> Oxford English Dictionary) are included in or used by this repository.
