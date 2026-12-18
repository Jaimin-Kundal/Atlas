"""Token counting with the exact tokenizer the embedding model uses (ADR-003).

Chunk sizes are measured in bge tokens, not characters or words, because the model's hard limit is
512 tokens. Counting with any other tokenizer could let a chunk silently exceed it.
"""

from pathlib import Path

from tokenizers import Tokenizer


class BgeTokenCounter:
    def __init__(self, model_path: Path) -> None:
        tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        tokenizer.no_truncation()  # we must see the true length, never a capped one
        tokenizer.no_padding()
        self._tokenizer = tokenizer

    def count(self, text: str) -> int:
        """Number of content tokens, excluding the [CLS]/[SEP] the model adds."""
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def split_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        """Hard-split text into pieces of at most max_tokens tokens, cutting on token boundaries.

        Last-resort fallback for text with no usable separators (e.g. a very long URL or base64
        blob). Uses the tokenizer's character offsets, so no text is lost or altered.
        """
        offsets = self._tokenizer.encode(text, add_special_tokens=False).offsets
        pieces: list[str] = []
        for start in range(0, len(offsets), max_tokens):
            window = offsets[start : start + max_tokens]
            begin = window[0][0]
            end = offsets[start + max_tokens][0] if start + max_tokens < len(offsets) else len(text)
            piece = text[begin:end].strip()
            if piece:
                pieces.append(piece)
        return pieces
