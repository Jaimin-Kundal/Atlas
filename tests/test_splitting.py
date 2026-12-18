"""Token-aware chunking with the real bge tokenizer (ADR-003)."""

import hashlib
import itertools
import re
from pathlib import Path

import pytest

from backend.ingestion.parsing import Section
from backend.ingestion.splitting import TokenAwareSplitter
from backend.ingestion.tokens import BgeTokenCounter


def long_text(sentences: int) -> str:
    return " ".join(
        f"Sentence {i} explains how deployment space {i} stores model assets."
        for i in range(sentences)
    )


def test_chunks_respect_size_and_keep_metadata(splitter: TokenAwareSplitter) -> None:
    sections = [Section(long_text(300), page=4, heading="Deploy > Spaces")]
    drafts = splitter.split(sections)

    assert len(drafts) > 3
    assert all(d.token_count <= 450 for d in drafts)
    assert all((d.page, d.section) == (4, "Deploy > Spaces") for d in drafts)


def test_no_sentence_is_lost(splitter: TokenAwareSplitter) -> None:
    drafts = splitter.split([Section(long_text(200))])
    found = {int(n) for d in drafts for n in re.findall(r"Sentence (\d+) ", d.text)}
    assert found == set(range(200))


def test_consecutive_chunks_overlap(splitter: TokenAwareSplitter) -> None:
    drafts = splitter.split([Section(long_text(200))])
    for first, second in itertools.pairwise(drafts):
        tail_numbers = set(re.findall(r"Sentence (\d+) ", first.text)[-3:])
        assert tail_numbers & set(re.findall(r"Sentence (\d+) ", second.text))


def test_pages_are_never_merged(splitter: TokenAwareSplitter) -> None:
    drafts = splitter.split([Section("Page one.", page=1), Section("Page two.", page=2)])
    assert [(d.text, d.page) for d in drafts] == [("Page one.", 1), ("Page two.", 2)]


def test_small_sections_are_packed_under_their_shared_heading(
    splitter: TokenAwareSplitter,
) -> None:
    sections = [
        Section("C", heading="Glossary > C"),
        Section("catalog\nA place to store assets.", heading="Glossary > C > catalog"),
        Section("D", heading="Glossary > D"),
        Section("deployment\nA served model.", heading="Glossary > D > deployment"),
    ]
    (draft,) = splitter.split(sections)
    assert draft.section == "Glossary"
    assert draft.text.startswith("C\n\ncatalog") and draft.text.endswith("A served model.")


def test_packing_stops_at_the_target_size(splitter: TokenAwareSplitter) -> None:
    sections = [Section(long_text(15), heading=f"Part {i}") for i in range(10)]
    drafts = splitter.split(sections)
    assert 1 < len(drafts) < 10  # packed, but not into one oversized chunk
    assert all(d.token_count <= 450 for d in drafts)
    assert all(d.section and d.section.startswith("Part") for d in drafts)


def blob(length_hashes: int) -> str:
    """Text with no spaces, newlines or sentences, and no repeating pattern."""
    return "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(length_hashes))


def test_text_without_separators_is_split_without_gaps(splitter: TokenAwareSplitter) -> None:
    text = blob(250)
    drafts = splitter.split([Section(text)])
    assert len(drafts) > 1
    assert all(d.token_count <= 510 for d in drafts)
    # The chunks tile the text in order: first starts at 0, last ends at the end, and each next
    # chunk starts no later than the previous one ends (overlap allowed, gaps not).
    end = 0
    for d in drafts:
        start = text.find(d.text)
        assert 0 <= start <= end
        end = start + len(d.text)
    assert text.startswith(drafts[0].text)
    assert end == len(text)


def test_token_fallback_split_is_complete_and_bounded(tokenizer_path: Path) -> None:
    counter = BgeTokenCounter(tokenizer_path)
    text = long_text(60)
    pieces = counter.split_by_tokens(text, 100)
    assert len(pieces) > 1
    assert all(counter.count(p) <= 100 for p in pieces)
    assert " ".join(pieces).split() == text.split()  # every word kept, in order, no overlap


def test_long_unbroken_strings_are_one_unknown_token(tokenizer_path: Path) -> None:
    """WordPiece maps any >100-char run without whitespace to a single [UNK] token.

    The count still matches what the model sees (so no truncation), but such strings carry no
    meaning for semantic search; keyword search still indexes them. Documented limitation.
    """
    assert BgeTokenCounter(tokenizer_path).count(blob(10)) == 1


def test_empty_input_gives_no_chunks(splitter: TokenAwareSplitter) -> None:
    assert splitter.split([]) == []


def test_punctuation_only_fragments_are_dropped(splitter: TokenAwareSplitter) -> None:
    assert splitter.split([Section("|"), Section("---", page=2)]) == []


def test_invalid_sizes_are_rejected(splitter: TokenAwareSplitter) -> None:
    counter: BgeTokenCounter = splitter._counter
    with pytest.raises(ValueError):
        TokenAwareSplitter(counter, chunk_tokens=600, hard_max_tokens=510)
    with pytest.raises(ValueError):
        TokenAwareSplitter(counter, chunk_tokens=100, overlap_tokens=100)
