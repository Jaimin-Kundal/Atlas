"""Token-aware chunking with LangChain's RecursiveCharacterTextSplitter (ADR-003).

Two steps:
1. Pack: consecutive small sections on the same page are merged up to the target size, so a
   glossary letter heading ("C") or a one-line section does not become a useless chunk of its
   own. A packed chunk is labelled with the sections' shared heading path ("Glossary").
2. Split: anything still larger than the target is split by LangChain's splitter, which prefers
   natural boundaries (paragraph, line, sentence, word) and measures size in bge tokens.

Chunks never span two PDF pages, and every chunk keeps its page/heading metadata. Fragments
with no letter or digit (e.g. a lone table border "|") are dropped.

Guarantee: no chunk exceeds hard_max_tokens (510 = model limit 512 minus [CLS]/[SEP]), so the
embedding model never truncates. Text with no usable separators is hard-split on token
boundaries instead.
"""

import re
from dataclasses import dataclass

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.ingestion.parsing import Section
from backend.ingestion.tokens import BgeTokenCounter

_HAS_CONTENT = re.compile(r"[^\W_]")  # at least one letter or digit


@dataclass(frozen=True)
class ChunkDraft:
    text: str
    token_count: int
    page: int | None
    section: str | None


class TokenAwareSplitter:
    def __init__(
        self,
        counter: BgeTokenCounter,
        *,
        chunk_tokens: int = 450,
        overlap_tokens: int = 50,
        hard_max_tokens: int = 510,
    ) -> None:
        if not 0 <= overlap_tokens < chunk_tokens <= hard_max_tokens:
            raise ValueError("need 0 <= overlap < chunk_tokens <= hard_max_tokens")
        self._counter = counter
        self._chunk_tokens = chunk_tokens
        self._hard_max = hard_max_tokens
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_tokens,
            chunk_overlap=overlap_tokens,
            length_function=counter.count,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",  # sentences keep their full stop
        )

    def split(self, sections: list[Section]) -> list[ChunkDraft]:
        docs = [
            LCDocument(page_content=s.text, metadata={"page": s.page, "section": s.heading})
            for s in self._pack(sections)
        ]
        drafts: list[ChunkDraft] = []
        for doc in self._splitter.split_documents(docs):
            for text in self._enforce_ceiling(doc.page_content.strip()):
                drafts.append(
                    ChunkDraft(
                        text=text,
                        token_count=self._counter.count(text),
                        page=doc.metadata["page"],
                        section=doc.metadata["section"],
                    )
                )
        return drafts

    def _pack(self, sections: list[Section]) -> list[Section]:
        packed: list[Section] = []
        group: list[Section] = []

        def flush() -> None:
            if group:
                packed.append(
                    Section(
                        "\n\n".join(s.text for s in group),
                        page=group[0].page,
                        heading=_common_heading([s.heading for s in group]),
                    )
                )
                group.clear()

        for section in sections:
            if group and (
                section.page != group[0].page
                or self._counter.count("\n\n".join([*(s.text for s in group), section.text]))
                > self._chunk_tokens
            ):
                flush()
            group.append(section)
        flush()
        return packed

    def _enforce_ceiling(self, text: str) -> list[str]:
        if not _HAS_CONTENT.search(text):
            return []  # e.g. a lone "|" left over from a Markdown table: nothing to search
        if self._counter.count(text) <= self._hard_max:
            return [text]
        return self._counter.split_by_tokens(text, self._chunk_tokens)


def _common_heading(headings: list[str | None]) -> str | None:
    """Longest shared heading path: ["Glossary > C", "Glossary > D"] -> "Glossary"."""
    paths = [h.split(" > ") for h in headings if h]
    if not paths:
        return None
    common: list[str] = []
    for parts in zip(*paths, strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return " > ".join(common) if common else paths[0][0]
