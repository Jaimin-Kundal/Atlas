"""Turn raw file bytes into text sections, keeping page numbers and headings as metadata.

Supported: Markdown, plain text, HTML (stdlib parser), text-based PDF (PyMuPDF). Scanned PDFs
(images only) have no extractable text and are rejected; OCR is out of scope (MVP_PLAN section 4).
"""

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import ClassVar

import pymupdf

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


@dataclass(frozen=True)
class Section:
    text: str
    page: int | None = None  # 1-based PDF page
    heading: str | None = None  # e.g. "Deploying models > Batch deployments"


class DocumentParseError(Exception):
    """The file is of a supported type but its content cannot be read."""


def extension_of(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


def parse(data: bytes, filename: str) -> list[Section]:
    ext = extension_of(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(f"unsupported file type: {ext or '(none)'}")
    if ext == ".pdf":
        return _parse_pdf(data)
    text = _decode_utf8(data)
    if ext in {".md", ".markdown"}:
        return _parse_markdown(text)
    if ext in {".html", ".htm"}:
        return _parse_html(text)
    return _non_empty([Section(_normalize(text))])


# ---------- helpers ----------


def _decode_utf8(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("text file is not valid UTF-8") from exc
    if "\x00" in text:
        raise DocumentParseError("text file contains NUL bytes (binary content?)")
    return text.removeprefix("\ufeff")


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)  # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


def _non_empty(sections: list[Section]) -> list[Section]:
    return [s for s in sections if s.text]


# ---------- Markdown ----------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# Backslash escapes of Markdown punctuation, e.g. "API\." in the IBM corpus -> "API."
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~<\"'])")


def _parse_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, title) of the current heading path
    lines: list[str] = []
    in_code = False

    def flush() -> None:
        body = _normalize(_MD_ESCAPE.sub(r"\1", "\n".join(lines)))
        heading = " > ".join(title for _, title in stack) or None
        sections.append(Section(body, heading=heading))
        lines.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code  # never treat "# comment" inside code as a heading
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), _MD_ESCAPE.sub(r"\1", match.group(2)).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            lines.append(title)  # keep the heading text searchable inside its section
        else:
            lines.append(line)
    flush()
    return _non_empty(sections)


# ---------- HTML ----------


class _HtmlText(HTMLParser):
    _SKIP: ClassVar[frozenset[str]] = frozenset({"script", "style", "noscript", "template", "svg"})
    _BLOCK: ClassVar[frozenset[str]] = frozenset(
        {"p", "div", "br", "li", "tr", "section", "article", "pre", "table", "ul", "ol"}
    )
    _HEADINGS: ClassVar[dict[str, int]] = {"h1": 1, "h2": 2, "h3": 3}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[Section] = []
        self._parts: list[str] = []
        self._skip_depth = 0
        self._heading_level: int | None = None
        self._heading_parts: list[str] = []
        self._stack: list[tuple[int, str]] = []

    def _flush(self) -> None:
        heading = " > ".join(t for _, t in self._stack) or None
        self.sections.append(Section(_normalize("".join(self._parts)), heading=heading))
        self._parts.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._HEADINGS:
            self._flush()
            self._heading_level, self._heading_parts = self._HEADINGS[tag], []
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._HEADINGS and self._heading_level is not None:
            title = " ".join("".join(self._heading_parts).split())
            while self._stack and self._stack[-1][0] >= self._heading_level:
                self._stack.pop()
            if title:
                self._stack.append((self._heading_level, title))
                self._parts.append(title + "\n")
            self._heading_level = None
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        (self._heading_parts if self._heading_level is not None else self._parts).append(data)


def _parse_html(text: str) -> list[Section]:
    parser = _HtmlText()
    parser.feed(text)
    parser.close()
    parser._flush()
    return _non_empty(parser.sections)


# ---------- PDF ----------


def _parse_pdf(data: bytes) -> list[Section]:
    if not data.startswith(b"%PDF-"):
        raise DocumentParseError("not a PDF file")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:  # type: ignore[no-untyped-call]
            if pdf.needs_pass:
                raise DocumentParseError("encrypted PDFs are not supported")
            sections = [
                Section(_normalize(page.get_text("text")), page=number)
                for number, page in enumerate(pdf, start=1)
            ]
    except DocumentParseError:
        raise
    except Exception as exc:  # PyMuPDF raises several internal error types
        raise DocumentParseError(f"unreadable PDF: {exc}") from exc
    sections = _non_empty(sections)
    if not sections:
        raise DocumentParseError("PDF has no extractable text (scanned PDFs are not supported)")
    return sections
