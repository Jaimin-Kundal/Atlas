"""File parsing: Markdown, HTML, text and PDF (with page numbers)."""

import pymupdf
import pytest

from backend.ingestion.parsing import DocumentParseError, parse


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    data: bytes = doc.tobytes()  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return data


def test_markdown_headings_become_section_paths() -> None:
    md = "# Deploying\nIntro text.\n## Batch jobs\nRun batches.\n# Monitoring\nWatch it."
    sections = parse(md.encode(), "guide.md")
    assert [s.heading for s in sections] == [
        "Deploying",
        "Deploying > Batch jobs",
        "Monitoring",
    ]
    assert sections[1].text == "Batch jobs\nRun batches."  # heading kept in its section text


def test_markdown_escapes_are_removed() -> None:
    (section,) = parse(b"Use the REST API\\. Set `max\\_tokens`\\!", "a.md")
    assert section.text == "Use the REST API. Set `max_tokens`!"


def test_hash_lines_inside_code_blocks_are_not_headings() -> None:
    md = "# Setup\n```bash\n# install deps\npip install x\n```\nDone."
    sections = parse(md.encode(), "a.md")
    assert [s.heading for s in sections] == ["Setup"]
    assert "# install deps" in sections[0].text


def test_html_drops_scripts_and_keeps_headings() -> None:
    html = (
        "<html><head><style>p{color:red}</style><script>alert(1)</script></head>"
        "<body><h1>Domains</h1><p>Connect a domain &amp; DNS.</p>"
        "<h2>Steps</h2><ul><li>One</li><li>Two</li></ul></body></html>"
    )
    sections = parse(html.encode(), "page.html")
    joined = " ".join(s.text for s in sections)
    assert "alert" not in joined and "color" not in joined
    assert "Connect a domain & DNS." in joined
    assert sections[-1].heading == "Domains > Steps"


def test_text_normalizes_newlines_and_blank_lines() -> None:
    (section,) = parse(b"line one  \r\n\r\n\r\n\r\nline two\r\n", "a.txt")
    assert section.text == "line one\n\nline two"
    assert section.page is None


@pytest.mark.parametrize(
    ("data", "filename", "message"),
    [
        (b"\xff\xfe\x00bad", "a.txt", "UTF-8"),
        (b"text\x00with nul", "a.txt", "NUL"),
        (b"MZ\x90\x00", "a.exe", "unsupported"),
        (b"not really a pdf", "a.pdf", "not a PDF"),
    ],
)
def test_bad_input_raises_clear_errors(data: bytes, filename: str, message: str) -> None:
    with pytest.raises(DocumentParseError, match=message):
        parse(data, filename)


def test_pdf_keeps_page_numbers() -> None:
    sections = parse(make_pdf(["First page text", "", "Third page text"]), "doc.pdf")
    assert [(s.page, s.text) for s in sections] == [
        (1, "First page text"),
        (3, "Third page text"),  # empty page 2 skipped, numbering preserved
    ]


def test_pdf_without_text_is_rejected() -> None:
    with pytest.raises(DocumentParseError, match="no extractable text"):
        parse(make_pdf(["", ""]), "scan.pdf")
