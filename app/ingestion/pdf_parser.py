"""PDF text extraction that preserves page boundaries and block coordinates (PyMuPDF).

Each page is decomposed into layout blocks. A block carries its bounding box (PDF points) so the
chunker can treat it as a paragraph-level structural unit instead of splitting on raw characters.
Each page also gets a status (``PageStatus``), so nobody has to guess which pages were not read.

PyMuPDF does not support multithreaded use of its shared context, so all parsing runs on one
dedicated worker thread (the event loop stays free; concurrent uploads queue behind each other).
"""

from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import PurePath

from app.errors import PDFParseError, PDFTooLargeError
from app.schemas import PageReport, PageStatus, UnreadPage
from app.textnorm import fold_compat, one_line

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
# Only a lowercase-to-lowercase break is a hyphenation artefact ("valida-\ntion"). Hard hyphens
# in identifiers and compounds ("SOP-QA-\n017", "COVID-\n19", "2023-\n2024") must survive.
_SOFT_HYPHEN_BREAK_RE = re.compile(r"([a-z])-\n([a-z])")
_HARD_HYPHEN_BREAK_RE = re.compile(r"-\n(?=\S)")
_SOFT_HYPHEN_RE = re.compile(r"­\n?")

_PDF_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pymupdf")


@dataclass(slots=True)
class TextBlock:
    page_number: int  # 1-indexed
    text: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points


@dataclass(slots=True)
class PageText:
    page_number: int  # 1-indexed
    text: str
    blocks: list[TextBlock] = field(default_factory=list)
    status: PageStatus = PageStatus.READ
    error: str | None = None  # what the PDF library reported about a damaged page


@dataclass(slots=True)
class ParsedDocument:
    title: str
    filename: str
    pages: list[PageText]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def pages_read(self) -> int:
        return sum(page.status is PageStatus.READ for page in self.pages)

    @property
    def unread_pages(self) -> list[UnreadPage]:
        """Every page that was not read completely, and why."""
        return [
            UnreadPage(page_number=page.page_number, status=page.status, error=page.error)
            for page in self.pages
            if page.status is not PageStatus.READ
        ]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)


def clean_block_text(raw: str) -> str:
    """Normalise a block: fold ligatures, undo hyphenation, keep hard hyphens, collapse whitespace.

    Compatibility folding turns typographic ligatures such as "ﬁ" into plain letters, so
    full-text search and keyword queries see "defines" rather than "deﬁnes". Superscripts,
    subscripts and fractions are kept ("10³" must not become "103"); see ``app.textnorm``.
    """
    text = fold_compat(raw).replace("\x00", "")  # PostgreSQL refuses this character
    text = _SOFT_HYPHEN_RE.sub("", text)
    text = _SOFT_HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _HARD_HYPHEN_BREAK_RE.sub("-", text)
    text = text.replace("\n", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _title_from(filename: str, metadata: dict[str, str], explicit: str | None) -> str:
    stem = PurePath(filename).stem.replace("_", " ").replace("-", " ")
    titles = (one_line(title or "") for title in (explicit, metadata.get("title"), stem))
    return next(filter(None, titles), "Untitled document")


def parse_pdf_bytes(
    data: bytes,
    filename: str,
    title: str | None = None,
    *,
    max_pages: int | None = None,
) -> ParsedDocument:
    """Extract text from PDF bytes, page by page, block by block.

    One bad page does not stop the others: ``page_reader`` gives every page a status. A whole
    file is refused with ``PDFParseError`` when it is not a readable PDF, needs a password or has
    no text at all (scans need OCR, which is out of scope for this engine), and with
    ``PDFTooLargeError`` when it has more than ``max_pages`` pages (checked before any text is
    extracted). The messages follow the file's name: "scan.pdf was refused: ...".
    """
    if not data:
        raise PDFParseError("the file is empty.")
    # Imported here, not at module import: a deployed demo with a seeded corpus never parses a
    # PDF, and PyMuPDF costs ~26 MB of resident memory just by being loaded.
    import pymupdf

    from app.ingestion.page_reader import read_page

    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if not document.is_pdf:  # PyMuPDF also opens a web page or a picture named .pdf
                raise PDFParseError("it is not a PDF.")
            if document.is_encrypted and not document.authenticate(""):
                raise PDFParseError("it is protected by a password.")
            # The first call can make MuPDF repair a damaged file, and still answer 0.
            page_count = document.page_count or document.page_count
            if not page_count:
                raise PDFParseError("no pages were found in it. It may be damaged.")
            if max_pages is not None and page_count > max_pages:
                raise PDFTooLargeError(
                    f"it has {page_count} pages, and the limit is {max_pages} (MAX_PDF_PAGES)."
                )
            metadata = {k: str(v) for k, v in (document.metadata or {}).items() if v}
            pages = [read_page(document, number) for number in range(1, page_count + 1)]
    except PDFParseError:
        raise
    except Exception as exc:  # PyMuPDF raises a few different exception types
        logger.info("An upload could not be opened: %s", exc)
        if "encryption" in str(exc.__cause__):  # by a certificate, for example
            raise PDFParseError("it is protected in a way that cannot be opened here.") from exc
        raise PDFParseError("it cannot be opened. It is damaged, or it is not a PDF.") from exc

    parsed = ParsedDocument(
        title=_title_from(filename, metadata, title),
        filename=filename,
        pages=pages,
        metadata=metadata,
    )
    if not any(page.status in (PageStatus.READ, PageStatus.PARTLY_READ) for page in pages):
        raise PDFParseError(_no_text(parsed))
    return parsed


def _no_text(parsed: ParsedDocument) -> str:
    report = PageReport(
        pages_count=parsed.page_count,
        pages_read=parsed.pages_read,
        unread_pages=parsed.unread_pages,
    )
    message = f"no text was found in it. {report.pages_summary}"
    if any(page.status is PageStatus.IMAGE_WITHOUT_TEXT for page in parsed.pages):
        message += " Reading an image needs text recognition (OCR), which is not available here."
    return message


async def parse_pdf_bytes_async(
    data: bytes,
    filename: str,
    title: str | None = None,
    *,
    max_pages: int | None = None,
) -> ParsedDocument:
    """Run the blocking PyMuPDF parse on the dedicated single worker thread."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _PDF_EXECUTOR, lambda: parse_pdf_bytes(data, filename, title, max_pages=max_pages)
    )
