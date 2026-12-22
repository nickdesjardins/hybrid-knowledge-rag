"""Read one PDF page and say how much of it was read.

MuPDF does not stop at a damaged page. It raises nothing, drops what it cannot read and writes a
line in its own log, so that log is checked after every page. There is one log for the whole
process, which is safe here because all parsing runs on one thread (see ``pdf_parser``).

This module loads PyMuPDF, so ``pdf_parser`` imports it only when there is a PDF to parse.
"""

from __future__ import annotations

import re

import pymupdf

from app.ingestion.pdf_parser import PageText, TextBlock, clean_block_text
from app.schemas import PageStatus
from app.textnorm import one_line

#: With fewer letters and digits than this, a page under a large image is a scan with a stamp.
FEW_LETTERS = 300
#: Images that cover this share of the page are the page itself, not a picture on it.
LARGE_IMAGE_SHARE = 0.5
#: A page with more marks or a larger picture is not blank. Drawing it to make sure could stop
#: the service for seconds, or take more memory than a small server has. Counting the marks of a
#: map takes seconds too, so they are counted only when the page's content is short.
MAX_BYTES_TO_COUNT = 200_000
MAX_MARKS_TO_DRAW = 500
MAX_PIXELS_TO_DRAW = 4_000_000
MAX_ERROR_CHARS = 200

#: What MuPDF logs when it drops text, or reads it with a damaged font. Sometimes nothing was
#: lost, but the log does not say so: a false alarm is better than a page that is missing in
#: silence.
_LOST_TEXT_RE = re.compile(
    r"premature end|may not be correct|end of file|rest of page|during interpretation"
    r"|^syntax error|incorrect data check|cannot load|cannot draw text|cannot find xobject"
    r"|ignoring xobject|content stream is not a stream|invalid indirect reference"
    r"|no builtin cmap|hex string|bfrange|bfchar",
    re.IGNORECASE,
)


def read_page(document: pymupdf.Document, page_number: int) -> PageText:
    """The text of one page and its status. Whatever goes wrong stays on this page."""
    result = PageText(page_number=page_number, text="")
    try:
        page = document.load_page(page_number - 1)
        # This empties the log. reset_mupdf_warnings() is not enough: MuPDF would still remember
        # its last line, and would not write it again when this page has the same trouble.
        pymupdf.TOOLS.mupdf_warnings()
        result.blocks = _text_blocks(page, page_number)
        result.text = "\n\n".join(block.text for block in result.blocks)
        result.error = _logged(_LOST_TEXT_RE)
        letters = _count_letters(result.text)
        if result.error is None and letters < FEW_LETTERS:
            result.status, result.error = _look_closer(document, page, letters)
    except Exception as exc:  # noqa: BLE001 - one bad page must not stop the others
        result.error = plain_error(str(exc) or type(exc).__name__)
    if result.error is not None:
        has_text = _count_letters(result.text) > 0
        result.status = PageStatus.PARTLY_READ if has_text else PageStatus.FAILED
        # MuPDF keeps fonts and pictures for the next pages, and complains about a damaged one
        # only when it loads it. Forget them, so that every page that uses it is told.
        pymupdf.TOOLS.store_shrink(100)
    return result


def _text_blocks(page: pymupdf.Page, page_number: int) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    for block in page.get_text("blocks"):
        # (x0, y0, x1, y1, text, block_no, block_type) - block_type 0 == text
        if len(block) >= 7 and block[6] != 0:
            continue
        cleaned = clean_block_text(block[4])
        if not cleaned:
            continue
        bbox = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
        blocks.append(TextBlock(page_number=page_number, text=cleaned, bbox=bbox))
    return blocks


def _count_letters(text: str) -> int:
    """Letters and digits only: a lone bullet or rule is not text."""
    return sum(map(str.isalnum, text))


def _look_closer(
    document: pymupdf.Document, page: pymupdf.Page, letters: int
) -> tuple[PageStatus, str | None]:
    """The status of a page with little or no text, from what else is on it."""
    large_image = _image_share(page) >= LARGE_IMAGE_SHARE
    if letters:
        return (PageStatus.PARTLY_READ if large_image else PageStatus.READ), None
    if large_image or not _looks_empty(page):
        return PageStatus.IMAGE_WITHOUT_TEXT, None
    # Nothing to see. It is blank only when the page exists and MuPDF read it without trouble.
    # The log comes first: _is_missing can add the trouble of other pages to it.
    trouble = _logged()
    error = "the page is missing from the file" if _is_missing(document, page) else trouble
    return (PageStatus.FAILED if error else PageStatus.BLANK), error


def _image_share(page: pymupdf.Page) -> float:
    """The share of the page that images cover, from 0 to 1. A place counts only once."""
    # Image boxes ignore the page's rotation, so they are compared with the unrotated page.
    width, height = page.rect.width, page.rect.height
    if page.rotation % 180:
        width, height = height, width
    # With the second flag, the box of a cropped image is the part of it that can be seen.
    flags = pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_MEDIABOX_CLIP
    rows = [0] * 100  # the page as 100 rows of 100 cells: one bit for each cell that is covered
    for image in page.get_textpage(flags=flags).extractIMGINFO():
        # A little wider than it is: a hair between two strips of a scan must not cost a row.
        left, top, right, bottom = (
            round(min(max(100 * edge / size + extra, 0), 100))
            for edge, size, extra in zip(
                image["bbox"], (width, height) * 2, (-0.05, -0.05, 0.05, 0.05), strict=True
            )
        )
        for row in range(top, bottom):
            rows[row] |= (1 << right) - (1 << left)
    return sum(row.bit_count() for row in rows) / 10_000


def _looks_empty(page: pymupdf.Page) -> bool:
    """True when a small picture of the page has only one colour."""
    if len(page.read_contents()) > MAX_BYTES_TO_COUNT:
        return False
    if len(page.get_bboxlog()) > MAX_MARKS_TO_DRAW:
        return False
    if any(i["width"] * i["height"] > MAX_PIXELS_TO_DRAW for i in page.get_image_info()):
        return False
    width, height = page.rect.width, page.rect.height
    zoom = min(0.5, 600 / max(width, height))
    # Whole pixels, or the last row and column of a coloured page would have another shade.
    columns, rows = max(1, round(width * zoom)), max(1, round(height * zoom))
    picture = page.get_pixmap(
        matrix=pymupdf.Matrix(columns / width, rows / height),
        colorspace=pymupdf.csGRAY,
        alpha=False,
    )
    # Not Pixmap.is_unicolor, which takes a hundred times longer on a page that is blank.
    return len(set(picture.samples)) == 1


def _is_missing(document: pymupdf.Document, page: pymupdf.Page) -> bool:
    """A damaged file can list a page that it does not hold. MuPDF then shows an empty page."""
    try:
        keys = document.xref_get_keys(page.xref)
        kind = document.xref_get_key(page.xref, "Type")
    except ValueError:  # no such object in the file
        return True
    # Without a key it is no page: a repair puts an empty object in the place of a lost one.
    return not keys or kind not in (("name", "/Page"), ("null", "null"))


def _logged(pattern: re.Pattern[str] | None = None) -> str | None:
    """The first line of MuPDF's log since the page was loaded, or the first with ``pattern``."""
    for line in pymupdf.TOOLS.mupdf_warnings(reset=0).splitlines():
        if pattern is None or pattern.search(line):
            return plain_error(line)
    return None


def plain_error(message: str) -> str:
    """A library's message made safe to store and show."""
    return one_line(message)[:MAX_ERROR_CHARS] or "unknown error"
