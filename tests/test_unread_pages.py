"""What was read of every page: its status, the sentence, and every place that says it.

The PDFs are built here. The damaged ones are damaged in ways that raise no error in PyMuPDF,
because those are the pages that used to disappear without a word.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.database import _decode_unread_pages
from app.ingestion import page_reader
from app.ingestion.pdf_parser import ParsedDocument, clean_block_text, parse_pdf_bytes
from app.main import Components, create_app
from app.schemas import PageReport, PageStatus, UnreadPage

from .conftest import FakeGenerator, InMemoryStore, make_mixed_pdf, make_pdf, picture_of_text

READ, IMAGE, PARTLY, BLANK, FAILED = (
    PageStatus.READ,
    PageStatus.IMAGE_WITHOUT_TEXT,
    PageStatus.PARTLY_READ,
    PageStatus.BLANK,
    PageStatus.FAILED,
)
MIXED_SUMMARY = "1 of 3 pages read. Page 2 is an image without text. Page 3 is blank."
STAMP = "RECEIVED 12 MARCH 2026"
LINES = [f"Line {n:02d}: batch records are kept for seven years." for n in range(1, 41)]


def _statuses(document: ParsedDocument) -> list[PageStatus]:
    return [page.status for page in document.pages]


# -------------------------------------------------------------------------- the parser


def test_every_page_gets_a_status() -> None:
    document = parse_pdf_bytes(make_mixed_pdf(), "mixed.pdf")
    assert _statuses(document) == [READ, IMAGE, BLANK]
    assert (document.page_count, document.pages_read) == (3, 1)
    assert document.unread_pages == [
        UnreadPage(page_number=2, status=IMAGE),
        UnreadPage(page_number=3, status=BLANK),
    ]
    assert "seven years" in document.pages[0].text
    assert document.pages[1].text == document.pages[2].text == ""


def _scan(page: pymupdf.Page) -> None:
    page.insert_image(page.rect, pixmap=picture_of_text())


def _scan_in_strips(page: pymupdf.Page) -> None:
    for top in range(0, 842, 100):
        strip = pymupdf.Rect(0, top, 595, min(top + 100, 842))
        page.insert_image(strip, pixmap=picture_of_text(), keep_proportion=False)


def _scan_in_thin_strips(page: pymupdf.Page) -> None:
    """200 strips with a hair between them. Every second edge is in the middle of a grid row."""
    page.insert_image(pymupdf.Rect(0, 0, 1, 1), pixmap=picture_of_text())
    name = page.get_images()[0][7]
    strips = "".join(f"q 583 0 0 4.2 6 {n * 4.21:.2f} cm /{name} Do Q\n" for n in range(200))
    page.parent.update_stream(page.get_contents()[-1], strips.encode())


def _stamped(draw: Callable[[pymupdf.Page], None]) -> Callable[[pymupdf.Page], None]:
    def drawn(page: pymupdf.Page) -> None:
        draw(page)
        page.insert_text((330, 40), STAMP)

    return drawn


def _recognised_scan(page: pymupdf.Page) -> None:
    _scan(page)
    hidden = " ".join(LINES)
    page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), hidden, fontsize=11, render_mode=3)


def _logo(page: pymupdf.Page) -> None:
    page.insert_image(pymupdf.Rect(40, 30, 120, 90), pixmap=picture_of_text())


def _cropped_scan(page: pymupdf.Page) -> None:
    """A tenth of the page shows a corner of a picture that would cover all of it."""
    with pymupdf.open() as scan:
        _scan(scan.new_page(width=1800, height=2600))
        corner = pymupdf.Rect(0, 0, 200, 250)
        page.show_pdf_page(pymupdf.Rect(60, 60, 260, 310), scan, 0, clip=corner)


def _picture_on_its_shadow(page: pymupdf.Page) -> None:
    """Twice a third of the page, in the same place."""
    for _ in range(2):
        place = pymupdf.Rect(60, 100, 535, 450)
        page.insert_image(place, pixmap=picture_of_text(), keep_proportion=False)


def _background(colour: tuple[float, float, float]) -> Callable[[pymupdf.Page], None]:
    return lambda page: page.draw_rect(page.rect, color=None, fill=colour)


@pytest.mark.parametrize(
    ("draw", "expected"),
    [
        pytest.param(lambda page: page.insert_text((72, 72), "Appendix A"), READ, id="few words"),
        pytest.param(_scan, IMAGE, id="scan"),
        pytest.param(_scan_in_strips, IMAGE, id="scan in strips"),
        pytest.param(_logo, IMAGE, id="logo only"),
        pytest.param(lambda page: page.draw_line((72, 72), (523, 72)), IMAGE, id="drawing only"),
        pytest.param(_stamped(_scan), PARTLY, id="scan with a stamp"),
        pytest.param(_stamped(_scan_in_strips), PARTLY, id="strips with a stamp"),
        pytest.param(_stamped(_scan_in_thin_strips), PARTLY, id="thin strips with a stamp"),
        pytest.param(_stamped(_logo), READ, id="logo and a few words"),
        pytest.param(_stamped(_cropped_scan), READ, id="cropped picture and a few words"),
        pytest.param(_stamped(_picture_on_its_shadow), READ, id="picture on its shadow"),
        pytest.param(_recognised_scan, READ, id="scan with its text recognised"),
        pytest.param(lambda page: page.insert_text((72, 72), "- . -"), IMAGE, id="only marks"),
        pytest.param(lambda page: None, BLANK, id="nothing"),
        pytest.param(_background((1, 1, 1)), BLANK, id="white background"),
        pytest.param(_background((1, 0.98, 0.9)), BLANK, id="cream background"),
    ],
)
def test_kinds_of_pages(draw: Callable[[pymupdf.Page], None], expected: PageStatus) -> None:
    with pymupdf.open(stream=make_pdf([["A typed page."]]), filetype="pdf") as document:
        draw(document.new_page(width=595, height=842))
        data = document.tobytes()
    parsed = parse_pdf_bytes(data, "kinds.pdf")
    assert _statuses(parsed) == [READ, expected]
    assert parsed.pages[1].error is None


@pytest.mark.parametrize("unit", ["1", "2", "0.5"])  # how many points one unit of the page is
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_a_turned_scan_still_covers_the_whole_page(rotation: int, unit: str) -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=595, height=842)
        page.insert_image(page.rect, pixmap=picture_of_text(), keep_proportion=False)
        page.insert_text((330, 40), STAMP)
        page.set_rotation(rotation)
        document.xref_set_key(page.xref, "UserUnit", unit)
        data = document.tobytes()
    assert _statuses(parse_pdf_bytes(data, "turned.pdf")) == [PARTLY]


def _many_lines(page: pymupdf.Page) -> None:
    shape = page.new_shape()
    for n in range(page_reader.MAX_MARKS_TO_DRAW + 1):
        shape.draw_line((50, 50 + n), (500, 60 + n))
        shape.finish()
    shape.commit()


def _huge_picture(page: pymupdf.Page) -> None:
    picture = pymupdf.Pixmap(
        pymupdf.csGRAY, (0, 0, 2000, page_reader.MAX_PIXELS_TO_DRAW // 2000 + 1)
    )
    picture.clear_with(255)
    page.insert_image(pymupdf.Rect(40, 30, 120, 90), pixmap=picture)


def _map(page: pymupdf.Page) -> None:
    page.draw_line((72, 72), (523, 72))
    mark = b"0 0 9 9 re f\n"
    marks = mark * (page_reader.MAX_BYTES_TO_COUNT // len(mark) + 1)
    page.parent.update_stream(page.get_contents()[-1], marks)


@pytest.mark.parametrize(
    ("draw", "slow"),
    [(_many_lines, "get_pixmap"), (_huge_picture, "get_pixmap"), (_map, "get_bboxlog")],
)
def test_a_page_that_would_be_slow_to_draw_is_not_drawn(
    draw: Callable[[pymupdf.Page], None], slow: str, monkeypatch
) -> None:
    def never(page: pymupdf.Page, **kwargs: object) -> None:
        raise AssertionError(f"{slow} was called")

    with pymupdf.open(stream=make_pdf([["A typed page."]]), filetype="pdf") as document:
        draw(document.new_page(width=595, height=842))
        data = document.tobytes()
    monkeypatch.setattr(pymupdf.Page, slow, never)
    assert _statuses(parse_pdf_bytes(data, "drawing.pdf")) == [READ, IMAGE]


def _long_pdf() -> bytes:
    """Three pages of 40 lines each, every page in one stream."""
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page(width=595, height=842)
            for n, line in enumerate(LINES):
                page.insert_text((72, 60 + 18 * n), line)
            page.clean_contents()
        return document.tobytes()


def _damaged(change: Callable[[bytes], bytes]) -> bytes:
    """The same file after ``change`` has been made to the compressed text of page 2."""
    with pymupdf.open(stream=_long_pdf(), filetype="pdf") as document:
        stream = document[1].get_contents()[0]
        packed = change(zlib.compress(document.xref_stream(stream)))
        document.update_stream(stream, packed, compress=False)
        document.xref_set_key(stream, "Filter", "/FlateDecode")
        return document.tobytes()


def test_a_damaged_page_fails_alone_and_says_why() -> None:
    document = parse_pdf_bytes(_damaged(lambda data: b"\x55" * len(data)), "damaged.pdf")
    assert _statuses(document) == [READ, FAILED, READ]
    assert document.pages[1].text == ""
    assert document.unread_pages[0].error


def test_a_page_cut_in_the_middle_is_partly_read() -> None:
    document = parse_pdf_bytes(_damaged(lambda data: data[: len(data) // 2]), "cut.pdf")
    assert _statuses(document) == [READ, PARTLY, READ]
    page = document.pages[1]
    assert LINES[0] in page.text and LINES[-1] not in page.text  # what is left is kept
    assert "premature end" in (page.error or "")


def test_a_wrong_checksum_is_told() -> None:
    """Here only the checksum is wrong. MuPDF says the same, and no more, when letters changed."""
    document = parse_pdf_bytes(_damaged(lambda data: data[:-4] + b"\0\0\0\0"), "checksum.pdf")
    assert _statuses(document) == [READ, PARTLY, READ]
    assert LINES[-1] in document.pages[1].text
    assert "incorrect data check" in (document.pages[1].error or "")


def _without_end(data: bytes) -> bytes:
    """``data`` compressed, but without the mark that says where it ends."""
    packer = zlib.compressobj()
    return packer.compress(data) + packer.flush(zlib.Z_SYNC_FLUSH)


def test_the_same_trouble_on_two_pages_in_a_row_is_told_twice() -> None:
    """MuPDF does not write a line again when it equals the one before."""

    def first_lines(packed: bytes) -> bytes:
        text = zlib.decompress(packed)
        return _without_end(text[: text.index(b"ET Q", len(text) // 2) + 4])

    with pymupdf.open(stream=_damaged(first_lines), filetype="pdf") as document:
        page = document.new_page(1, width=595, height=842)  # right before the page that is cut
        picture = page.insert_image(pymupdf.Rect(40, 30, 120, 90), pixmap=picture_of_text())
        document.update_stream(picture, _without_end(document.xref_stream(picture)), compress=False)
        document.xref_set_key(picture, "Filter", "/FlateDecode")
        data = document.tobytes()
    parsed = parse_pdf_bytes(data, "twice.pdf")
    assert LINES[0] in parsed.pages[2].text and LINES[-1] not in parsed.pages[2].text
    assert _statuses(parsed) == [READ, IMAGE, PARTLY, READ]


def test_a_page_that_lost_its_text_is_not_read_because_a_form_field_is_left() -> None:
    with pymupdf.open(stream=_long_pdf(), filetype="pdf") as document:
        page = document[1]
        field = pymupdf.Widget()
        field.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        field.field_name, field.field_value = "signed", "N. Roy, 12 March"
        field.rect = pymupdf.Rect(72, 790, 300, 810)
        page.add_widget(field)
        document.update_object(page.get_contents()[0], "<< >>")
        data = document.tobytes()
    parsed = parse_pdf_bytes(data, "field.pdf")
    assert _statuses(parsed) == [READ, PARTLY, READ]
    assert parsed.pages[1].text == "N. Roy, 12 March"


def _spoil_the_letter_table(document: pymupdf.Document, font: int) -> None:
    table = int(document.xref_get_key(font, "ToUnicode")[1].split()[0])
    document.update_stream(table, b"\x55" * 300, compress=False)
    document.xref_set_key(table, "Filter", "/FlateDecode")


def _spoil_the_font(document: pymupdf.Document, font: int) -> None:
    document.xref_set_key(font, "DescendantFonts", "null")


@pytest.mark.parametrize("spoil", [_spoil_the_letter_table, _spoil_the_font])
def test_a_damaged_font_is_told_on_every_page_that_uses_it(
    spoil: Callable[[pymupdf.Document, int], None],
) -> None:
    """MuPDF loads a font once, so it complains only on the first page that uses it."""
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page(width=595, height=842)
            page.insert_font(fontname="F0", fontbuffer=pymupdf.Font("helv").buffer)
            for n, line in enumerate(LINES):
                page.insert_text((72, 60 + 18 * n), line, fontname="F0")
        data = document.tobytes(garbage=4)  # the three pages now share one font
    assert _statuses(parse_pdf_bytes(data, "font.pdf")) == [READ, READ, READ]
    with pymupdf.open(stream=data, filetype="pdf") as document:
        spoil(document, document.get_page_fonts(0)[0][0])
        data = document.tobytes()
    parsed = parse_pdf_bytes(data, "font.pdf")
    assert _statuses(parsed) == [PARTLY, PARTLY, PARTLY]
    assert not any(LINES[0] in page.text for page in parsed.pages)


def test_a_blank_page_is_not_blamed_for_its_neighbour() -> None:
    with pymupdf.open(stream=_long_pdf(), filetype="pdf") as document:
        document.new_page(width=595, height=842)
        data = document.tobytes()
    second = data.index(b"/Rotate 0", data.index(b"/Rotate 0") + 1)
    damaged = data[:second] + b" " + data[second + 1 :]  # one byte of the second page's object
    assert _statuses(parse_pdf_bytes(damaged, "blamed.pdf")) == [READ, FAILED, READ, BLANK]


def test_a_file_that_is_repaired_while_it_is_opened_is_not_refused() -> None:
    """Its list of pages is damaged: PyMuPDF first says 0 pages, then repairs it and says 12."""
    pages = make_pdf([[f"Batch record {n}."] for n in range(1, 13)])
    with pymupdf.open(stream=pages, filetype="pdf") as document:
        data = document.tobytes(use_objstms=1, deflate=True)
    start = data.index(b"stream", data.index(b"/ObjStm")) + 7
    end = data.index(b"endstream", start)
    cut = start + (end - start) * 9 // 10
    parsed = parse_pdf_bytes(data[:cut] + b"\0" * (end - cut) + data[end:], "repaired.pdf")
    assert parsed.page_count == 12
    assert 0 < parsed.pages_read < 12
    assert parsed.pages[0].text == "Batch record 1."


def test_a_page_that_the_file_does_not_hold_is_not_called_blank() -> None:
    with pymupdf.open(stream=_long_pdf(), filetype="pdf") as document:
        document.update_object(document[1].xref, "<< /Type /Oops >>")
        data = document.tobytes()
    parsed = parse_pdf_bytes(data, "missing.pdf")
    assert _statuses(parsed) == [READ, FAILED, READ]
    assert parsed.unread_pages[0].error == "the page is missing from the file"


def test_a_page_whose_object_is_lost_is_not_called_blank() -> None:
    """One damaged byte: MuPDF repairs the file and puts an empty object in the page's place."""
    with pymupdf.open(stream=_long_pdf(), filetype="pdf") as document:
        header = f"\n{document[1].xref} 0 obj".encode()
    damaged = _long_pdf().replace(header, header[:-1] + b"x")
    parsed = parse_pdf_bytes(damaged, "lost.pdf")
    assert _statuses(parsed) == [READ, FAILED, READ]
    assert parsed.unread_pages[0].error == "the page is missing from the file"


def test_an_exception_on_one_page_does_not_stop_the_others(monkeypatch) -> None:
    get_text = pymupdf.Page.get_text

    def failing(page: pymupdf.Page, *args: object, **kwargs: object) -> object:
        if page.number == 1:
            raise RuntimeError("no more\x00 memory\nfor this page")
        return get_text(page, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", failing)
    document = parse_pdf_bytes(_long_pdf(), "error.pdf")
    assert _statuses(document) == [READ, FAILED, READ]
    assert document.unread_pages[0].error == "no more memory for this page"


def test_an_error_after_the_text_was_read_keeps_the_text(monkeypatch) -> None:
    def failing(page: pymupdf.Page) -> float:
        raise RuntimeError("no images today")

    monkeypatch.setattr(page_reader, "_image_share", failing)
    document = parse_pdf_bytes(make_pdf([["A short page."]]), "images.pdf")
    assert _statuses(document) == [PARTLY]
    assert document.pages[0].text == "A short page."


def test_library_messages_are_safe_to_store_and_show() -> None:
    assert page_reader.plain_error("bad\x00 xref\r\n(12 0 R)\ud800") == "bad xref (12 0 R)"
    assert page_reader.plain_error("\x00") == "unknown error"
    assert len(page_reader.plain_error("x" * 5000)) == page_reader.MAX_ERROR_CHARS


# ------------------------------------------------------------------------ the sentence


def _summary(count: int, *unread: tuple[int, PageStatus, str | None]) -> str:
    pages = [UnreadPage(page_number=n, status=status, error=error) for n, status, error in unread]
    return PageReport(
        pages_count=count, pages_read=count - len(pages), unread_pages=pages
    ).pages_summary


def test_the_sentence_reads_like_a_person_wrote_it() -> None:
    assert _summary(40, (12, IMAGE, None), (13, IMAGE, None), (30, BLANK, None)) == (
        "37 of 40 pages read. Pages 12 and 13 are images without text. Page 30 is blank."
    )
    assert _summary(3) == "3 of 3 pages read."
    assert _summary(1) == "1 of 1 page read."


def test_the_sentence_shortens_runs_and_keeps_every_reason() -> None:
    images = [(n, IMAGE, None) for n in (3, 7, 8, 9, 10, 20)]
    assert _summary(20, *images) == (
        "14 of 20 pages read. Pages 3, 7 to 10 and 20 are images without text."
    )
    assert _summary(
        9,
        (1, BLANK, None),
        (2, FAILED, "bad font"),
        (4, PARTLY, None),
        (5, PARTLY, "premature end of data"),
        (7, FAILED, "bad xref"),
    ) == (
        "4 of 9 pages read. Page 4 is partly read (a little text over a large image). "
        "Page 5 is partly read (premature end of data). "
        "Pages 2 and 7 could not be read (first error: bad font). Page 1 is blank."
    )


@pytest.mark.parametrize("known", [{}, {"pages_read": 4}, {"unread_pages": []}])
def test_a_document_nobody_checked_never_counts_as_read(known: dict) -> None:
    report = PageReport(pages_count=4, **known)
    assert report.pages_summary.startswith("Not checked")
    assert not report.fully_read


@pytest.mark.parametrize("stored", [None, "not json", "{}", '[{"page_number": 0}]', [1], 7])
def test_an_unreadable_stored_report_means_not_checked(stored: object) -> None:
    assert _decode_unread_pages(stored) is None


def test_a_stored_report_is_read_as_text_or_as_a_list() -> None:
    pages = [UnreadPage(page_number=2, status=IMAGE)]
    assert _decode_unread_pages('[{"page_number": 2, "status": "image_without_text"}]') == pages
    assert _decode_unread_pages([{"page_number": 2, "status": "image_without_text"}]) == pages
    assert _decode_unread_pages("[]") == []


# --------------------------------------------------- the upload, the listing, the answer


async def _upload(client: AsyncClient, data: bytes, filename: str) -> Response:
    return await client.post("/api/v1/ingest", files={"file": (filename, data, "application/pdf")})


async def _ask(client: AsyncClient, **more: str) -> dict:
    question = {"query": "How long must batch records be retained?", **more}
    response = await client.post("/api/v1/query", json=question)
    assert response.status_code == 200, response.text
    return response.json()


async def test_the_upload_answer_names_the_unread_pages(client: AsyncClient) -> None:
    response = await _upload(client, make_mixed_pdf(), "mixed.pdf")
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["pages_count"], body["pages_read"]) == (3, 1)
    assert body["unread_pages"] == [
        {"page_number": 2, "status": "image_without_text", "error": None},
        {"page_number": 3, "status": "blank", "error": None},
    ]
    assert body["pages_summary"] == MIXED_SUMMARY


async def test_the_listing_and_the_web_page_keep_saying_it(
    client: AsyncClient, store: InMemoryStore, sample_pdf_bytes: bytes
) -> None:
    await store.store_document(title="Old", filename="old.pdf", chunks=[], page_count=4)
    await _upload(client, make_mixed_pdf(), "mixed.pdf")
    await _upload(client, sample_pdf_bytes, "typed.pdf")
    for path in ("/api/v1/documents", "/playground/config"):
        old, mixed, typed = (await client.get(path)).json()["documents"]
        assert old["pages_read"] is None and old["unread_pages"] is None
        assert old["pages_summary"].startswith("Not checked")
        assert mixed["pages_summary"] == MIXED_SUMMARY
        assert [page["page_number"] for page in mixed["unread_pages"]] == [2, 3]
        assert typed["pages_summary"] == "3 of 3 pages read." and typed["unread_pages"] == []


@pytest.mark.parametrize(
    ("mode", "status"),
    [("grounded", "answered"), ("insufficient", "insufficient_context"), ("refused", "refused")],
)
async def test_an_answer_names_the_searched_documents_with_unread_pages(
    client: AsyncClient,
    store: InMemoryStore,
    generator: FakeGenerator,
    sample_pdf_bytes: bytes,
    mode: str,
    status: str,
) -> None:
    await _upload(client, sample_pdf_bytes, "typed.pdf")
    mixed = (await _upload(client, make_mixed_pdf(), "mixed.pdf")).json()
    await store.store_document(title="Old", filename="old.pdf", chunks=[], page_count=4)
    generator.mode = mode
    body = await _ask(client)
    assert body["status"] == status
    found, unchecked = body["documents_not_fully_read"]
    assert found["document_id"] == mixed["document_id"]
    assert found["document_title"] == mixed["title"]
    assert found["pages_summary"] == MIXED_SUMMARY
    assert unchecked["document_title"] == "Old"
    assert unchecked["pages_summary"].startswith("Not checked")


async def test_an_answer_leaves_out_the_documents_it_did_not_search(
    client: AsyncClient, sample_pdf_bytes: bytes
) -> None:
    typed = (await _upload(client, sample_pdf_bytes, "typed.pdf")).json()
    mixed = (await _upload(client, make_mixed_pdf(), "mixed.pdf")).json()
    body = await _ask(client, filter_document_id=typed["document_id"])
    assert body["documents_not_fully_read"] == []
    body = await _ask(client, filter_document_id=mixed["document_id"])
    assert [d["document_id"] for d in body["documents_not_fully_read"]] == [mixed["document_id"]]


async def test_it_is_said_even_when_no_passage_was_found(
    client: AsyncClient, store: InMemoryStore
) -> None:
    unread = [UnreadPage(page_number=1, status=IMAGE)]
    await store.store_document(
        title="Scan", filename="s.pdf", chunks=[], page_count=1, pages_read=0, unread_pages=unread
    )
    body = await _ask(client)
    assert body["status"] == "insufficient_context" and body["retrieved_passages"] == []
    assert body["documents_not_fully_read"][0]["pages_summary"] == (
        "0 of 1 page read. Page 1 is an image without text."
    )


# ------------------------------------------------------------------------ whole files


def _scans() -> bytes:
    with pymupdf.open() as document:
        for _ in range(2):
            _scan(document.new_page(width=595, height=842))
        return document.tobytes()


def _protected_by_a_certificate() -> bytes:
    data = make_mixed_pdf()
    trailer = data.index(b"<<", data.rindex(b"trailer")) + 2
    entry = b"/Encrypt<</Filter/Adobe.PubSec/V 4/R 4>>"
    return data[:trailer] + entry + data[trailer:]


def _locked() -> bytes:
    with pymupdf.open(stream=make_mixed_pdf(), filetype="pdf") as document:
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader"
        )


@pytest.mark.parametrize(
    ("filename", "build", "limits", "status", "reason"),
    [
        ("empty.pdf", lambda: b"", {}, 400, "the file is empty."),
        (
            "junk.pdf",
            lambda: b"not a pdf at all",
            {},
            400,
            "it cannot be opened. It is damaged, or it is not a PDF.",
        ),
        (
            "count.pdf",
            lambda: _long_pdf().replace(b"/Count 3", b"/Count -3"),
            {},
            400,
            "it cannot be opened. It is damaged, or it is not a PDF.",
        ),
        (
            "pages.pdf",
            lambda: _long_pdf().replace(b"/Count 3", b"/Count 0"),
            {},
            400,
            "no pages were found in it. It may be damaged.",
        ),
        ("web.pdf", lambda: b"<html><body>Sign in</body></html>", {}, 400, "it is not a PDF."),
        ("locked.pdf", _locked, {}, 400, "it is protected by a password."),
        (
            "contract.pdf",
            _protected_by_a_certificate,
            {},
            400,
            "it is protected in a way that cannot be opened here.",
        ),
        (
            "scans.pdf",
            _scans,
            {},
            400,
            "no text was found in it. 0 of 2 pages read. Pages 1 and 2 are images without text. "
            "Reading an image needs text recognition (OCR), which is not available here.",
        ),
        (
            "long.pdf",
            make_mixed_pdf,
            {"max_pdf_pages": 2},
            413,
            "it has 3 pages, and the limit is 2 (MAX_PDF_PAGES).",
        ),
        (
            "dense.pdf",
            _long_pdf,
            {"max_chunks_per_document": 1},
            413,
            r"it makes \d+ passages, and the limit is 1 (MAX_CHUNKS_PER_DOCUMENT).",
        ),
        (
            # Over the limit by less than the margin of the first check, which refuses a body
            # before the file's name can be read.
            "big.pdf",
            _long_pdf,
            {"max_upload_bytes": 1536},
            413,
            "it is larger than the limit of 1.5 KB (MAX_UPLOAD_BYTES).",
        ),
    ],
)
async def test_a_refused_file_is_named_with_the_reason(
    settings,
    components: Components,
    store: InMemoryStore,
    filename: str,
    build: Callable[[], bytes],
    limits: dict[str, int],
    status: int,
    reason: str,
) -> None:
    for name, value in limits.items():
        setattr(settings, name, value)
    app = create_app(settings=settings, components=components)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as http:
        response = await _upload(http, build(), filename)
    assert response.status_code == status
    expected = re.escape(f"{filename} was refused: {reason}").replace(re.escape(r"\d+"), r"\d+")
    assert re.fullmatch(expected, response.json()["detail"]), response.json()["detail"]
    assert store.documents == {}


async def test_a_file_with_another_extension_is_named_too(client: AsyncClient) -> None:
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    response = await client.post("/api/v1/ingest", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "notes.txt was refused: it is not a PDF."


async def test_a_strange_file_name_is_shown_on_one_short_line(client: AsyncClient) -> None:
    detail = (await _upload(client, b"", "a\u202e\u200bb " + "x" * 300 + ".pdf")).json()["detail"]
    assert detail.startswith("a b xxx") and detail.endswith(
        "xxx.pdf was refused: the file is empty."
    )
    assert len(detail) < 150


def test_characters_the_database_refuses_do_not_stop_an_upload() -> None:
    assert clean_block_text("seven\x00 years") == "seven years"
    data = make_pdf([["A typed page."]])
    assert (
        parse_pdf_bytes(data, "a.pdf", title="Batch\x00records\n2026").title == "Batch records 2026"
    )
    assert parse_pdf_bytes(data, "batch_\x00-records.pdf", title=" \n").title == "batch records"
    assert parse_pdf_bytes(data, "\x00.pdf").title == "Untitled document"


# ----------------------------------------------------------------------- the web page


@pytest.mark.parametrize(
    ("changes", "may_upload"),
    [({}, True), ({"api_key": "secret"}, False), ({"demo_mode": True}, False)],
)
async def test_the_page_offers_uploads_only_where_no_key_is_needed(
    settings, components: Components, changes: dict, may_upload: bool
) -> None:
    components.settings = type(settings)(
        _env_file=None, _env_prefix="HERMETIC_TEST_", **{**settings.model_dump(), **changes}
    )
    app = create_app(settings=components.settings, components=components)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as http:
        limit = (await http.get("/playground/config")).json()["upload_limit_bytes"]
    assert limit == (settings.max_upload_bytes if may_upload else None)


def test_the_page_script_finds_every_element_it_uses() -> None:
    static = Path(__file__).resolve().parent.parent / "app" / "playground" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "assets" / "app.js").read_text(encoding="utf-8")
    used = set(re.findall(r'\$\("([\w-]+)"\)', script))
    assert {"unread", "upload-form", "upload-status"} <= used
    assert used <= set(re.findall(r'\sid="([\w-]+)"', html))
