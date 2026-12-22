"""Pydantic v2 schemas: API contracts plus the internal chunk records shared across stages."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from app.textnorm import fold_compat, has_control_characters

# ------------------------------------------------------------ what was read of a document


class PageStatus(StrEnum):
    """What happened to one page of an uploaded PDF."""

    READ = "read"
    IMAGE_WITHOUT_TEXT = "image_without_text"
    PARTLY_READ = "partly_read"
    BLANK = "blank"
    FAILED = "failed"


#: How each reason reads after "Page 12" and after "Pages 12 and 13", in the order it is told.
_PAGE_REASONS = {
    PageStatus.IMAGE_WITHOUT_TEXT: ("is an image without text", "are images without text"),
    PageStatus.PARTLY_READ: ("is partly read", "are partly read"),
    PageStatus.FAILED: ("could not be read", "could not be read"),
    PageStatus.BLANK: ("is blank", "are blank"),
}
NOT_CHECKED = (
    "Not checked: this document was loaded before its pages were checked, "
    "so some may not have been read."
)


class UnreadPage(BaseModel):
    """A page that was not read, or not completely, and why."""

    page_number: int = Field(ge=1)
    status: PageStatus = Field(
        description=(
            "image_without_text: it needs text recognition (OCR). partly_read: a little text over "
            "a large image, or a damaged page (error is set). blank: there is nothing on it. "
            "failed: it could not be read (error is set)."
        )
    )
    error: str | None = Field(default=None, description="What the PDF library reported.")


def _page_numbers(pages: Sequence[UnreadPage]) -> str:
    """For example "12 and 13", or "3, 7 to 12 and 20": three in a row or more are shortened."""
    runs: list[list[int]] = []
    for page in pages:
        if runs and page.page_number == runs[-1][-1] + 1:
            runs[-1].append(page.page_number)
        else:
            runs.append([page.page_number])
    parts: list[str] = []
    for run in runs:
        parts += [f"{run[0]} to {run[-1]}"] if len(run) > 2 else [str(number) for number in run]
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _reason_sentence(status: PageStatus, pages: Sequence[UnreadPage]) -> str:
    one, many = _PAGE_REASONS[status]
    errors = list(dict.fromkeys(page.error for page in pages if page.error))
    if errors:
        detail = f" ({'first error: ' if len(errors) > 1 else ''}{errors[0]})"
    elif status is PageStatus.PARTLY_READ:
        detail = " (a little text over a large image)"
    else:
        detail = ""
    subject, verb = ("Page", one) if len(pages) == 1 else ("Pages", many)
    return f"{subject} {_page_numbers(pages)} {verb}{detail}."


class PageReport(BaseModel):
    """How much of a document was read: the same fields after an upload, in the corpus listing
    and beside an answer."""

    pages_count: int = Field(ge=0, description="Pages in the file.")
    pages_read: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Pages read completely. Null when the document was loaded before pages were checked."
        ),
    )
    unread_pages: list[UnreadPage] | None = Field(
        default=None,
        description=(
            "Every other page with the reason, blank pages included. Null when pages_read is."
        ),
    )

    @computed_field(description="The three fields above in one or more plain sentences.")  # type: ignore[prop-decorator]
    @property
    def pages_summary(self) -> str:
        if self.pages_read is None or self.unread_pages is None:
            return NOT_CHECKED
        noun = "page" if self.pages_count == 1 else "pages"
        sentences = [f"{self.pages_read} of {self.pages_count} {noun} read."]
        for status in _PAGE_REASONS:
            for damaged in (False, True):
                pages = [
                    page
                    for page in self.unread_pages
                    if page.status is status and (page.error is not None) is damaged
                ]
                if pages:
                    sentences.append(_reason_sentence(status, pages))
        return " ".join(sentences)

    @property
    def fully_read(self) -> bool:
        """False as soon as one page was not read, and when nobody checked."""
        return self.pages_read is not None and self.unread_pages == []


# --------------------------------------------------------------------------- API: query


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=3, max_length=2000, description="Natural-language question.")
    filter_document_id: str | None = Field(
        default=None,
        description="Restrict retrieval to a single ingested document (UUID).",
    )

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        """Refuse control characters, then fold the question the same way documents are folded.

        Ingestion turns "ﬁ" into "fi" and non-breaking spaces into spaces; the question gets the
        same treatment so keyword search matches what is stored.
        """
        if has_control_characters(value):
            raise ValueError("query must not contain control characters")
        folded = fold_compat(value).strip()
        if len(folded) < 3:
            raise ValueError("query must contain at least 3 characters")
        return folded

    @field_validator("filter_document_id")
    @classmethod
    def _validate_document_id(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            return str(uuid.UUID(value))
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError("filter_document_id must be a valid UUID") from exc


class Citation(BaseModel):
    document_title: str
    page_number: int = Field(ge=1)
    chunk_id: str
    verbatim_quote: str = Field(min_length=1)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    REFUSED = "refused"


class RetrievedPassage(BaseModel):
    """One of the passages handed to the model, with how the retriever found it."""

    chunk_id: str
    document_title: str
    page_number: int
    dense_rank: int | None = Field(default=None, description="Rank in the pgvector arm, if found.")
    sparse_rank: int | None = Field(
        default=None, description="Rank in the full-text arm, if found."
    )
    rrf_score: float
    fused_rank: int | None = Field(
        default=None,
        description="Position in the fused (RRF) candidate list, before re-ranking (1 = best).",
    )
    rerank_position: int
    relevance_score: float
    cited: bool = Field(default=False, description="True when a verified citation quotes it.")
    preview: str = Field(default="", description="First characters of the passage text.")


class StageTimings(BaseModel):
    """Milliseconds spent in each stage of this answer."""

    embed_ms: float = Field(ge=0.0, description="Turning the question into a vector.")
    search_ms: float = Field(ge=0.0, description="The hybrid SQL statement (both arms + RRF).")
    rerank_ms: float = Field(ge=0.0, description="Cross-encoder scoring of the fused candidates.")
    map_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Building the vector map (a teaching aid, not retrieval); None when it is off.",
    )
    generate_ms: float | None = Field(
        default=None, ge=0.0, description="The language model call plus quote verification."
    )


class PipelineTrace(BaseModel):
    """How this answer was produced, stage by stage: what the playground walkthrough explains."""

    embedding_model: str
    embedding_dimensions: int
    reranker_model: str
    rrf_k: int
    candidate_limit: int = Field(
        description=(
            "Chunks each search arm may return, and the most the fused list keeps "
            "(TOP_K_RETRIEVAL)."
        )
    )
    candidates: int = Field(
        description="Fused candidates kept for re-ranking: the best candidate_limit of union_size."
    )
    union_size: int | None = Field(
        default=None,
        description=(
            "Distinct chunks the two arms returned together, before fusion kept the best "
            "candidate_limit (up to twice candidate_limit). Null only in answers recorded before "
            "this field existed."
        ),
    )
    found_by_both: int
    found_by_vector_only: int
    found_by_keyword_only: int
    passages_to_model: int = Field(description="Chunks kept after re-ranking (TOP_K_RERANK).")
    quotes_proposed: int | None = Field(
        default=None, description="Quotes the model returned before verification."
    )
    quotes_verified: int | None = Field(
        default=None, description="Quotes found character for character in the stored chunk."
    )
    draft_withheld: bool | None = Field(
        default=None,
        description=(
            "True when the model claimed a grounded answer but none of its quotes matched, so the "
            "server withheld the draft; null when no model was called."
        ),
    )
    timings: StageTimings


class MapQuery(BaseModel):
    """The question on the vector map."""

    x: float = Field(description="Position along the map's first direction.")
    y: float = Field(description="Position along the map's second direction.")
    vector: list[float] = Field(description="The question's embedding (4 decimals).")


class MapPoint(BaseModel):
    """One stored chunk on the vector map, with how each stage ranked it for this question."""

    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    page_number: int = Field(description="The page the chunk text begins on.")
    preview: str = Field(description="First characters of the chunk text.")
    x: float
    y: float
    similarity: float = Field(
        description="Cosine similarity to the question over all dimensions (1 - pgvector's <=>)."
    )
    searched: bool = Field(description="False when filter_document_id excluded its document.")
    dense_rank: int | None = Field(
        default=None, description="Rank in the vector arm (null: the vector arm did not return it)."
    )
    sparse_rank: int | None = Field(
        default=None,
        description="Rank in the keyword arm (null: the keyword arm did not return it).",
    )
    fused_rank: int | None = Field(
        default=None,
        description=(
            "Position in the fused (RRF) candidate list. Null when neither arm returned the "
            "chunk, or when fusion ranked it below the TOP_K_RETRIEVAL candidates it keeps "
            "(then dense_rank or sparse_rank is set)."
        ),
    )
    rerank_position: int | None = Field(
        default=None, description="Position after re-ranking, for the passages sent to the model."
    )


class VectorMap(BaseModel):
    """Every chunk of the corpus flattened to two dimensions (PCA), and where the question landed.

    A teaching aid: the flat picture keeps only part of the spread (``explained_variance``);
    ``similarity`` is the exact score the vector arm ranks by.
    """

    method: Literal["pca"] = "pca"
    dimensions: int = Field(description="Length of every vector (the embedding width).")
    explained_variance: list[float] = Field(
        description="Share of the corpus spread each of the two map directions keeps."
    )
    corpus_chunks: int = Field(description="Chunks in the projection (one point each).")
    query: MapQuery
    points: list[MapPoint] = Field(description="Every chunk, in stable corpus order.")
    vectors: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Embeddings (4 decimals) of the vector arm's top 3 and the re-ranked passages.",
    )


class DocumentPages(PageReport):
    """What was read of one of the documents a question was searched in."""

    document_id: str
    document_title: str


class GroundedAnswer(BaseModel):
    query: str
    answer: str
    is_grounded: bool = Field(description="False when the retrieved context was insufficient.")
    confidence_score: float = Field(ge=0.0, le=1.0)
    citations: list[Citation]
    retrieval_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    status: AnswerStatus = Field(
        default=AnswerStatus.ANSWERED,
        description="Explicit negative-out signal: answered, insufficient_context, or refused.",
    )
    generation_model: str | None = None
    retrieved_passages: list[RetrievedPassage] = Field(
        default_factory=list,
        description="The re-ranked passages the answer was generated from (retrieval trace).",
    )
    pipeline: PipelineTrace | None = Field(
        default=None, description="Stage-by-stage counts and timings of this answer."
    )
    vector_map: VectorMap | None = Field(
        default=None,
        description=(
            "Where the question landed among the stored chunks. Null when the map is off or "
            "cannot be drawn: fewer than 3 or more than VECTOR_MAP_MAX_CHUNKS chunks, chunks "
            "that do not spread in two directions, or an error (see the README, The vector map)."
        ),
    )
    documents_not_fully_read: list[DocumentPages] | None = Field(
        default=None,
        description=(
            "The searched documents that have unread pages, or whose pages were never checked: "
            "the answer cannot take those pages into account. Empty when every page was read. "
            "Null only in answers recorded before this field existed."
        ),
    )


# -------------------------------------------------------------------------- API: ingest


class IngestResponse(PageReport):
    document_id: str
    filename: str
    title: str
    chunks_count: int = Field(ge=0)
    processing_time_ms: float = Field(ge=0.0)


# -------------------------------------------------------------------------- API: health


class ProviderStatus(BaseModel):
    provider: str
    configured: bool
    model: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    database_connected: bool
    pgvector_installed: bool
    pgvector_version: str | None = None
    providers: dict[str, ProviderStatus]
    demo_mode: bool = False
    uploads_enabled: bool = True


# ----------------------------------------------------------------------- API: corpus


class DocumentSummary(PageReport):
    id: str
    title: str
    filename: str
    chunks_count: int = Field(ge=0)
    created_at: datetime | None = None


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]


class PlaygroundConfig(BaseModel):
    demo_mode: bool
    uploads_enabled: bool
    generator: ProviderStatus
    retrieval: dict[str, int]
    limits: dict[str, int | None]
    documents: list[DocumentSummary]
    sample_questions: list[str]
    models: dict[str, str | int | None] = Field(
        default_factory=dict, description="Embedding and re-ranking models, for the walkthrough."
    )
    system_prompt: str = Field(
        default="", description="The rules the language model answers under (shown to learners)."
    )
    upload_limit_bytes: int | None = Field(
        default=None,
        description=(
            "The largest PDF the page may upload. Null when it may not upload at all: the page "
            "has no API key to send, so uploads must be open to everyone."
        ),
    )


# ----------------------------------------------------------------- internal: retrieval


class RetrievedChunk(BaseModel):
    """A fused hybrid-search candidate (output of the RRF CTE)."""

    id: str
    document_id: str
    document_title: str
    chunk_index: int
    page_number: int
    raw_content: str
    contextualized_content: str
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    page_map: list[tuple[int, int]] | None = Field(
        default=None,
        description="(offset in raw_content, page): where each page begins inside the chunk.",
    )


class CutChunk(BaseModel):
    """A chunk a search arm returned that fusion then ranked below the candidate limit.

    It is never re-ranked or shown to the model; only its arm ranks are kept, so the vector map
    can tell "cut after fusion" apart from "returned by neither arm".
    """

    id: str
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class RerankedChunk(RetrievedChunk):
    """A candidate after cross-encoder re-ranking."""

    relevance_score: float
    rerank_position: int
