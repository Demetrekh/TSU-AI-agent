"""Course catalog stored in Qdrant.

Each point is one course, written by `scripts/ingest_courses.py` through langchain-qdrant:
  - `page_content`: name + description + learning outcomes + topics (this text is embedded)
  - `metadata`: code, name, credits, department, semester, status, prerequisites (list of course
    codes), prerequisite_names, unlocks (list of course codes this course opens),
    learning_outcomes, topics, syllabus (full source text)

Prerequisite checks use `metadata.prerequisites`; semantic search uses the embeddings.
"""

import asyncio
import logging
import re
import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from app.config import get_settings

logger = logging.getLogger(__name__)

META = "metadata"


class VectorStoreNotConfiguredError(RuntimeError):
    pass


def course_code_from_name(name: str) -> str:
    """Course code derived from the course name, used until real codes exist.

    "Object Oriented Programming 1 (C++)" -> "OBJECT-ORIENTED-PROGRAMMING-1-CPP".
    The university API must return passed subjects with codes built the same way.
    """
    text = re.sub(r"\s*\+\s*", "+", name).replace("+", "P").replace("#", "SHARP")
    return re.sub(r"[^A-Z0-9]+", "-", text.upper()).strip("-")


class Course(BaseModel):
    code: str
    name: str
    description: str = ""
    credits: float | None = None
    department: str | None = None
    semester: str | None = None
    status: str | None = None  # "required" / "elective"
    prerequisites: list[str] = []  # course codes
    prerequisite_names: list[str] = []  # as written in the syllabus
    unlocks: list[str] = []
    learning_outcomes: list[str] = []
    topics: list[str] = []
    syllabus: str | None = None  # full syllabus text, only returned by get_course_details
    score: float | None = None  # similarity score, set by semantic search

    @classmethod
    def from_payload(cls, page_content: str, metadata: dict, score: float | None = None) -> "Course":
        return cls(description=metadata.get("description") or page_content, score=score, **{
            k: v for k, v in metadata.items() if k in cls.model_fields and k not in ("description", "score")
        })


@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    if not settings.qdrant_configured:
        raise VectorStoreNotConfiguredError("Qdrant is not configured. Set QDRANT_URL in .env")
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        prefer_grpc=settings.qdrant_prefer_grpc,
        timeout=settings.qdrant_timeout_seconds,
    )


@lru_cache
def get_embeddings() -> Embeddings:
    settings = get_settings()
    if settings.embedding_provider == "huggingface":
        return _huggingface_embeddings()

    api_key = settings.embedding_api_key or settings.openrouter_api_key
    if api_key is None:
        raise VectorStoreNotConfiguredError("No embedding API key. Set EMBEDDING_API_KEY or OPENROUTER_API_KEY")
    return OpenAIEmbeddings(
        model=settings.embedding_model_name,
        api_key=api_key.get_secret_value(),
        base_url=settings.embedding_base_url or settings.openrouter_base_url,
        dimensions=settings.embedding_dimensions,
        # Non-OpenAI providers expect raw strings, not pre-tokenized arrays.
        check_embedding_ctx_length=False,
    )


def _huggingface_embeddings() -> Embeddings:
    # Imported lazily: sentence-transformers pulls in torch, which is slow to import.
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise VectorStoreNotConfiguredError(
            "EMBEDDING_PROVIDER=huggingface needs langchain-huggingface and sentence-transformers. "
            "Run: pip install -e ."
        ) from exc

    settings = get_settings()
    model = settings.embedding_model_name
    query_prefix, doc_prefix = settings.embedding_prefixes()
    started = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": settings.embedding_device},
        # Normalized vectors make Qdrant's cosine distance equal to the dot product the model was trained for.
        encode_kwargs={"normalize_embeddings": True, "prompt": doc_prefix},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": query_prefix},
    )
    logger.info(
        "Loaded embedding model %s",
        model,
        extra={"event": "embedding_model_loaded", "model": model,
               "duration_ms": round((time.perf_counter() - started) * 1000, 1)},
    )
    return embeddings


@lru_cache
def get_course_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=get_settings().qdrant_courses_collection,
        embedding=get_embeddings(),
    )


def _codes_filter(codes: list[str]) -> models.FieldCondition:
    return models.FieldCondition(key=f"{META}.code", match=models.MatchAny(any=codes))


def _scroll_all(flt: models.Filter | None) -> list[Course]:
    client = get_qdrant_client()
    collection = get_settings().qdrant_courses_collection
    courses: list[Course] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=flt,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            courses.append(Course.from_payload(payload.get("page_content", ""), payload.get(META, {})))
        if offset is None:
            return courses


async def search_courses(query: str, k: int | None = None, restrict_to_codes: list[str] | None = None) -> list[Course]:
    """Semantic search over course descriptions (optionally limited to the given codes)."""
    k = k or get_settings().retriever_top_k
    flt = models.Filter(must=[_codes_filter(restrict_to_codes)]) if restrict_to_codes else None
    started = time.perf_counter()
    # In a thread: the first call loads the embedding model, which can take seconds.
    store = await asyncio.to_thread(get_course_vector_store)
    results: list[tuple[Document, float]] = await store.asimilarity_search_with_score(
        query, k=k, filter=flt
    )
    logger.info(
        "Qdrant semantic search",
        extra={
            "event": "qdrant_search",
            "query": query,
            "k": k,
            "restricted": bool(restrict_to_codes),
            "hits": len(results),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )
    return [Course.from_payload(doc.page_content, doc.metadata, score=score) for doc, score in results]


async def list_courses() -> list[Course]:
    """Every course in the catalog."""
    return await asyncio.to_thread(_scroll_all, None)


async def get_courses_by_codes(codes: list[str]) -> list[Course]:
    if not codes:
        return []
    courses = await asyncio.to_thread(_scroll_all, models.Filter(must=[_codes_filter(codes)]))
    logger.info("Qdrant fetch by code", extra={"event": "qdrant_fetch", "codes": codes, "hits": len(courses)})
    return courses


async def get_eligible_courses(passed_codes: list[str]) -> list[Course]:
    """Courses not yet passed whose prerequisites are all in `passed_codes`."""
    passed = set(passed_codes)
    # Candidates: courses with no prerequisites, or at least one prerequisite already passed.
    should: list[models.Condition] = [
        models.IsEmptyCondition(is_empty=models.PayloadField(key=f"{META}.prerequisites"))
    ]
    must_not: list[models.Condition] = []
    if passed:
        should.append(models.FieldCondition(key=f"{META}.prerequisites", match=models.MatchAny(any=list(passed))))
        must_not.append(_codes_filter(list(passed)))

    candidates = await asyncio.to_thread(_scroll_all, models.Filter(should=should, must_not=must_not))
    eligible = [c for c in candidates if set(c.prerequisites) <= passed]
    logger.info(
        "Eligible courses computed",
        extra={
            "event": "eligibility_check",
            "passed_count": len(passed),
            "candidates": len(candidates),
            "eligible": len(eligible),
        },
    )
    return eligible
