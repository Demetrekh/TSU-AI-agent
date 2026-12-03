"""Load the course catalog into Qdrant.

Usage (from the project root, with .env filled in):
    python -m scripts.ingest_courses data/courses.sample.json
    python -m scripts.ingest_courses data/courses.json --recreate

Input: a JSON list of courses with the fields shown in data/courses.sample.json.
Re-running upserts (point ids are derived from the course code).
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from app.config import get_settings
from app.logging_config import setup_logging
from app.services.courses import META, get_embeddings, get_qdrant_client

logger = logging.getLogger("ingest")

REQUIRED = ("code", "name", "description")


def course_to_document(course: dict) -> Document:
    missing = [f for f in REQUIRED if not course.get(f)]
    if missing:
        raise ValueError(f"Course {course.get('code', '?')} is missing {missing}")
    course = {**course, "code": course["code"].upper(), "prerequisites": [p.upper() for p in course.get("prerequisites", [])]}
    outcomes = course.get("learning_outcomes") or []
    text = f"{course['name']} ({course['code']})\n{course['description']}"
    if outcomes:
        text += "\nLearning outcomes: " + "; ".join(outcomes)
    return Document(page_content=text, metadata=course)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the collection first")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings)

    courses = json.loads(args.path.read_text(encoding="utf-8"))
    documents = [course_to_document(c) for c in courses]
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"tsu-course:{d.metadata['code']}")) for d in documents]

    client = get_qdrant_client()
    collection = settings.qdrant_courses_collection
    if args.recreate and client.collection_exists(collection):
        client.delete_collection(collection)
        logger.info("Deleted collection %s", collection)

    if not client.collection_exists(collection):
        dim = len(get_embeddings().embed_query("dimension probe"))
        client.create_collection(collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        logger.info("Created collection %s (dim=%d)", collection, dim)

    # Keyword indexes make the prerequisite / code filters fast.
    for field in ("code", "prerequisites"):
        client.create_payload_index(collection, f"{META}.{field}", field_schema=models.PayloadSchemaType.KEYWORD)

    store = QdrantVectorStore(client=client, collection_name=collection, embedding=get_embeddings())
    store.add_documents(documents, ids=ids)
    logger.info("Ingested %d courses into %s", len(documents), collection)


if __name__ == "__main__":
    main()
