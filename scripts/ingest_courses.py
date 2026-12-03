"""Load the course catalog into Qdrant.

Usage (from anywhere, also as a plain file from the IDE; relative paths are taken from the project root):
    python -m scripts.ingest_courses                    # read the syllabus files in data/, then ingest
    python -m scripts.ingest_courses data/courses.json  # ingest a reviewed / edited JSON file
    add --recreate to drop the collection first (needed after changing the embedding model)

A folder is first run through app/services/syllabus.py: the LLM reads each syllabus text file
and the result is saved as <folder>/courses.json, so you can check it and fix mistakes. After
editing that file, ingest it directly to skip the LLM step.

JSON input: a list of courses with at least code, name and description (see
data/courses.sample.json for the other fields). `source_file`, if present, is a syllabus file
whose full text is stored with the course.
Re-running upserts (point ids are derived from the course code); nothing is deleted without --recreate.
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

# Only `app` imports here: `app` is installed, so this also works when the file is run directly
# (then `scripts` can resolve to pywin32's own `scripts` package instead of this folder).
from app.config import DATA_DIR, get_settings
from app.logging_config import setup_logging
from app.services.courses import META, get_embeddings, get_qdrant_client
from app.services.syllabus import extract_courses, read_syllabus, resolve_path

logger = logging.getLogger("ingest")

REQUIRED = ("code", "name", "description")


def course_to_document(course: dict) -> Document:
    missing = [f for f in REQUIRED if not course.get(f)]
    if missing:
        raise ValueError(f"Course {course.get('code', '?')} is missing {missing}")
    course = {
        **course,
        "code": course["code"].upper(),
        "prerequisites": [p.upper() for p in course.get("prerequisites", [])],
        "unlocks": [u.upper() for u in course.get("unlocks", [])],
    }
    source = course.pop("source_file", None)
    if source:
        course["syllabus"] = read_syllabus(source)

    # The embedded text is a focused summary: the local model only reads its first ~512 tokens,
    # so the full syllabus would be cut off. The full text stays in the payload.
    text = f"{course['name']}\n{course['description']}"
    if course.get("learning_outcomes"):
        text += "\nLearning outcomes: " + "; ".join(course["learning_outcomes"])
    if course.get("topics"):
        text += "\nTopics: " + "; ".join(course["topics"])
    return Document(page_content=text, metadata=course)


def load_courses(path: Path) -> list[dict]:
    path = resolve_path(path)
    if path.is_dir():
        courses = extract_courses(path)
        out = path / "courses.json"
        out.write_text(json.dumps(courses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.info("Extracted %d courses, saved to %s for review", len(courses), out)
        return courses
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "path", type=Path, nargs="?", default=DATA_DIR,
        help="Folder of syllabus text files, or a course JSON file (default: data)",
    )
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the collection first")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings)

    documents = [course_to_document(c) for c in load_courses(args.path)]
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
    logger.info("Ingested %d courses into %s: %s", len(documents), collection, [d.metadata["code"] for d in documents])


if __name__ == "__main__":
    main()
