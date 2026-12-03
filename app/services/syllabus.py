"""Turn syllabus text files into course records for the Qdrant catalog.

Every text file in a folder is one course syllabus: files with no extension or `.txt`;
`.json` and other files are skipped. The configured LLM reads each syllabus and returns its
fields (`ExtractedCourse`).

Syllabi have no course codes, so codes are derived from names (`course_code_from_name`),
for the course itself and for its prerequisites. `unlocks` is computed from the other
courses' prerequisites. The full syllabus text is not copied into the records; `source_file`
(relative to the project root) points to it and the ingest stores it in Qdrant.

Used by `scripts/ingest_courses.py` and `scripts/extract_courses.py`. It lives in `app` rather
than `scripts` because `app` is installed (`pip install -e .`) and so always importable,
even when a script is run as a plain file.
"""

import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT
from app.llm import get_chat_model
from app.services.courses import course_code_from_name

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {"", ".txt"}


class ExtractedCourse(BaseModel):
    """Fields of one university course, taken from its syllabus."""

    name: str = Field(description="Course name in English, without any course code, e.g. 'Design Patterns'")
    credits: float | None = Field(default=None, description="ECTS credits")
    status: Literal["required", "elective"] | None = Field(default=None, description="Required or elective")
    department: str | None = Field(default=None, description="Faculty and program, e.g. 'Exact and Natural Sciences, Computer Science (Bachelor)'")
    prerequisites: list[str] = Field(
        default_factory=list,
        description="Names of the prerequisite courses without course codes, keeping any programming "
        "language in parentheses, e.g. 'Object Oriented Programming 1 (C++)'. Empty if none.",
    )
    description: str = Field(description="2-4 sentences: what the course is about and its objectives")
    learning_outcomes: list[str] = Field(default_factory=list, description="Learning outcomes, one short sentence each")
    topics: list[str] = Field(default_factory=list, description="Main topics covered, a few words each")


PROMPT = """Extract the course fields from this university syllabus. The text was copied from a PDF,
so words and table cells may be split or out of order. Use only information in the text; leave a
field empty when it is missing. Write everything in English and fix obvious typos.

Syllabus file name: {file_name}

{text}"""


def resolve_path(path: str | Path) -> Path:
    """Relative paths are taken from the project root, not the current folder."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_syllabus(path: str | Path) -> str:
    text = resolve_path(path).read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)  # stray control chars from PDF export
    return text.replace("\r\n", "\n").strip()


def syllabus_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)


def _source_ref(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path)


def extract_courses(folder: str | Path) -> list[dict]:
    """Read every syllabus in `folder` with the LLM and return course records ready to ingest."""
    folder = resolve_path(folder)
    files = syllabus_files(folder)
    if not files:
        raise ValueError(f"No syllabus text files in {folder}")

    # function_calling works with DeepSeek and OpenRouter; json_schema mode is not supported everywhere.
    model = get_chat_model("course_info").with_structured_output(ExtractedCourse, method="function_calling")
    courses: list[dict] = []
    for path in files:
        logger.info("Extracting %s", path.name)
        result: ExtractedCourse = model.invoke(PROMPT.format(file_name=path.name, text=read_syllabus(path)))
        course = result.model_dump()
        names = course.pop("prerequisites")
        courses.append({
            "code": course_code_from_name(result.name),
            **course,
            "prerequisites": [course_code_from_name(n) for n in names],
            "prerequisite_names": names,
            "source_file": _source_ref(path),
        })

    codes = [c["code"] for c in courses]
    duplicates = sorted({c for c in codes if codes.count(c) > 1})
    if duplicates:
        raise ValueError(f"Two syllabi produced the same course code: {duplicates}. Rename one course.")

    return link_courses(courses)


def link_courses(courses: list[dict]) -> list[dict]:
    """Unify prerequisite codes that name the same course, then recompute `unlocks`.

    Syllabi word the same prerequisite differently, e.g. "Object Oriented Programming 1 (C++)" and
    "Object Oriented Programming 1", which give OBJECT-ORIENTED-PROGRAMMING-1-CPP and
    OBJECT-ORIENTED-PROGRAMMING-1. Codes where one is the other plus extra trailing words are
    treated as one course, as long as they form a single chain (if both ...-1-CPP and ...-1-JAVA
    exist, ...-1 is ambiguous and left alone). The canonical code is the catalog course's code if
    exactly one in the chain is a course, otherwise the longest (most specific) one.
    """
    course_codes = {c["code"] for c in courses}
    known = course_codes | {p for c in courses for p in c.get("prerequisites", [])}

    def related(a: str, b: str) -> bool:
        return a.startswith(b + "-") or b.startswith(a + "-")

    canonical: dict[str, str] = {}
    for code in sorted(known):
        group = {code} | {k for k in known if related(code, k)}
        chain = sorted(group, key=len)
        is_chain = all(related(a, b) for a, b in zip(chain, chain[1:]))
        catalog = [k for k in chain if k in course_codes]
        if len(group) == 1 or not is_chain or len(catalog) > 1:
            if len(group) > 1:
                logger.warning("Prerequisite codes %s may be the same course; left unchanged", chain)
            continue
        target = catalog[0] if catalog else chain[-1]
        if code != target and code not in course_codes:
            canonical[code] = target
            logger.info("Prerequisite %s treated as %s", code, target, extra={"event": "prerequisite_unified"})

    for course in courses:
        course["prerequisites"] = list(dict.fromkeys(canonical.get(p, p) for p in course.get("prerequisites", [])))
    for course in courses:
        course["unlocks"] = [c["code"] for c in courses if course["code"] in c["prerequisites"]]
    return courses
