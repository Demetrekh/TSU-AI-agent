"""Data tools used by the agents.

`student_id` is injected from graph state (InjectedState): the LLM never sees or chooses it,
so an agent cannot read another student's records.
Tools return JSON strings; failures come back as {"error": ...} so the agent can explain them.
"""

import json
import logging
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from app.config import get_settings
from app.services import courses as course_service
from app.services.courses import Course, VectorStoreNotConfiguredError
from app.services.university import UniversityAPIError, get_university_client

logger = logging.getLogger(__name__)

StudentId = Annotated[str | None, InjectedState("student_id")]

_SUMMARY_FIELDS = {"code", "name", "credits", "prerequisites", "score"}


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _error(message: str) -> str:
    return _dump({"error": message})


def _summary(course: Course) -> dict:
    return course.model_dump(include=_SUMMARY_FIELDS, exclude_none=True)


_NO_STUDENT = "No student is identified in this session, so student records cannot be loaded."


# ---------------------------------------------------------------- university tools


@tool
async def get_student_profile(student_id: StudentId = None) -> str:
    """Get the current student's profile: name, faculty, program, year of study, GPA."""
    if not student_id:
        return _error(_NO_STUDENT)
    try:
        profile = await get_university_client().get_student_profile(student_id)
    except UniversityAPIError as exc:
        return _error(str(exc))
    return _dump(profile.model_dump(exclude_none=True))


@tool
async def get_passed_subjects(student_id: StudentId = None) -> str:
    """Get every subject the current student has already passed (code, name, grade, credits, semester)."""
    if not student_id:
        return _error(_NO_STUDENT)
    try:
        subjects = await get_university_client().get_passed_subjects(student_id)
    except UniversityAPIError as exc:
        return _error(str(exc))
    return _dump([s.model_dump(exclude_none=True) for s in subjects])


# ---------------------------------------------------------------- course tools


@tool
async def get_eligible_courses(student_id: StudentId = None) -> str:
    """List every course the current student can register for now: not yet passed, and all of its
    prerequisites already passed."""
    if not student_id:
        return _error(_NO_STUDENT)
    try:
        passed = await get_university_client().get_passed_subjects(student_id)
        eligible = await course_service.get_eligible_courses([s.code for s in passed])
    except (UniversityAPIError, VectorStoreNotConfiguredError) as exc:
        return _error(str(exc))
    return _dump({"passed_subjects": [s.code for s in passed], "eligible_courses": [_summary(c) for c in eligible]})


@tool
async def recommend_courses(interests: str, student_id: StudentId = None, limit: int | None = None) -> str:
    """Recommend courses for the current student. Loads their passed subjects, keeps only courses whose
    prerequisites are all passed, and ranks those by relevance to `interests` (free text, may be empty).
    `limit` defaults to the configured recommendation count (10)."""
    if not student_id:
        return _error(_NO_STUDENT)
    limit = limit or get_settings().recommendation_count
    try:
        passed = await get_university_client().get_passed_subjects(student_id)
        passed_codes = [s.code for s in passed]
        eligible = await course_service.get_eligible_courses(passed_codes)
        if not eligible:
            return _dump({"passed_subjects": passed_codes, "recommendations": [], "note": "No eligible courses found."})

        ranked: list[Course] = []
        if interests.strip():
            ranked = await course_service.search_courses(
                interests, k=limit, restrict_to_codes=[c.code for c in eligible]
            )
        # Fill up with remaining eligible courses if search returned fewer than `limit`.
        seen = {c.code for c in ranked}
        ranked += [c for c in eligible if c.code not in seen][: max(0, limit - len(ranked))]
    except (UniversityAPIError, VectorStoreNotConfiguredError) as exc:
        return _error(str(exc))

    passed_set = set(passed_codes)
    recommendations = [
        {
            **_summary(c),
            "unlocked_by": [p for p in c.prerequisites if p in passed_set],
            "description": c.description[:300],
        }
        for c in ranked[:limit]
    ]
    return _dump(
        {"passed_subjects": passed_codes, "eligible_count": len(eligible), "recommendations": recommendations}
    )


@tool
async def search_courses(query: str) -> str:
    """Semantic search of the course catalog by topic, skill, or approximate course name."""
    try:
        results = await course_service.search_courses(query)
    except VectorStoreNotConfiguredError as exc:
        return _error(str(exc))
    return _dump([{**_summary(c), "description": c.description[:400]} for c in results])


@tool
async def get_course_details(course_codes: list[str]) -> str:
    """Full details for the given course codes: description, learning outcomes, prerequisites,
    credits, and the courses it unlocks."""
    try:
        found = await course_service.get_courses_by_codes([c.strip().upper() for c in course_codes])
    except VectorStoreNotConfiguredError as exc:
        return _error(str(exc))
    if not found:
        return _error(f"No courses found for codes {course_codes}")
    return _dump([c.model_dump(exclude_none=True, exclude={"score"}) for c in found])
