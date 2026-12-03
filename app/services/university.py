"""Client for the university main server (student records).

The main server does not exist yet. This module defines the contract it must implement:

    GET {UNIVERSITY_API_BASE_URL}/api/v1/students/{student_id}
        -> {"student_id": "...", "full_name": "...", "faculty": "...", "program": "...",
            "year": 2, "gpa": 3.4}

    GET {UNIVERSITY_API_BASE_URL}/api/v1/students/{student_id}/passed-subjects
        -> {"student_id": "...", "passed_subjects": [
               {"code": "CS101", "name": "Intro to Programming", "grade": "A",
                "credits": 6, "semester": "2025-Fall"}, ...]}

Authentication: `Authorization: Bearer {UNIVERSITY_API_KEY}` (when the key is set).
Subject `code` values must match the `code` field of the courses stored in Qdrant.
"""

import logging
import time

import httpx
from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger(__name__)

STUDENT_PROFILE_PATH = "/api/v1/students/{student_id}"
PASSED_SUBJECTS_PATH = "/api/v1/students/{student_id}/passed-subjects"


class UniversityAPIError(RuntimeError):
    pass


class StudentProfile(BaseModel):
    student_id: str
    full_name: str | None = None
    faculty: str | None = None
    program: str | None = None
    year: int | None = None
    gpa: float | None = None


class PassedSubject(BaseModel):
    code: str
    name: str | None = None
    grade: str | float | None = None
    credits: float | None = None
    semester: str | None = None


class PassedSubjectsResponse(BaseModel):
    student_id: str
    passed_subjects: list[PassedSubject]


class UniversityClient:
    def __init__(self, base_url: str, api_key: str | None, timeout: float) -> None:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout)

    async def _get(self, path: str) -> dict:
        started = time.perf_counter()
        try:
            response = await self._client.get(path)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "University API returned an error status",
                extra={"event": "university_api_error", "path": path, "status_code": exc.response.status_code},
            )
            raise UniversityAPIError(f"University API error {exc.response.status_code} for {path}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            logger.error(
                "University API request failed",
                extra={"event": "university_api_error", "path": path, "error": repr(exc)},
            )
            raise UniversityAPIError(f"University API request failed for {path}: {exc}") from exc

        logger.info(
            "University API call succeeded",
            extra={
                "event": "university_api_call",
                "path": path,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return data

    async def get_student_profile(self, student_id: str) -> StudentProfile:
        data = await self._get(STUDENT_PROFILE_PATH.format(student_id=student_id))
        return StudentProfile.model_validate(data)

    async def get_passed_subjects(self, student_id: str) -> list[PassedSubject]:
        data = await self._get(PASSED_SUBJECTS_PATH.format(student_id=student_id))
        return PassedSubjectsResponse.model_validate(data).passed_subjects

    async def aclose(self) -> None:
        await self._client.aclose()


_client: UniversityClient | None = None


def get_university_client() -> UniversityClient:
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.university_api_configured:
            raise UniversityAPIError("University API is not configured. Set UNIVERSITY_API_BASE_URL in .env")
        _client = UniversityClient(
            base_url=settings.university_api_base_url,
            api_key=settings.university_api_key.get_secret_value() if settings.university_api_key else None,
            timeout=settings.university_api_timeout_seconds,
        )
    return _client


async def close_university_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
