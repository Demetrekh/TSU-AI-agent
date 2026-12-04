"""TSU courses tutor: the full-page tutor (chat + Practice Lab) and the course list it shows."""

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from app.routers.chat import static_file
from app.services import courses as course_service
from app.services.courses import VectorStoreNotConfiguredError

router = APIRouter(prefix="/tutor", tags=["tutor"])


@router.get("", include_in_schema=False)
async def tutor_page() -> FileResponse:
    """Tutor chat. Query: thread_id (continue a conversation), student_id, embed=1 (inside the widget)."""
    return static_file("tutor.html")


@router.get("/practice", include_in_schema=False)
async def practice_page() -> FileResponse:
    """The same page, opened on the Practice Lab tab."""
    return static_file("tutor.html")


@router.get("/courses")
async def tutor_courses() -> list[dict]:
    """Courses with their syllabus topics, for the tutor page's sidebar and Practice Lab."""
    try:
        courses = await course_service.list_courses()
    except VectorStoreNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return [
        {"code": c.code, "name": c.name, "credits": c.credits, "topics": c.topics}
        for c in sorted(courses, key=lambda c: c.name)
    ]
