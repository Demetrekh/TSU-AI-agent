"""Mock university data and the recommendation fallback when records are unavailable."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agents import tools
from app.config import get_settings
from app.services.courses import Course
from app.services.university import MockUniversityClient, UniversityAPIError

CATALOG = [
    Course(code="DESIGN-PATTERNS", name="Design Patterns", prerequisites=["OOP-1-CPP"], prerequisite_names=["OOP 1 (C++)"]),
    Course(code="SOFTWARE-ENGINEERING", name="Software Engineering", prerequisites=["DATA-STRUCTURES"]),
]


def test_mock_client_reads_students(tmp_path):
    path = tmp_path / "students.json"
    path.write_text(json.dumps({"demo": {"profile": {"year": 2}, "passed_subjects": [{"code": "OOP-1-CPP"}]}}))
    client = MockUniversityClient(path)

    assert asyncio.run(client.get_student_profile("demo")).year == 2
    assert [s.code for s in asyncio.run(client.get_passed_subjects("demo"))] == ["OOP-1-CPP"]
    with pytest.raises(UniversityAPIError, match="demo"):  # unknown id lists the mock students
        asyncio.run(client.get_passed_subjects("nobody"))


def test_bundled_mock_file_is_valid():
    path = get_settings().university_mock_path
    assert path.is_file()
    client = MockUniversityClient(path)
    assert asyncio.run(client.get_passed_subjects("demo"))


@pytest.mark.parametrize(
    ("mode", "sent", "expected"),
    [
        ("mock", None, "demo"),  # mock data and no id -> default student
        ("mock", "  ", "demo"),
        ("mock", "senior", "senior"),  # an explicit id always wins
        ("api", None, None),  # never defaulted with the real API
        (None, None, None),
    ],
)
def test_resolve_student_id(mode, sent, expected):
    from app.routers.deps import resolve_student_id

    settings = get_settings().model_copy(update={"university_mock_default_student": "demo"})
    with (
        patch("app.routers.deps.get_settings", return_value=settings),
        patch.object(type(settings), "university_mode", property(lambda self: mode)),
    ):
        assert resolve_student_id(sent) == expected


@pytest.mark.parametrize("student_id", [None, "S1"])
def test_recommend_falls_back_to_catalog_without_records(student_id):
    failing = AsyncMock()
    failing.get_passed_subjects.side_effect = UniversityAPIError("server down")
    with (
        patch("app.agents.tools.get_university_client", return_value=failing),
        patch("app.agents.tools.course_service.list_courses", AsyncMock(return_value=CATALOG)),
        patch("app.agents.tools.course_service.search_courses", AsyncMock(return_value=CATALOG[1:])),
    ):
        result = json.loads(asyncio.run(
            tools.recommend_courses.coroutine(interests="testing", student_id=student_id)
        ))

    assert result["prerequisites_checked"] is False
    # Search hit first, then the rest of the catalog.
    assert [r["code"] for r in result["recommendations"]] == ["SOFTWARE-ENGINEERING", "DESIGN-PATTERNS"]
    assert result["recommendations"][1]["prerequisite_names"] == ["OOP 1 (C++)"]
