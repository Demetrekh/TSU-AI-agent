from app.services.courses import course_code_from_name
from app.services.syllabus import link_courses


def _course(code, prerequisites=()):
    return {"code": code, "prerequisites": list(prerequisites)}


def test_course_code_from_name():
    assert course_code_from_name("Object Oriented Programming 1 (C++)") == "OBJECT-ORIENTED-PROGRAMMING-1-CPP"
    assert course_code_from_name("Object Oriented Programming 1 ( C ++ )") == "OBJECT-ORIENTED-PROGRAMMING-1-CPP"
    assert course_code_from_name("Design Patterns") == "DESIGN-PATTERNS"


def test_variant_prerequisite_codes_are_unified_to_most_specific():
    courses = link_courses([
        _course("DESIGN-PATTERNS", ["OBJECT-ORIENTED-PROGRAMMING-1-CPP"]),
        _course("PRACTICAL-AI", ["OBJECT-ORIENTED-PROGRAMMING-1"]),
    ])
    assert courses[1]["prerequisites"] == ["OBJECT-ORIENTED-PROGRAMMING-1-CPP"]
    assert courses[0]["prerequisites"] == ["OBJECT-ORIENTED-PROGRAMMING-1-CPP"]


def test_catalog_course_code_wins_and_unlocks_are_computed():
    courses = link_courses([
        _course("DATA-STRUCTURES-AND-ALGORITHMS"),
        _course("SOFTWARE-ENGINEERING", ["DATA-STRUCTURES"]),
    ])
    assert courses[1]["prerequisites"] == ["DATA-STRUCTURES-AND-ALGORITHMS"]
    assert courses[0]["unlocks"] == ["SOFTWARE-ENGINEERING"]


def test_ambiguous_prerequisite_is_left_unchanged():
    courses = link_courses([
        _course("A", ["OOP-1-CPP"]),
        _course("B", ["OOP-1-JAVA"]),
        _course("C", ["OOP-1"]),
    ])
    assert [c["prerequisites"] for c in courses] == [["OOP-1-CPP"], ["OOP-1-JAVA"], ["OOP-1"]]
