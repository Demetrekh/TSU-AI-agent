"""Tutor and exercises agents: structured replies, exercise state, history and handback (scripted LLM)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.graph import build_graph
from app.agents.runner import AgentRunner
from app.config import Settings
from test_graph import ScriptedModel, tool_call


class RecordingModel(ScriptedModel):
    """ScriptedModel that also keeps the system prompt of every call."""

    prompts: list[str] = []

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.prompts.append(next((m.content for m in messages if isinstance(m, SystemMessage)), ""))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def make_runner(scripts: dict[str, list[AIMessage]]) -> tuple[AgentRunner, dict[str, RecordingModel]]:
    models = {name: RecordingModel(responses=list(msgs), prompts=[]) for name, msgs in scripts.items()}
    graph = build_graph(
        checkpointer=InMemorySaver(),
        model_factory=lambda name: models.get(name, RecordingModel(responses=[], prompts=[])),
    )
    return AgentRunner(graph), models


EXERCISE = {
    "title": "Sum a list",
    "course_code": "OBJECT-ORIENTED-PROGRAMMING-2",
    "topic": "loops",
    "level": "beginner",
    "task": "Write `total(xs)`.",
    "starter_code": "def total(xs):\n    pass",
    "language": "python",
    "hint": "Use a loop.",
    "solution": "def total(xs):\n    return sum(xs)",
}


def test_tutor_structured_reply_becomes_message_with_data():
    runner, _ = make_runner(
        {
            "general": [tool_call("transfer_to_tutor", {"reason": "wants to learn"}, "c1")],
            "tutor": [
                tool_call(
                    "TutorResponse",
                    {"explanation": "A **class** is a blueprint.", "code": "class A: pass", "language": "python"},
                    "c2",
                ),
                tool_call("TutorResponse", {"explanation": "Second answer"}, "c3"),
            ],
        }
    )
    result = asyncio.run(runner.run("explain classes", thread_id="t1"))
    assert result.active_agent == "tutor"
    assert result.kind == "explanation"
    assert result.data["code"] == "class A: pass"
    assert result.reply == "A **class** is a blueprint.\n\n```python\nclass A: pass\n```"

    # The next turn stays with the tutor, and the previous structured response doesn't leak into it.
    second = asyncio.run(runner.run("more", thread_id="t1"))
    assert second.reply == "Second answer"
    assert second.data["explanation"] == "Second answer"


def test_exercise_flow_hides_solution_and_reviews_answer():
    runner, models = make_runner(
        {
            "tutor": [
                tool_call(
                    "transfer_to_exercises",
                    {"reason": "practice", "topic": "loops", "level": "beginner", "course_code": "oop-2"},
                    "c1",
                )
            ],
            "exercises": [
                tool_call("NewExercise", EXERCISE, "c2"),
                tool_call("AnswerReview", {"verdict": "correct", "feedback": "Well done."}, "c3"),
            ],
        }
    )
    result = asyncio.run(runner.run("give me an exercise", thread_id="t2", agent="tutor"))
    assert result.active_agent == "exercises"
    assert result.kind == "exercise"
    assert "solution" not in result.data  # never sent to the browser
    assert "return sum" not in result.reply
    assert result.data["starter_code"] == EXERCISE["starter_code"]
    # The handoff passed the request on: it is in the exercises agent's prompt.
    assert "topic=loops" in models["exercises"].prompts[0] and "course=OOP-2" in models["exercises"].prompts[0]

    review = asyncio.run(runner.run("def total(xs): return sum(xs)", thread_id="t2"))
    assert review.kind == "review"
    assert review.reply.startswith("✅")
    # The stored exercise, with its solution, is in the prompt when the answer is checked.
    assert "return sum(xs)" in models["exercises"].prompts[1]


def test_history_and_handback():
    runner, _ = make_runner(
        {
            "tutor": [tool_call("TutorResponse", {"explanation": "Explained."}, "c1")],
            "general": [AIMessage(content="Back with the assistant.")],
        }
    )
    asyncio.run(runner.run("teach me", thread_id="t3", agent="tutor"))

    active, messages = asyncio.run(runner.history("t3"))
    assert active == "tutor"
    assert [(m.role, m.content) for m in messages] == [("user", "teach me"), ("assistant", "Explained.")]
    assert messages[1].agent == "tutor" and messages[1].kind == "explanation"

    assert asyncio.run(runner.set_active_agent("t3", "general")) is True
    assert asyncio.run(runner.history("t3"))[0] == "general"
    assert asyncio.run(runner.run("hi", thread_id="t3")).reply == "Back with the assistant."
    assert asyncio.run(runner.set_active_agent("missing", "general")) is False


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"redis_url": "rediss://u:p@h:1/0"}, "rediss://u:p@h:1/0"),
        ({"redis_url": "host.example:12345", "redis_password": "p@ss"}, "redis://:p%40ss@host.example:12345/0"),
        (
            {"redis_host": "h", "redis_port": 6380, "redis_username": "default", "redis_password": "x", "redis_db": 2},
            "redis://default:x@h:6380/2",
        ),
        ({"redis_host": "h", "redis_ssl": True}, "rediss://h:6379/0"),
    ],
)
def test_redis_connection_url(env, expected):
    assert Settings(_env_file=None, **env).redis_connection_url == expected


def test_tutor_api_endpoints():
    from fastapi.testclient import TestClient

    from app.main import app

    runner, _ = make_runner({"tutor": [tool_call("TutorResponse", {"explanation": "Hi from the tutor."}, "c1")]})
    app.state.runner = runner
    client = TestClient(app)  # not used as a context manager: no startup (no Redis / model warm-up)
    try:
        for path in ("/tutor", "/tutor/practice", "/widget.js", "/portal"):
            assert client.get(path).status_code == 200, path

        reply = client.post("/chat", json={"message": "teach me", "agent": "tutor"}).json()
        assert reply["active_agent"] == "tutor" and reply["kind"] == "explanation"
        assert reply["data"]["explanation"] == "Hi from the tutor."
        thread_id = reply["thread_id"]

        history = client.get("/chat/history", params={"thread_id": thread_id}).json()
        assert history["active_agent"] == "tutor"
        assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

        assert client.post("/chat/handback", json={"thread_id": thread_id}).status_code == 204
        assert client.get("/chat/history", params={"thread_id": thread_id}).json()["active_agent"] == "general"
        assert client.post("/chat/handback", json={"thread_id": "nope"}).status_code == 404
        assert client.post("/chat", json={"message": "x", "agent": "hacker"}).status_code == 422
    finally:
        app.state.runner = None
