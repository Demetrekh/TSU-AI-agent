"""Graph tests with a scripted fake LLM: no API keys or servers needed."""

import asyncio
import json
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, patch

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.graph import build_graph
from app.agents.runner import AgentRunner
from app.services.courses import Course
from app.services.university import PassedSubject


class ScriptedModel(BaseChatModel):
    """Returns the queued responses in order; `bind_tools` is a no-op."""

    responses: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_runner(scripts: dict[str, list[AIMessage]]) -> AgentRunner:
    models = {name: ScriptedModel(responses=list(msgs)) for name, msgs in scripts.items()}
    graph = build_graph(checkpointer=InMemorySaver(), model_factory=lambda name: models.get(name, ScriptedModel(responses=[])))
    return AgentRunner(graph)


def test_general_agent_answers_directly():
    runner = make_runner({"general": [AIMessage(content="Hello! How can I help?")]})
    result = asyncio.run(runner.run("hi", thread_id="t1"))
    assert result.reply == "Hello! How can I help?"
    assert result.active_agent == "general"
    assert result.steps[-1].type == "agent_message"


def test_handoff_to_subject_chooser_and_recommendation():
    runner = make_runner(
        {
            "general": [tool_call("transfer_to_subject_chooser", {"reason": "wants subjects"}, "c1")],
            "subject_chooser": [
                tool_call("recommend_courses", {"interests": "AI"}, "c2"),
                AIMessage(content="1. CS301 Machine Learning"),
                AIMessage(content="Second turn handled by subject chooser"),
            ],
        }
    )
    passed = [PassedSubject(code="CS201"), PassedSubject(code="MATH201")]
    eligible = [Course(code="CS301", name="Machine Learning", prerequisites=["CS201", "MATH201"])]
    university = AsyncMock()
    university.get_passed_subjects.return_value = passed

    with (
        patch("app.agents.tools.get_university_client", return_value=university),
        patch("app.agents.tools.course_service.get_eligible_courses", AsyncMock(return_value=eligible)),
        patch("app.agents.tools.course_service.search_courses", AsyncMock(return_value=eligible)),
    ):
        result = asyncio.run(runner.run("which subjects should I take?", thread_id="t2", student_id="S1"))

    assert result.reply == "1. CS301 Machine Learning"
    assert result.active_agent == "subject_chooser"
    assert [s.type for s in result.steps] == ["handoff", "tool_call", "tool_result", "agent_message"]
    tool_result = json.loads(result.steps[2].content)
    assert tool_result["recommendations"][0]["code"] == "CS301"
    assert tool_result["recommendations"][0]["unlocked_by"] == ["CS201", "MATH201"]
    university.get_passed_subjects.assert_awaited_with("S1")  # student_id injected from state

    # Next turn on the same thread goes straight to the agent that has the conversation.
    second = asyncio.run(runner.run("thanks", thread_id="t2"))
    assert second.reply == "Second turn handled by subject chooser"
    assert second.active_agent == "subject_chooser"


def test_tools_report_missing_student():
    runner = make_runner(
        {
            "general": [tool_call("transfer_to_subject_chooser", {"reason": "x"}, "c1")],
            "subject_chooser": [tool_call("get_passed_subjects", {}, "c2"), AIMessage(content="I need your student ID.")],
        }
    )
    result = asyncio.run(runner.run("what did I pass?", thread_id="t3"))
    assert "error" in json.loads(result.steps[2].content)
