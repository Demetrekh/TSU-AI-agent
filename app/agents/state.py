"""Graph state, shared by the parent graph and every agent.

active_agent: the agent that handles the next user turn (persisted per thread by the checkpointer,
    so a conversation stays with the agent it was handed to).
student_id: the current student; injected into tools, never shown to the LLM as an argument.
exercise_request: what the student asked to practise (topic, level, course), written by
    `transfer_to_exercises` and shown to the exercises agent.
exercise: the last exercise the exercises agent gave, including its solution, so it can check the
    student's answer. The solution is never sent to the browser.
"""

from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents import AgentState as _CreateAgentState
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

GENERAL = "general"
SUBJECT_CHOOSER = "subject_chooser"
COURSE_INFO = "course_info"
TUTOR = "tutor"
EXERCISES = "exercises"
AGENTS = (GENERAL, SUBJECT_CHOOSER, COURSE_INFO, TUTOR, EXERCISES)
# Agents whose answers the UIs show in the full-page tutor view.
TUTOR_AGENTS = (TUTOR, EXERCISES)


class AgentState(TypedDict):
    """State of the parent graph (what the checkpointer stores per thread)."""

    messages: Annotated[list[AnyMessage], add_messages]
    active_agent: NotRequired[str]
    student_id: NotRequired[str | None]
    exercise_request: NotRequired[dict[str, Any] | None]
    exercise: NotRequired[dict[str, Any] | None]
    # Set by agents with a response format; turned into a chat message and cleared before the
    # agent finishes (see AgentNodeMiddleware), so it never carries over to the next turn.
    structured_response: NotRequired[Any]


class AgentNodeState(_CreateAgentState):
    """State of each agent (`create_agent` graph): create_agent's own fields plus the shared ones."""

    active_agent: NotRequired[str]
    student_id: NotRequired[str | None]
    exercise_request: NotRequired[dict[str, Any] | None]
    exercise: NotRequired[dict[str, Any] | None]
