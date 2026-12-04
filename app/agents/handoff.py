"""Transfer tools: let one agent hand the conversation to another using a LangGraph `Command`.

Each agent runs as a subgraph inside the parent graph. A transfer tool returns
`Command(graph=Command.PARENT, goto=<agent>)`: execution leaves the current agent subgraph
and continues in the target agent's node of the parent graph. It also writes the tool
response message (required after every tool call) and the new `active_agent`.
"""

import logging
from typing import Annotated, Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

logger = logging.getLogger(__name__)

HANDOFF_PREFIX = "transfer_to_"


def _handoff(
    agent_name: str, reason: str, state: dict, tool_call_id: str, extra: dict[str, Any] | None = None
) -> Command:
    name = f"{HANDOFF_PREFIX}{agent_name}"
    from_agent = state.get("active_agent")
    logger.info(
        "Agent handoff",
        extra={"event": "handoff", "from_agent": from_agent, "to_agent": agent_name, "reason": reason},
    )
    tool_message = ToolMessage(
        content=f"Transferred to {agent_name}.",
        name=name,
        tool_call_id=tool_call_id,
    )
    return Command(
        graph=Command.PARENT,
        goto=agent_name,
        update={"messages": [*state["messages"], tool_message], "active_agent": agent_name, **(extra or {})},
    )


def create_handoff_tool(agent_name: str, description: str) -> BaseTool:
    @tool(f"{HANDOFF_PREFIX}{agent_name}", description=description)
    def handoff(
        reason: str,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Transfer the conversation. `reason`: one short sentence on why."""
        return _handoff(agent_name, reason, state, tool_call_id)

    return handoff


def create_exercises_handoff_tool(agent_name: str, description: str) -> BaseTool:
    """Transfer to the exercises agent, passing what the student wants to practise."""

    @tool(f"{HANDOFF_PREFIX}{agent_name}", description=description)
    def handoff(
        reason: str,
        topic: str,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        level: Literal["beginner", "intermediate", "advanced"] = "beginner",
        course_code: str = "",
    ) -> Command:
        """Transfer to the exercises agent.
        `reason`: one short sentence on why. `topic`: what to practise.
        `level`: inferred from the conversation (default beginner). `course_code`: the course, if known."""
        request = {"topic": topic, "level": level, "course_code": course_code.strip().upper()}
        return _handoff(agent_name, reason, state, tool_call_id, {"exercise_request": request})

    return handoff
