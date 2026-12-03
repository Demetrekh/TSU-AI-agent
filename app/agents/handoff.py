"""Transfer tools: let one agent hand the conversation to another using a LangGraph `Command`.

Each agent runs as a subgraph inside the parent graph. A transfer tool returns
`Command(graph=Command.PARENT, goto=<agent>)`: execution leaves the current agent subgraph
and continues in the target agent's node of the parent graph. It also writes the tool
response message (required after every tool call) and the new `active_agent`.
"""

import logging
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

logger = logging.getLogger(__name__)

HANDOFF_PREFIX = "transfer_to_"


def create_handoff_tool(agent_name: str, description: str) -> BaseTool:
    name = f"{HANDOFF_PREFIX}{agent_name}"

    @tool(name, description=description)
    def handoff(
        reason: str,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Transfer the conversation. `reason`: one short sentence on why."""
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
            update={"messages": [*state["messages"], tool_message], "active_agent": agent_name},
        )

    return handoff
