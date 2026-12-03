"""Runs one chat turn through the graph and extracts the reply plus a step-by-step trace."""

import logging
import time
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.callbacks import LoggingCallbackHandler
from app.agents.handoff import HANDOFF_PREFIX
from app.agents.state import GENERAL
from app.config import get_settings
from app.schemas import TraceStep

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    reply: str
    active_agent: str
    steps: list[TraceStep]
    duration_ms: float


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


def build_trace(messages: list[BaseMessage]) -> list[TraceStep]:
    steps: list[TraceStep] = []
    agent: str | None = None
    for message in messages:
        if isinstance(message, AIMessage):
            agent = message.response_metadata.get("agent", agent)
            if text := _text(message).strip():
                steps.append(TraceStep(type="agent_message", agent=agent, content=text))
            for call in message.tool_calls:
                if call["name"].startswith(HANDOFF_PREFIX):
                    steps.append(
                        TraceStep(
                            type="handoff",
                            agent=agent,
                            name=call["name"].removeprefix(HANDOFF_PREFIX),
                            args=call["args"],
                        )
                    )
                else:
                    steps.append(TraceStep(type="tool_call", agent=agent, name=call["name"], args=call["args"]))
        elif isinstance(message, ToolMessage) and not (message.name or "").startswith(HANDOFF_PREFIX):
            steps.append(TraceStep(type="tool_result", agent=agent, name=message.name, content=_text(message)))
    return steps


class AgentRunner:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self.graph = graph

    async def run(self, message: str, thread_id: str, student_id: str | None = None) -> TurnResult:
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": get_settings().agent_recursion_limit,
            "callbacks": [LoggingCallbackHandler()],
        }
        snapshot = await self.graph.aget_state(config)
        previous_count = len((snapshot.values or {}).get("messages", []))

        graph_input: dict = {"messages": [HumanMessage(content=message)]}
        if student_id:
            graph_input["student_id"] = student_id

        started = time.perf_counter()
        result = await self.graph.ainvoke(graph_input, config)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        new_messages = result["messages"][previous_count + 1 :]  # skip the human message we just added
        reply = next(
            (_text(m) for m in reversed(new_messages) if isinstance(m, AIMessage) and not m.tool_calls),
            "",
        )
        active_agent = result.get("active_agent") or GENERAL
        steps = build_trace(new_messages)

        logger.info(
            "Chat turn completed",
            extra={
                "event": "turn_completed",
                "active_agent": active_agent,
                "duration_ms": duration_ms,
                "tool_calls": sum(s.type == "tool_call" for s in steps),
                "handoffs": [s.name for s in steps if s.type == "handoff"],
            },
        )
        return TurnResult(reply=reply, active_agent=active_agent, steps=steps, duration_ms=duration_ms)
