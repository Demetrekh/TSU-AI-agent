"""Runs one chat turn through the graph and extracts the reply plus a step-by-step trace."""

import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.callbacks import LoggingCallbackHandler
from app.agents.handoff import HANDOFF_PREFIX
from app.agents.state import AGENTS, GENERAL
from app.config import get_settings
from app.schemas import HistoryMessage, TraceStep

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    reply: str
    active_agent: str
    steps: list[TraceStep]
    duration_ms: float
    # Structured reply of the tutor / exercises agents (see structured.py), for the tutor page.
    kind: str | None = None
    data: dict[str, Any] | None = None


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


def _is_reply(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and not message.tool_calls and bool(_text(message).strip())


class AgentRunner:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self.graph = graph

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    async def run(
        self, message: str, thread_id: str, student_id: str | None = None, agent: str | None = None
    ) -> TurnResult:
        """One chat turn. `agent` (optional) sends the message to that agent instead of the active one."""
        config = {
            **self._config(thread_id),
            "recursion_limit": get_settings().agent_recursion_limit,
            "callbacks": [LoggingCallbackHandler()],
        }
        snapshot = await self.graph.aget_state(config)
        previous_count = len((snapshot.values or {}).get("messages", []))

        graph_input: dict = {"messages": [HumanMessage(content=message)]}
        if student_id:
            graph_input["student_id"] = student_id
        if agent in AGENTS:
            graph_input["active_agent"] = agent  # the START router reads it

        started = time.perf_counter()
        result = await self.graph.ainvoke(graph_input, config)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        new_messages = result["messages"][previous_count + 1 :]  # skip the human message we just added
        last = next((m for m in reversed(new_messages) if _is_reply(m)), None)
        reply = _text(last) if last else ""
        meta = last.response_metadata if last else {}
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
        return TurnResult(
            reply=reply,
            active_agent=active_agent,
            steps=steps,
            duration_ms=duration_ms,
            kind=meta.get("kind"),
            data=meta.get("data"),
        )

    async def history(self, thread_id: str) -> tuple[str, list[HistoryMessage]]:
        """The conversation so far (student messages and agent replies) and the active agent."""
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values = snapshot.values or {}
        messages: list[HistoryMessage] = []
        for m in values.get("messages", []):
            if isinstance(m, HumanMessage):
                messages.append(HistoryMessage(role="user", content=_text(m)))
            elif _is_reply(m):
                meta = m.response_metadata
                messages.append(
                    HistoryMessage(
                        role="assistant", content=_text(m), agent=meta.get("agent"),
                        kind=meta.get("kind"), data=meta.get("data"),
                    )
                )
        return values.get("active_agent") or GENERAL, messages

    async def set_active_agent(self, thread_id: str, agent: str) -> bool:
        """Hand the conversation to `agent` without a chat turn (e.g. the student leaves the tutor page).
        Returns False if the thread doesn't exist."""
        config = self._config(thread_id)
        snapshot = await self.graph.aget_state(config)
        if not snapshot.values:
            return False
        await self.graph.aupdate_state(config, {"active_agent": agent}, as_node=snapshot.values.get("active_agent") or GENERAL)
        logger.info("Active agent set", extra={"event": "active_agent_set", "to_agent": agent})
        return True
