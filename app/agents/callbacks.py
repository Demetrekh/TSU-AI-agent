"""LangChain callback handler that logs every LLM call and tool call (forwarded to Graylog)."""

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger("app.agents.trace")

_MAX_LOG_CHARS = 2000


def _clip(value: Any) -> str:
    text = str(value)
    return text if len(text) <= _MAX_LOG_CHARS else text[:_MAX_LOG_CHARS] + "...[truncated]"


class LoggingCallbackHandler(AsyncCallbackHandler):
    def __init__(self) -> None:
        self._started: dict[UUID, float] = {}
        self._agents: dict[UUID, str | None] = {}

    def _elapsed_ms(self, run_id: UUID) -> float | None:
        started = self._started.pop(run_id, None)
        return round((time.perf_counter() - started) * 1000, 1) if started else None

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        self._started[run_id] = time.perf_counter()
        agent = (metadata or {}).get("agent")
        self._agents[run_id] = agent
        logger.debug("LLM call started", extra={"event": "llm_start", "agent": agent})

    async def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        usage = (response.llm_output or {}).get("token_usage") or {}
        model = (response.llm_output or {}).get("model_name")
        logger.info(
            "LLM call finished",
            extra={
                "event": "llm_end",
                "agent": self._agents.pop(run_id, None),
                "model": model,
                "duration_ms": self._elapsed_ms(run_id),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
        )

    async def on_llm_error(self, error: BaseException, *, run_id, **kwargs) -> None:
        logger.error(
            "LLM call failed",
            extra={"event": "llm_error", "duration_ms": self._elapsed_ms(run_id), "error": repr(error)},
        )

    async def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None:
        self._started[run_id] = time.perf_counter()
        logger.info(
            "Tool call started",
            extra={"event": "tool_start", "tool": (serialized or {}).get("name"), "tool_input": _clip(input_str)},
        )

    async def on_tool_end(self, output, *, run_id, name: str | None = None, **kwargs) -> None:
        logger.info(
            "Tool call finished",
            extra={
                "event": "tool_end",
                "tool": name,
                "duration_ms": self._elapsed_ms(run_id),
                "tool_output": _clip(getattr(output, "content", output)),
            },
        )

    async def on_tool_error(self, error: BaseException, *, run_id, name: str | None = None, **kwargs) -> None:
        logger.error(
            "Tool call failed",
            extra={"event": "tool_error", "tool": name, "duration_ms": self._elapsed_ms(run_id), "error": repr(error)},
        )
