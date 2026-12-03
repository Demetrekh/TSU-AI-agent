from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, description="Conversation id; omit to start a new conversation")
    # Temporary: will come from authentication once the university app exists.
    student_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    active_agent: str


class TraceStep(BaseModel):
    type: Literal["agent_message", "tool_call", "tool_result", "handoff"]
    agent: str | None = None
    name: str | None = None
    args: dict[str, Any] | None = None
    content: str | None = None


class DevChatResponse(ChatResponse):
    steps: list[TraceStep]
    duration_ms: float
