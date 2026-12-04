from typing import Any, Literal

from pydantic import BaseModel, Field

AgentName = Literal["general", "subject_chooser", "course_info", "tutor", "exercises"]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, description="Conversation id; omit to start a new conversation")
    # Temporary: will come from authentication once the university app exists.
    student_id: str | None = None
    # Optional: send this message to a specific agent (the tutor page uses "tutor" / "exercises").
    agent: AgentName | None = None


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    active_agent: str
    # Structured reply of the tutor / exercises agents: kind = explanation | exercise | review | message.
    kind: str | None = None
    data: dict[str, Any] | None = None


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    agent: str | None = None
    kind: str | None = None
    data: dict[str, Any] | None = None


class HistoryResponse(BaseModel):
    thread_id: str
    active_agent: str
    messages: list[HistoryMessage]


class HandbackRequest(BaseModel):
    thread_id: str
    agent: AgentName = "general"


class TraceStep(BaseModel):
    type: Literal["agent_message", "tool_call", "tool_result", "handoff"]
    agent: str | None = None
    name: str | None = None
    args: dict[str, Any] | None = None
    content: str | None = None


class DevChatResponse(ChatResponse):
    steps: list[TraceStep]
    duration_ms: float
