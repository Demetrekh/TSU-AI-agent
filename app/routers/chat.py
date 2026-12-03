"""Student-facing endpoints: the chat API and the student chat page."""

from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.agents.runner import AgentRunner
from app.routers.deps import get_runner, run_turn
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, runner: AgentRunner = Depends(get_runner)) -> ChatResponse:
    """Send a message and get the assistant's reply. Reuse `thread_id` to continue a conversation."""
    thread_id, result = await run_turn(runner, body)
    return ChatResponse(thread_id=thread_id, reply=result.reply, active_agent=result.active_agent)


@router.get("/chatdm", include_in_schema=False)
async def chat_page() -> FileResponse:
    """Chat UI for students."""
    return FileResponse(STATIC_DIR / "chat.html")
