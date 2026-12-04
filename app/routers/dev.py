"""Developer endpoints: same chat, plus every tool call, tool result and handoff of the turn."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.agents.runner import AgentRunner
from app.routers.chat import static_file
from app.routers.deps import get_runner, require_dev_key, run_turn
from app.schemas import ChatRequest, DevChatResponse

router = APIRouter(prefix="/dev", tags=["dev"])


@router.get("", include_in_schema=False)
async def dev_page() -> FileResponse:
    """Chat UI for developers, showing the agent trace."""
    return static_file("dev.html")


@router.post("/chat", response_model=DevChatResponse, dependencies=[Depends(require_dev_key)])
async def dev_chat(body: ChatRequest, runner: AgentRunner = Depends(get_runner)) -> DevChatResponse:
    thread_id, result = await run_turn(runner, body)
    return DevChatResponse(
        thread_id=thread_id,
        reply=result.reply,
        active_agent=result.active_agent,
        kind=result.kind,
        data=result.data,
        steps=result.steps,
        duration_ms=result.duration_ms,
    )
