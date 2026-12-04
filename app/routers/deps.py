import logging
import secrets
import uuid

from fastapi import Header, HTTPException, Request, status

from app.agents.runner import AgentRunner, TurnResult
from app.config import get_settings
from app.logging_config import student_id_var, thread_id_var
from app.schemas import ChatRequest

logger = logging.getLogger(__name__)


def get_runner(request: Request) -> AgentRunner:
    runner: AgentRunner | None = getattr(request.app.state, "runner", None)
    if runner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI agent is not configured yet (set OPENROUTER_API_KEY in .env and restart).",
        )
    return runner


def require_dev_key(x_dev_key: str | None = Header(default=None)) -> None:
    expected = get_settings().dev_api_key
    if expected is None:
        return
    if x_dev_key is None or not secrets.compare_digest(x_dev_key, expected.get_secret_value()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-Dev-Key")


def resolve_student_id(student_id: str | None) -> str | None:
    """The request's student_id; with mock student data and no id, the configured default student."""
    if student_id and student_id.strip():
        return student_id.strip()
    settings = get_settings()
    if settings.university_mode == "mock" and settings.university_mock_default_student:
        return settings.university_mock_default_student
    return None


async def run_turn(runner: AgentRunner, body: ChatRequest) -> tuple[str, TurnResult]:
    thread_id = body.thread_id or str(uuid.uuid4())
    thread_id_var.set(thread_id)
    student_id = resolve_student_id(body.student_id)
    if student_id:
        student_id_var.set(student_id)
    logger.info(
        "Chat turn started",
        extra={"event": "turn_started", "message_chars": len(body.message),
               "default_student_used": student_id is not None and not body.student_id},
    )
    try:
        return thread_id, await runner.run(body.message, thread_id, student_id, agent=body.agent)
    except Exception as exc:
        logger.exception("Chat turn failed", extra={"event": "turn_failed"})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The assistant failed to answer. Please try again.",
        ) from exc
