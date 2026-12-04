"""FastAPI application. Run with `python main.py` or `uvicorn app.main:app --reload`."""

import asyncio
import logging
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from app.agents.graph import build_graph
from app.agents.runner import AgentRunner
from app.checkpointer import open_checkpointer
from app.config import get_settings
from app.llm import LLMNotConfiguredError
from app.logging_config import request_id_var, setup_logging
from app.routers import chat, dev, tutor
from app.services.courses import get_embeddings
from app.services.university import close_university_client

logger = logging.getLogger(__name__)


def _warm_up_embeddings() -> None:
    try:
        get_embeddings()
    except Exception as exc:  # the search tools will report the same error to the user
        logger.warning("Embedding model not loaded: %s", exc, extra={"event": "embedding_warmup_failed"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    stack = AsyncExitStack()
    # Redis when configured (conversations survive restarts), otherwise process memory.
    checkpointer, app.state.conversation_store = await open_checkpointer(stack, settings)
    try:
        app.state.runner = AgentRunner(build_graph(checkpointer=checkpointer))
        logger.info(
            "Agent graph ready",
            extra={"event": "startup", "model": settings.llm_model, "conversation_store": app.state.conversation_store},
        )
    except LLMNotConfiguredError as exc:
        app.state.runner = None
        logger.warning("Agent graph not started: %s", exc, extra={"event": "startup_degraded"})

    if not settings.qdrant_configured:
        logger.warning("qdrant is not configured; course tools will return errors")
    if settings.university_mode == "mock":
        logger.warning("university_api is not configured; using mock students from %s", settings.university_mock_path)
    elif settings.university_mode is None:
        logger.warning("university_api is not configured; recommendations will not check prerequisites")

    warmup = None
    if settings.qdrant_configured and settings.embedding_provider == "huggingface":
        # Load the local embedding model in the background so the first course search isn't slow.
        warmup = asyncio.create_task(asyncio.to_thread(_warm_up_embeddings))

    yield
    if warmup is not None and not warmup.done():
        warmup.cancel()
    await close_university_client()
    await stack.aclose()
    logger.info("Shutdown complete", extra={"event": "shutdown"})


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings)

    app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request_id_var.set(request_id)
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return response

    @app.get("/health", tags=["health"])
    async def health(request: Request) -> dict:
        return {
            "status": "ok",
            "agent_ready": getattr(request.app.state, "runner", None) is not None,
            "llm_configured": settings.llm_configured,
            "qdrant_configured": settings.qdrant_configured,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model_name,
            "university_api_configured": settings.university_api_configured,
            "student_records": settings.university_mode or "unavailable",  # "api" | "mock" | "unavailable"
            "graylog_enabled": settings.graylog_enabled,
            "redis_configured": settings.redis_configured,
            # "redis" | "memory" (Redis configured but unreachable also means "memory")
            "conversation_store": getattr(request.app.state, "conversation_store", None),
        }

    app.include_router(chat.router)
    app.include_router(dev.router)
    app.include_router(tutor.router)
    return app


app = create_app()
