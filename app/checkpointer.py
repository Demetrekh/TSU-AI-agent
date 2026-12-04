"""Where conversations are stored: Redis when configured, otherwise process memory.

Redis uses LangGraph's shallow Redis checkpointer, which keeps only the latest state of each
conversation (all the app needs) and so uses little memory, with a TTL that is refreshed on every read.
It needs Redis 8 or Redis Stack (JSON + Search modules). If Redis can't be reached or lacks the
modules, the app logs a warning and falls back to memory instead of failing to start.
"""

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings

logger = logging.getLogger(__name__)

StoreKind = Literal["redis", "memory"]
_CONNECT_TIMEOUT_SECONDS = 15


async def open_checkpointer(stack: AsyncExitStack, settings: Settings) -> tuple[BaseCheckpointSaver, StoreKind]:
    url = settings.redis_connection_url
    if url is None:
        return InMemorySaver(), "memory"

    from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver

    ttl = None
    if settings.redis_checkpoint_ttl_minutes:
        ttl = {"default_ttl": settings.redis_checkpoint_ttl_minutes, "refresh_on_read": True}
    try:
        saver = await asyncio.wait_for(
            stack.enter_async_context(
                AsyncShallowRedisSaver.from_conn_string(url, ttl=ttl, connection_args={"socket_connect_timeout": 5})
            ),
            timeout=_CONNECT_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning(
            "Redis checkpointer unavailable, keeping conversations in memory: %s: %s",
            type(exc).__name__, exc, extra={"event": "redis_unavailable"},
        )
        return InMemorySaver(), "memory"
    logger.info("Conversations are stored in Redis", extra={"event": "redis_connected"})
    return saver, "redis"
