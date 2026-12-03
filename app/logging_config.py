"""Logging setup: console output plus an optional Graylog (GELF) handler.

Every record is enriched with the current request id / thread id / student id
(from context variables set per request) and with any `extra={...}` fields.
graypy forwards those attributes to Graylog as additional GELF fields, so they
are searchable there (e.g. `agent:subject_chooser AND event:tool_end`).
"""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

from app.config import Settings

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
thread_id_var: ContextVar[str] = ContextVar("thread_id", default="-")
student_id_var: ContextVar[str] = ContextVar("student_id", default="-")

_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class ContextFilter(logging.Filter):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._environment = settings.environment
        self._app = settings.app_name

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.thread_id = thread_id_var.get()
        record.student_id = student_id_var.get()
        record.environment = self._environment
        record.app = self._app
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


_TEXT_FORMAT = (
    "%(asctime)s %(levelname)-7s [%(name)s] "
    "[req=%(request_id)s thread=%(thread_id)s] %(message)s"
)


def _build_graylog_handler(settings: Settings) -> logging.Handler:
    import graypy

    common = {"facility": settings.graylog_facility}
    host, port = settings.graylog_host, settings.graylog_port
    if settings.graylog_protocol == "udp":
        return graypy.GELFUDPHandler(host, port, **common)
    if settings.graylog_protocol == "tcp":
        return graypy.GELFTCPHandler(host, port, **common)
    if settings.graylog_protocol == "tls":
        return graypy.GELFTLSHandler(
            host,
            port,
            validate=settings.graylog_tls_verify,
            ca_certs=settings.graylog_tls_ca_certs,
            certfile=settings.graylog_tls_certfile,
            keyfile=settings.graylog_tls_keyfile,
            **common,
        )
    return graypy.GELFHTTPHandler(host, port, path=settings.graylog_http_path, **common)


def setup_logging(settings: Settings) -> None:
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)

    context_filter = ContextFilter(settings)

    console = logging.StreamHandler(sys.stdout)
    console.addFilter(context_filter)
    console.setFormatter(JsonFormatter() if settings.log_json else logging.Formatter(_TEXT_FORMAT))
    root.addHandler(console)

    if settings.graylog_enabled:
        if not settings.graylog_host:
            logging.getLogger(__name__).warning("GRAYLOG_ENABLED=true but GRAYLOG_HOST is empty; Graylog disabled")
        else:
            gelf = _build_graylog_handler(settings)
            gelf.addFilter(context_filter)
            root.addHandler(gelf)
            logging.getLogger(__name__).info(
                "Graylog logging enabled",
                extra={"graylog_host": settings.graylog_host, "graylog_protocol": settings.graylog_protocol},
            )

    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
