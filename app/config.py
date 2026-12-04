"""Application settings, loaded from environment variables / the `.env` file.

Every external integration (OpenRouter, Qdrant, the university API, Graylog) is optional
at startup: missing values never crash the app, the dependent feature just reports that
it is not configured. Fill in `.env` (see `.env.example`) to switch them on.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentName = Literal["general", "subject_chooser", "course_info", "tutor", "exercises"]

# Absolute, so `.env` and `data/` are found whatever folder a script is started from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,  # `KEY=` in .env means "not set", so defaults apply
    )

    # --- Application -------------------------------------------------------------
    app_name: str = "TSU AI Agent"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["*"]  # JSON list in .env, e.g. ["http://localhost:3000"]
    # If set, /dev/chat requires the header `X-Dev-Key: <value>`.
    dev_api_key: SecretStr | None = None

    # --- LLM via OpenRouter ------------------------------------------------------
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Optional OpenRouter attribution headers (HTTP-Referer / X-Title).
    openrouter_app_url: str | None = None
    openrouter_app_title: str | None = "TSU AI Agent"

    llm_model: str = "deepseek/deepseek-v4-flash"
    llm_temperature: float = 0.2
    llm_max_tokens: int | None = None
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # Per-agent overrides; fall back to llm_model / openrouter_api_key when unset.
    general_agent_model: str | None = None
    general_agent_api_key: SecretStr | None = None
    subject_chooser_agent_model: str | None = None
    subject_chooser_agent_api_key: SecretStr | None = None
    course_info_agent_model: str | None = None
    course_info_agent_api_key: SecretStr | None = None
    tutor_agent_model: str | None = None
    tutor_agent_api_key: SecretStr | None = None
    exercises_agent_model: str | None = None
    exercises_agent_api_key: SecretStr | None = None

    # --- Embeddings -----------------------------------------------------------------
    # "huggingface": local sentence-transformers model, free, no key (downloaded once, then cached).
    # "openai": any OpenAI-compatible endpoint; key / base URL fall back to the OpenRouter ones.
    # Changing provider or model changes the vectors: re-run ingest_courses with --recreate.
    embedding_provider: Literal["huggingface", "openai"] = "huggingface"
    embedding_model: str | None = None  # default depends on the provider, see embedding_model_name
    # huggingface only.
    embedding_device: str = "cpu"  # "cuda" if a GPU is available
    # Text prepended before embedding. Unset: "query: " / "passage: " for e5 models (they were
    # trained with them), nothing for other models.
    embedding_query_prefix: str | None = None
    embedding_document_prefix: str | None = None
    # openai only.
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    embedding_dimensions: int | None = None

    # --- Qdrant -------------------------------------------------------------------
    qdrant_url: str | None = None  # e.g. https://xxxx.cloud.qdrant.io:6333
    qdrant_api_key: SecretStr | None = None
    qdrant_courses_collection: str = "tsu_courses"
    qdrant_prefer_grpc: bool = False
    qdrant_timeout_seconds: int = 10
    retriever_top_k: int = 5

    # --- University main server ---------------------------------------------------
    university_api_base_url: str | None = None  # e.g. https://api.university.example
    university_api_key: SecretStr | None = None  # sent as `Authorization: Bearer <key>`
    university_api_timeout_seconds: float = 10.0
    # Used instead of the API while UNIVERSITY_API_BASE_URL is unset (for testing before the main
    # server exists). Relative to the project root. Ignored once the API URL is set.
    university_mock_file: str = "data/students.mock.json"
    # Mock mode only: student used when a chat request has no student_id, so every UI gets
    # personal recommendations. Never applied with the real API.
    university_mock_default_student: str | None = "demo"

    # --- Redis (conversation storage) -----------------------------------------------
    # When set, conversations are saved in Redis (LangGraph checkpointer), so they survive restarts
    # and several instances can share them. Unset: kept in process memory.
    # Needs Redis 8 or Redis Stack (JSON + Search modules), e.g. Redis Cloud's free database.
    # Either a full URL (redis://user:pass@host:port/0, rediss:// for TLS) or the parts below.
    redis_url: str | None = None
    redis_host: str | None = None
    redis_port: int = 6379
    redis_username: str | None = None
    redis_password: SecretStr | None = None
    redis_db: int = 0
    redis_ssl: bool = False
    # Conversations expire after this many minutes without activity (None: never). Default 7 days.
    redis_checkpoint_ttl_minutes: int | None = 7 * 24 * 60

    # --- Logging / Graylog --------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False  # JSON lines on stdout instead of human-readable text
    graylog_enabled: bool = False
    graylog_host: str | None = None
    graylog_port: int = 12201
    graylog_protocol: Literal["udp", "tcp", "tls", "http"] = "udp"
    graylog_http_path: str = "/gelf"
    graylog_tls_verify: bool = True
    graylog_tls_ca_certs: str | None = None
    graylog_tls_certfile: str | None = None
    graylog_tls_keyfile: str | None = None
    graylog_facility: str = "tsu-ai-agent"

    # --- Agent behaviour ----------------------------------------------------------
    agent_recursion_limit: int = 25
    recommendation_count: int = 10

    # --- Helpers ------------------------------------------------------------------
    def model_for(self, agent: AgentName) -> str:
        return getattr(self, f"{agent}_agent_model") or self.llm_model

    def api_key_for(self, agent: AgentName) -> SecretStr | None:
        return getattr(self, f"{agent}_agent_api_key") or self.openrouter_api_key

    @property
    def embedding_model_name(self) -> str:
        if self.embedding_model:
            return self.embedding_model
        if self.embedding_provider == "huggingface":
            return "intfloat/multilingual-e5-small"  # multilingual (incl. Georgian), ~470 MB, fast on CPU
        return "openai/text-embedding-3-small"

    def embedding_prefixes(self) -> tuple[str, str]:
        """(query prefix, document prefix) for the local embedding model."""
        is_e5 = "e5" in self.embedding_model_name.lower()
        query = self.embedding_query_prefix if self.embedding_query_prefix is not None else ("query: " if is_e5 else "")
        doc = self.embedding_document_prefix if self.embedding_document_prefix is not None else ("passage: " if is_e5 else "")
        return query, doc

    @property
    def llm_configured(self) -> bool:
        return self.openrouter_api_key is not None

    @property
    def qdrant_configured(self) -> bool:
        return bool(self.qdrant_url)

    @property
    def redis_connection_url(self) -> str | None:
        """Redis URL built from REDIS_URL, or from the host/port/user/password parts."""
        if self.redis_url and "://" in self.redis_url:
            return self.redis_url
        address = self.redis_host or self.redis_url  # REDIS_URL may be just "host:port"
        if not address:
            return None
        if ":" not in address:
            address = f"{address}:{self.redis_port}"
        auth = ""
        if self.redis_password is not None:
            auth = f"{quote(self.redis_username or '', safe='')}:{quote(self.redis_password.get_secret_value(), safe='')}@"
        elif self.redis_username:
            auth = f"{quote(self.redis_username, safe='')}@"
        scheme = "rediss" if self.redis_ssl else "redis"
        return f"{scheme}://{auth}{address}/{self.redis_db}"

    @property
    def redis_configured(self) -> bool:
        return self.redis_connection_url is not None

    @property
    def university_api_configured(self) -> bool:
        return bool(self.university_api_base_url)

    @property
    def university_mock_path(self) -> Path:
        path = Path(self.university_mock_file)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def university_mode(self) -> Literal["api", "mock"] | None:
        """Where student records come from: the real API, the mock file, or nowhere."""
        if self.university_api_configured:
            return "api"
        return "mock" if self.university_mock_path.is_file() else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
