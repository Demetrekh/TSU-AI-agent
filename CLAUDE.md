# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A multi-agent assistant (LangChain + LangGraph, served by FastAPI) that helps TSU students choose subjects at semester registration and tutors them on course material (explanations and exercises from the syllabi). The LLM is DeepSeek via OpenRouter, the course catalog lives in Qdrant, student records come from the university main server (not built yet), and logs go to Graylog. All integrations are optional at startup; unconfigured ones are reported by `GET /health` and make the related tools return `{"error": ...}`.

## Commands

Windows venv at `.venv` (Python 3.14; project requires >= 3.11).

- Install: `uv sync --extra dev` (or `.venv\Scripts\python -m pip install -e .[dev]`)
- Run server: `.venv\Scripts\python main.py` (or `uvicorn app.main:app --reload`)
- Tests: `.venv\Scripts\python -m pytest`; single test: `.venv\Scripts\python -m pytest tests/test_graph.py::test_handoff_to_subject_chooser_and_recommendation`
- Load courses into Qdrant: `.venv\Scripts\python -m scripts.ingest_courses [path] [--recreate]` (path defaults to `data`; relative paths and `.env` are resolved from the project root via `PROJECT_ROOT` in `app/config.py`, so scripts also run as plain files from the IDE). A folder means: the LLM extracts each syllabus text file (no extension or `.txt`) via `app/services/syllabus.py`, saves `data/courses.json` for review, then ingests. `scripts/extract_courses.py` does only the extraction step. Pass a JSON file (e.g. the edited `data/courses.json`) to skip the LLM step. `--recreate` drops the collection first (needed after changing the embedding model, or to remove old courses).

- Docker: `docker build -t tsu-ai-agent .` then `docker run --rm -p 8080:8080 --env-file .env tsu-ai-agent`. `.dockerignore` is an allow-list (app/, main.py, pyproject.toml, data/students.mock.json); the Dockerfile installs CPU-only torch and bakes the embedding model in (`HF_HUB_OFFLINE=1` at run time).
- Deploy to Cloud Run: `./deploy.sh [--local] [PROJECT_ID]` (Git Bash). Keys are read from `.env` into a temporary `.deploy-env.yaml` (gitignored) passed as `--env-vars-file`; region europe-west3, 2Gi, `--max-instances=1` because without Redis conversations live in InMemorySaver. `env_value` matches key names case-insensitively, like pydantic-settings.

Configuration is all in `app/config.py` (pydantic-settings, reads `.env`; empty values count as unset).

## Architecture

**Graph** (`app/agents/graph.py`): the parent `StateGraph` (`AgentState` in `state.py`) routes from START by `state.active_agent` (default `general`) to one of five agent nodes: `general`, `subject_chooser`, `course_info`, `tutor`, `exercises`. Each agent is a `create_agent` graph (state schema `AgentNodeState`) with its own prompt (`prompts.py`), tools and an `AgentNodeMiddleware` (`middleware.py`) that sets `active_agent`, adds the dynamic prompt part (`prompt_extra`, e.g. the current exercise), forces `parallel_tool_calls=False`, and tags replies with `response_metadata["agent"]`. A request's optional `agent` field is written to `active_agent` before START, so the tutor page can address an agent directly.

**Structured replies** (`structured.py`): `tutor` uses `ToolStrategy(TutorResponse)`, `exercises` uses `ToolStrategy(NewExercise | AnswerReview | Reply)` (ToolStrategy forces a tool call every turn: a transfer or the response). The middleware's `after_agent` turns `structured_response` into a normal AIMessage (Markdown `content` + `response_metadata` `kind`/`data`) and clears it. `NewExercise` is stored in state `exercise` with its solution (shown to the exercises agent to check answers) while `data` omits the solution, so it never reaches the browser. `transfer_to_exercises` passes `topic`/`level`/`course_code` in state `exercise_request`.

**Handoffs** (`app/agents/handoff.py`): `transfer_to_<agent>` tools return `Command(graph=Command.PARENT, goto=<agent>)`. The command exits the current subgraph, appends the required ToolMessage, and sets `active_agent`. `active_agent` is checkpointed per `thread_id` (see Conversation storage below), so later turns go straight to the agent that last had the conversation. New threads start at `general`. To add an agent, add a name in `state.py` (and `AgentName` in `config.py`/`schemas.py`), a prompt, a handoff tool, and an entry in `build_graph`. New shared state fields go in both `AgentState` and `AgentNodeState` (a create_agent child only sees fields in its own schema).

**Student identity**: `student_id` comes in the chat request (temporary until auth exists), is stored in graph state, and reaches tools through `InjectedState("student_id")`, so it never appears in tool schemas. Injected params must default to `None`, or ToolNode raises KeyError when the field is missing.

**Data layer** (`app/services/`):
- `university.py` defines the HTTP contract the future main server must implement: `GET /api/v1/students/{id}` and `GET /api/v1/students/{id}/passed-subjects`. While `UNIVERSITY_API_BASE_URL` is unset, `MockUniversityClient` serves students from `data/students.mock.json` (`demo`, `freshman`, `senior`; `/portal` uses `demo`). In mock mode a chat request without `student_id` uses `UNIVERSITY_MOCK_DEFAULT_STUDENT` (default `demo`; `deps.resolve_student_id`), never with the real API. Pages and `widget.js` are served with `Cache-Control: no-cache`. `/health` reports `student_records`: `api` / `mock` / `unavailable`.
- `recommend_courses` falls back to ranking the whole catalog by interests when there is no student ID or the records can't be loaded, returning `prerequisites_checked: false`; the prompt tells the agent to say so and list prerequisites. The agent must never tell students to "log in" (there is no login).
- `courses.py` stores one Qdrant point per course via langchain-qdrant. Metadata lives under the `metadata.` payload prefix: `code`, `prerequisites`, `unlocks`, `learning_outcomes`, etc. Eligibility is computed by a payload-filter scroll plus a Python subset check of prerequisites against passed codes. `recommend_courses` then ranks eligible courses by semantic similarity to the student's interests. Course codes must match between the university API and Qdrant. Syllabi have no real codes yet, so codes (and prerequisite codes) are derived from names by `course_code_from_name` ("Design Patterns" -> `DESIGN-PATTERNS`); the university API must use the same scheme until real codes exist. The embedded text is a short summary (name, description, outcomes, topics); the full syllabus is stored in `metadata.syllabus` and only returned by `get_course_details`.
- Embeddings (`get_embeddings` in `courses.py`): `EMBEDDING_PROVIDER=huggingface` (default) runs a local sentence-transformers model (`intfloat/multilingual-e5-small`, with the e5 `query: ` / `passage: ` prefixes), imported lazily and warmed up in a background thread at startup; `openai` uses any OpenAI-compatible endpoint. Changing provider or model changes the vector size, so re-ingest with `--recreate`.

**Conversation storage** (`app/checkpointer.py`): `AsyncShallowRedisSaver` (latest checkpoint only, TTL refreshed on read) when `REDIS_URL` or `REDIS_HOST`... is set (needs Redis JSON + Search modules), else `InMemorySaver`; Redis failures fall back to memory with a warning. `/health` reports `conversation_store`.

**Tutor mode**: `widget.js` opens `/tutor?embed=1&thread_id=...&origin=...` (`static/tutor.html`: chat + Practice Lab, course sidebar from `GET /tutor/courses`) as a full-page iframe overlay when `active_agent` is `tutor`/`exercises`. The page loads `GET /chat/history`, posts `tsu-tutor-exit` to the widget when a reply comes from another agent, and on "back" calls `POST /chat/handback` (sets `active_agent` via `aupdate_state`) then posts `tsu-tutor-close`.

**API** (`app/routers/`): `POST /chat` (student API), `GET /chatdm` (student UI), `GET /widget.js` (embeddable floating chat widget, calls `/chat` on the origin it was loaded from; `data-student-id` / `data-api` attributes), `GET /portal` (mock gradebook page showing the widget), `GET /dev` (dev UI), `POST /dev/chat` (same turn, plus a `steps` trace of tool calls, results and handoffs; guarded by `X-Dev-Key` when `DEV_API_KEY` is set). Both chat endpoints go through `deps.run_turn` -> `AgentRunner.run` (`app/agents/runner.py`), which builds the trace from the messages added during the turn. The producing agent is tagged in `AIMessage.response_metadata["agent"]`, not in `name`, which would be sent to the provider.

**Logging** (`app/logging_config.py`, `app/agents/callbacks.py`): log important events with `extra={"event": ..., ...}`. Context vars add request_id, thread_id and student_id to every record. graypy forwards all extras to Graylog as GELF fields. `LoggingCallbackHandler` logs every LLM call (tokens, latency) and tool call.

**Tests** use `build_graph(model_factory=...)` with a scripted fake chat model and patched services, so they need no keys or servers.

**Scripts import only from `app`**, never `from scripts...`: pywin32 in the venv ships a `scripts` namespace package that wins when a script is run as a plain file. Shared script logic goes in `app/`.

## Git

Git currently resolves this folder to a repository rooted at the user's home directory (`C:\Users\Hp`). Don't run `git add -A` or similar there. Suggest `git init` inside this folder if version control is needed.
