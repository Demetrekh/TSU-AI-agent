# TSU AI Agent

A multi-agent AI assistant that helps Tbilisi State University students choose subjects at semester registration. Students ask in plain language, in Georgian or English. The assistant explains what courses are about, checks which ones they can take based on prerequisites, and recommends subjects that match their interests.

Built with **LangChain + LangGraph**, served by **FastAPI**, with **DeepSeek** as the LLM, **Qdrant** for the course catalog, and local **sentence-transformers** embeddings.

## Features

- **Three cooperating agents** that hand the conversation to each other:
  - `general`: greets the student, answers general questions, routes to the right specialist
  - `subject_chooser`: recommends subjects whose prerequisites the student has already passed, ranked by their interests
  - `course_info`: explains courses in depth (learning outcomes, topics, assessment, prerequisites) from the full syllabus
- **Syllabus ingestion**: drop syllabus text files into `data/`. The LLM extracts the structured fields and the courses are loaded into Qdrant.
- **Free local embeddings**: `intfloat/multilingual-e5-small` runs on CPU and handles Georgian. No API key needed.
- **Embeddable chat widget**: a floating button for any web page, added with a single `<script>` tag.
- **Developer UI** with a step-by-step trace of tool calls, results and agent handoffs.
- **Structured logging** with request, thread and student context. Optional forwarding to Graylog.
- **Starts with nothing configured**: missing integrations are reported by `/health` instead of crashing the app.

## Architecture

```
            ┌──────────────────────────── FastAPI ────────────────────────────┐
 student ──►│ POST /chat ──► AgentRunner ──► LangGraph parent graph           │
 widget     │                                 │  routes by active_agent       │
            │                     ┌───────────┼──────────────┐                │
            │                     ▼           ▼              ▼                │
            │                 general   subject_chooser  course_info          │
            │                     └── handoff tools (transfer_to_*) ──┘       │
            └───────────────────────────────┬─────────────────────────────────┘
                                            │ tools
                     ┌──────────────────────┼───────────────────────┐
                     ▼                      ▼                       ▼
              Qdrant (courses)    University API (student     DeepSeek / OpenRouter
              + local embeddings   records, not built yet)        (LLM)
```

- Each agent is its own LangGraph subgraph (model → tools → model loop) with its own prompt and tools.
- A handoff tool returns `Command(graph=Command.PARENT, goto=<agent>)`. The active agent is saved per conversation (`thread_id`), so the next message goes straight to it.
- The student ID is passed to tools from graph state. It never appears in tool schemas, so the LLM can't read another student's records.
- Eligibility is computed with a Qdrant payload filter plus a check that every prerequisite is in the student's passed subjects. The eligible courses are then ranked by semantic similarity to the student's interests.

## Getting started

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or plain pip).

```bash
git clone <repo-url>
cd TSU-AI-agent
uv sync --extra dev
```

With pip instead: `python -m venv .venv`, then `.venv\Scripts\python -m pip install -e .[dev]`.

The first install downloads PyTorch, which is large. The embedding model (~470 MB) downloads the first time it's used and is cached after that.

### Configuration

Create a `.env` file in the project root. Every setting is optional at startup (see `app/config.py` for all of them):

```env
# LLM: DeepSeek directly (any OpenAI-compatible provider works)
OPENROUTER_API_KEY=sk-...
OPENROUTER_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
# ...or through OpenRouter: leave the base URL out and use LLM_MODEL=deepseek/deepseek-v4-flash

# Course catalog
QDRANT_URL=https://xxxx.cloud.qdrant.io:6333
QDRANT_API_KEY=...

# University main server (not built yet; leave empty)
# UNIVERSITY_API_BASE_URL=
# UNIVERSITY_API_KEY=

# Optional
# DEV_API_KEY=some-secret            # protects /dev/chat
# GRAYLOG_ENABLED=true
# GRAYLOG_HOST=graylog.example.com
# EMBEDDING_MODEL=BAAI/bge-m3        # better quality, ~2.3 GB
```

| Configured | What works |
|---|---|
| LLM key only | Chat, widget, general questions |
| + Qdrant (after ingest) | Course search, course details, interest-based recommendations |
| + University API (or the bundled mock students) | Eligibility checks and personal recommendations from passed subjects |

### Load the course catalog

Put one syllabus per text file in `data/` (no extension or `.txt`), then run:

```bash
uv run python -m scripts.ingest_courses                     # extract with the LLM, save data/courses.json, ingest
uv run python -m scripts.ingest_courses data/courses.json   # ingest a reviewed/edited JSON (no LLM call)
```

- Review `data/courses.json` after extraction. If something is wrong, fix it and ingest the JSON directly.
- Add `--recreate` to drop the collection first. You need it after changing the embedding model, or to remove old courses.
- To extract without loading into Qdrant: `uv run python -m scripts.extract_courses`.

Syllabi don't have official course codes yet, so codes are made from course names. For example, "Design Patterns" becomes `DESIGN-PATTERNS`. Prerequisites that are worded differently but name the same course are merged into one code.

### Run

```bash
uv run python main.py
```

| URL | What it is |
|---|---|
| `http://localhost:8000/portal` | Demo student portal (gradebook page) with the chat widget |
| `http://localhost:8000/chatdm` | Full-page student chat |
| `http://localhost:8000/dev` | Developer chat with tool-call / handoff trace |
| `http://localhost:8000/health` | Which integrations are configured |
| `http://localhost:8000/docs` | OpenAPI docs |

## API

### `POST /chat`

```json
{ "message": "Which subjects should I take this semester?", "thread_id": null, "student_id": "12345" }
```

```json
{ "thread_id": "b1c2...", "reply": "...", "active_agent": "subject_chooser" }
```

To continue the conversation, send the returned `thread_id` with the next message. `student_id` is temporary and will come from authentication once the university platform integration exists.

`POST /dev/chat` takes the same body and also returns `steps` (tool calls, results, handoffs) and `duration_ms`. When `DEV_API_KEY` is set, it requires the `X-Dev-Key` header.

## Embedding the chat widget

```html
<script src="https://<agent-host>/widget.js" data-student-id="12345" defer></script>
```

| Attribute | Default | Description |
|---|---|---|
| `data-student-id` | none | Student ID sent with each message |
| `data-api` | origin of the script | Base URL of the agent server |
| `data-title` | `TSU ასისტენტი` | Panel title |

The widget is self-contained, with no dependencies. It supports dark mode, goes full-screen on mobile, and keeps the conversation across page reloads. Before production, restrict `CORS_ORIGINS` in `.env` to the platform's domain.

## University API contract

The main server is not built yet. The assistant expects these endpoints (see `app/services/university.py`):

```
GET /api/v1/students/{id}                  -> profile (name, faculty, program, year, GPA)
GET /api/v1/students/{id}/passed-subjects  -> list of {code, name, grade, credits, semester}
```

Auth: `Authorization: Bearer <UNIVERSITY_API_KEY>`. Course codes must match the ones in Qdrant.

**Until the server exists**, student records come from `data/students.mock.json`, which has three test students:

| Student ID | Passed | Can take |
|---|---|---|
| `demo` | Basics of Programming, OOP 1 (C++), Data Structures | Design Patterns, OOP 2, Practical AI, Software Engineering |
| `freshman` | Basics of Programming | OOP 2 |
| `senior` | most prerequisites, plus OOP 2 and Design Patterns | Modeling and Simulation, Practical AI, Software Engineering |

The `/portal` demo uses `demo`. In the other UIs, enter the ID yourself (⚙️ in the widget, or the Student ID field in `/chatdm` and `/dev`). Once `UNIVERSITY_API_BASE_URL` is set, the real API is used instead.

If records can't be loaded (no ID, unknown ID, server down), recommendations still work. They rank the whole catalog by interests, and the agent says that prerequisites weren't checked.

## Project structure

```
app/
  agents/      graph, prompts, handoff tools, data tools, runner, logging callbacks
  routers/     /chat, /dev, static pages, widget
  services/    courses (Qdrant + embeddings), syllabus extraction, university API client
  static/      chat.html, dev.html, portal.html, widget.js
  config.py    all settings (reads .env)
scripts/       ingest_courses.py, extract_courses.py
data/          syllabus text files and the extracted courses.json
tests/         graph and syllabus tests (no API keys or servers needed)
```

## Tests

```bash
uv run pytest
```

The tests use a scripted fake chat model and patched services, so they need no API keys or running servers.

## Roadmap

- [ ] Integration with the university main server (student records, authentication)
- [ ] Official course codes in place of name-based codes
- [ ] Persistent conversation storage (Postgres/Redis) in place of in-memory checkpoints
- [ ] Streaming responses in the widget
