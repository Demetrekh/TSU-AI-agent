# TSU AI Agent

A multi-agent AI assistant that helps Tbilisi State University students choose subjects at semester registration and study the courses they take. Students ask in plain language, in Georgian or English. The assistant explains what courses are about, checks which ones they can take based on prerequisites, recommends subjects that match their interests, and tutors them with explanations and practice exercises built from the course syllabi.

Built with **LangChain + LangGraph**, served by **FastAPI**, with **DeepSeek** as the LLM, **Qdrant** for the course catalog, and local **sentence-transformers** embeddings.

## Link
https://tsu-ai-agent-577541802599.europe-west3.run.app/portal

small widget in the right low corner.

To get the tutor mode (explanations):
ask questions like:
┌───────────────────────────────────────┬──────────────────────────────────────┐
│               Georgian                │               English                │
├───────────────────────────────────────┼──────────────────────────────────────┤
│ ამიხსენი პოლიმორფიზმი                 │ Explain polymorphism                 │
├───────────────────────────────────────┼──────────────────────────────────────┤
│ მასწავლე Singleton პატერნი            │ Teach me the Singleton pattern       │
├───────────────────────────────────────┼──────────────────────────────────────┤
│ როგორ მუშაობს მემკვიდრეობა Python-ში? │ How does inheritance work in Python? │
├───────────────────────────────────────┼──────────────────────────────────────┤
│ მინდა ვისწავლო დიზაინის პატერნები     │ I want to learn design patterns      │
└───────────────────────────────────────┴──────────────────────────────────────┘ 
## Features

- **Five cooperating agents** that hand the conversation to each other:
  - `general`: greets the student, answers general questions, routes to the right specialist
  - `subject_chooser`: recommends subjects whose prerequisites the student has already passed, ranked by their interests
  - `course_info`: explains courses in depth (learning outcomes, topics, assessment, prerequisites) from the full syllabus
  - `tutor`: teaches course topics step by step, with runnable code examples, grounded in the syllabus
  - `exercises`: writes practice exercises (beginner, intermediate, advanced) and checks the student's answers
- **Tutor mode**: when the conversation reaches the tutor or exercises agent, the chat widget expands into a full-page tutor (chat with code highlighting, plus a Practice Lab) that continues the same conversation, and closes again when the student goes back.
- **Syllabus ingestion**: drop syllabus text files into `data/`. The LLM extracts the structured fields and the courses are loaded into Qdrant.
- **Free local embeddings**: `intfloat/multilingual-e5-small` runs on CPU and handles Georgian. No API key needed.
- **Embeddable chat widget**: a floating button for any web page, added with a single `<script>` tag.
- **Developer UI** with a step-by-step trace of tool calls, results and agent handoffs.
- **Structured logging** with request, thread and student context. Optional forwarding to Graylog.
- **Conversations in Redis** (optional): they survive restarts and redeploys. Without Redis they are kept in memory.
- **Starts with nothing configured**: missing integrations are reported by `/health` instead of crashing the app.

## Architecture

```
            ┌──────────────────────────── FastAPI ────────────────────────────┐
 student ──►│ POST /chat ──► AgentRunner ──► LangGraph parent graph           │
 widget     │                                 │  routes by active_agent       │
            │          ┌──────────┬───────────┼──────────┬───────────┐      │
            │          ▼          ▼           ▼          ▼           ▼      │
            │       general subject_chooser course_info tutor   exercises   │
            │          └──────── handoff tools (transfer_to_*) ────────┘    │
            └───────────────────────────────┬─────────────────────────────────┘
                                            │ tools
                     ┌──────────────────────┼───────────────────────┐
                     ▼                      ▼                       ▼
              Qdrant (courses)    University API (student     DeepSeek / OpenRouter
              + local embeddings   records, not built yet)        (LLM)
```

- Each agent is built with LangChain's `create_agent` (model → tools → model loop) and is a node of the parent graph, with its own prompt and tools.
- The tutor and exercises agents answer with structured output (explanation + code, or an exercise with task, starter code, hint and a hidden solution). The UI renders it as cards, and the solution never reaches the browser.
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

# Conversation storage (optional; without it conversations are kept in memory)
# Needs Redis 8 / Redis Stack (JSON + Search), e.g. a free Redis Cloud database.
# REDIS_URL=rediss://default:password@host:port/0
# ...or the parts: REDIS_HOST, REDIS_PORT, REDIS_USERNAME, REDIS_PASSWORD, REDIS_DB, REDIS_SSL=true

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
| + Redis | Conversations survive restarts and can be shared by several instances |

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
| `http://localhost:8000/tutor` | TSU courses tutor: chat and Practice Lab (also opened by the widget) |
| `http://localhost:8000/chatdm` | Full-page student chat |
| `http://localhost:8000/dev` | Developer chat with tool-call / handoff trace |
| `http://localhost:8000/health` | Which integrations are configured |
| `http://localhost:8000/docs` | OpenAPI docs |

## Docker

```bash
docker build -t tsu-ai-agent .
docker run --rm -p 8080:8080 --env-file .env tsu-ai-agent
```

Then open `http://localhost:8080/portal`.

- `.env` is passed in at run time and is never copied into the image.
- The image uses CPU-only PyTorch and has the embedding model built in, so it starts without downloading anything.
- Docker's `--env-file` keeps quotes as part of the value, so write `KEY=value` in `.env`, not `KEY="value"`.

## Deploy to Google Cloud Run

One-time setup:

1. Install the [Google Cloud SDK](https://cloud.google.com/sdk/docs/install).
2. Run:
   ```bash
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```

The project needs a billing account. Cloud Run scales to zero, so it costs nothing while idle.

Deploy from the project root (on Windows, use Git Bash):

```bash
./deploy.sh                  # build in Google Cloud Build (uploads only the source, a few MB)
./deploy.sh --local          # build with local Docker, push to Artifact Registry, deploy that image
./deploy.sh --local my-project-id
```

**What the script does**
- It reads the keys from your local `.env` (LLM, Qdrant, university API, …) and sets them as Cloud Run environment variables. `.env` itself is never uploaded.
- It deploys to `europe-west3` with 2 GiB of memory and a single instance. Without Redis, conversations are kept in memory, so all requests must reach the same instance. With Redis in `.env` you can raise `--max-instances`.
- The service URL is public, so `/dev` always gets a key. If `DEV_API_KEY` isn't in `.env`, the script generates one and prints it. Add it to `.env` to keep the same key on the next deploy.
- At the end it prints the service URL, the portal link and the widget `<script>` tag.

For a production deployment, move the keys to Secret Manager (`--set-secrets`) and configure Redis for conversations.

## API

### `POST /chat`

```json
{ "message": "Which subjects should I take this semester?", "thread_id": null, "student_id": "12345" }
```

```json
{ "thread_id": "b1c2...", "reply": "...", "active_agent": "subject_chooser" }
```

To continue the conversation, send the returned `thread_id` with the next message. `student_id` is temporary and will come from authentication once the university platform integration exists.

Optional request field `agent` (`tutor`, `exercises`, ...) sends the message to that agent instead of the active one; the tutor page uses it. Replies from the tutor and exercises agents also include `kind` (`explanation`, `exercise`, `review`, `message`) and `data` (the structured reply).

| Endpoint | Description |
|---|---|
| `GET /chat/history?thread_id=...` | The conversation so far and the active agent |
| `POST /chat/handback` | `{"thread_id": "...", "agent": "general"}`: give the conversation to another agent (used when the student leaves the tutor page) |
| `GET /tutor/courses` | Courses with their syllabus topics (tutor sidebar and Practice Lab) |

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

When a reply comes from the tutor or exercises agent, the widget opens `/tutor` as a full-page overlay on the host page. The tutor page continues the same conversation, and closes itself when the student presses "back" or asks something the tutor doesn't handle.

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
  agents/        graph, prompts, handoff tools, data tools, middleware, structured replies, runner
  routers/       /chat, /dev, /tutor, static pages, widget
  services/      courses (Qdrant + embeddings), syllabus extraction, university API client
  static/        chat.html, dev.html, portal.html, tutor.html, widget.js
  checkpointer.py  Redis or in-memory conversation storage
  config.py      all settings (reads .env)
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
- [x] Persistent conversation storage (Redis)
- [ ] Streaming responses in the widget
