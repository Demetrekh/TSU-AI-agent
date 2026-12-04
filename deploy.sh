#!/usr/bin/env bash
# Deploy the TSU AI Agent to Google Cloud Run.
#
# Usage (from the project root, in Git Bash on Windows or any bash):
#     ./deploy.sh                     build in Google Cloud Build, gcloud's default project
#     ./deploy.sh my-project-id       build in Cloud Build, that project
#     ./deploy.sh --local             build with your local Docker, push, deploy that image
#     ./deploy.sh --local my-project-id
#
# One-time setup (Windows):
#     1. Install the Google Cloud SDK: https://cloud.google.com/sdk/docs/install (Windows installer)
#     2. In a new terminal:
#            gcloud auth login
#            gcloud config set project YOUR_PROJECT_ID
#            gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
#     The project needs a billing account. Vertex AI is not needed: the agent calls DeepSeek/OpenRouter.
#
# How it works: the Dockerfile builds the app (CPU-only PyTorch, embedding model baked in).
# .dockerignore lets only app/, main.py, pyproject.toml and the mock students into the build,
# so .env is NOT uploaded. The keys are read from the local .env here and set as Cloud Run
# environment variables (for a real deployment, store them in Secret Manager and use
# --set-secrets instead).
set -euo pipefail
cd "$(dirname "$0")"

REGION="europe-west3"          # Frankfurt, the closest region to Georgia
SERVICE_NAME="tsu-ai-agent"    # Cloud Run service (lowercase letters, digits, hyphens)
REPOSITORY="tsu-ai-agent"      # Artifact Registry repository, used by --local

LOCAL_BUILD=false
if [ "${1:-}" = "--local" ]; then
  LOCAL_BUILD=true
  shift
fi

# --- checks -------------------------------------------------------------------------------
if ! command -v gcloud >/dev/null 2>&1; then
  echo "gcloud is not installed. Install the Google Cloud SDK: https://cloud.google.com/sdk/docs/install" >&2
  echo "then open a new terminal and do the one-time setup at the top of this script." >&2
  exit 1
fi
if $LOCAL_BUILD && ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker Desktop, or deploy without --local." >&2
  exit 1
fi
if [ ! -f .env ]; then
  echo "No .env file in $(pwd). The keys for Cloud Run are read from it." >&2
  exit 1
fi

PROJECT_ID="${1:-$(gcloud config get-value project 2>/dev/null || true)}"
if [ -z "$PROJECT_ID" ]; then
  echo "No Google Cloud project given. Run: ./deploy.sh YOUR_PROJECT_ID" >&2
  echo "or set a default once with: gcloud config set project YOUR_PROJECT_ID" >&2
  exit 1
fi

# --- settings from .env -------------------------------------------------------------------
# The last KEY=value line wins. Key names are case-insensitive, as in the app (Redis_Host = REDIS_HOST).
# Surrounding quotes and Windows line endings are stripped.
env_value() {
  local line value
  line="$(grep -iE "^[[:space:]]*$1[[:space:]]*=" .env | tail -n 1 || true)"
  value="${line#*=}"
  value="${value%$'\r'}"
  value="$(printf '%s' "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
  case "$value" in
    \"*\") value="${value:1:${#value}-2}" ;;
    \'*\') value="${value:1:${#value}-2}" ;;
  esac
  printf '%s' "$value"
}

# Passed to Cloud Run when set in .env. Everything else uses the defaults in app/config.py.
KEYS=(
  OPENROUTER_API_KEY OPENROUTER_BASE_URL LLM_MODEL LLM_TEMPERATURE
  GENERAL_AGENT_MODEL SUBJECT_CHOOSER_AGENT_MODEL COURSE_INFO_AGENT_MODEL TUTOR_AGENT_MODEL EXERCISES_AGENT_MODEL
  QDRANT_URL QDRANT_API_KEY QDRANT_COURSES_COLLECTION
  UNIVERSITY_API_BASE_URL UNIVERSITY_API_KEY UNIVERSITY_MOCK_DEFAULT_STUDENT
  REDIS_URL REDIS_HOST REDIS_PORT REDIS_USERNAME REDIS_PASSWORD REDIS_DB REDIS_SSL REDIS_CHECKPOINT_TTL_MINUTES
  CORS_ORIGINS DEV_API_KEY
  GRAYLOG_ENABLED GRAYLOG_HOST GRAYLOG_PORT GRAYLOG_PROTOCOL
)

for required in OPENROUTER_API_KEY QDRANT_URL; do
  if [ -z "$(env_value "$required")" ]; then
    echo "$required is not set in .env; the deployed agent would not work without it." >&2
    exit 1
  fi
done

if [ -n "$(env_value EMBEDDING_MODEL)" ] && [ "$(env_value EMBEDDING_MODEL)" != "intfloat/multilingual-e5-small" ]; then
  echo "Note: .env sets EMBEDDING_MODEL=$(env_value EMBEDDING_MODEL), but the image bakes in the" >&2
  echo "default model. Change ARG EMBEDDING_MODEL in the Dockerfile to match, or the course search will fail." >&2
fi

# /dev shows tool traces and the URL is public, so it always gets a key.
DEV_API_KEY="$(env_value DEV_API_KEY)"
GENERATED_DEV_KEY=false
if [ -z "$DEV_API_KEY" ]; then
  DEV_API_KEY="$(od -An -tx1 -N16 /dev/urandom | tr -d ' \n')"
  GENERATED_DEV_KEY=true
fi

# Written as a YAML file (values may contain commas, which --set-env-vars can't take).
# It holds secrets: kept in the project folder (gitignored, not in the Docker context) and deleted on exit.
ENV_FILE=".deploy-env.yaml"
trap 'rm -f "$ENV_FILE"' EXIT
: > "$ENV_FILE"
for key in "${KEYS[@]}"; do
  if [ "$key" = "DEV_API_KEY" ]; then
    value="$DEV_API_KEY"
  else
    value="$(env_value "$key")"
  fi
  [ -z "$value" ] && continue
  printf "%s: '%s'\n" "$key" "${value//\'/\'\'}" >> "$ENV_FILE"
done

# --- build and deploy ---------------------------------------------------------------------
# --max-instances 1: without Redis, conversations are kept in memory, so every request must reach the
#   same instance. With Redis configured in .env you can raise it.
# --memory 2Gi: the embedding model + PyTorch need more than the 512 MiB default.
# --cpu-boost: extra CPU while starting, so loading the model is faster on cold starts.
DEPLOY_ARGS=(
  --project="$PROJECT_ID"
  --region="$REGION"
  --env-vars-file="$ENV_FILE"
  --allow-unauthenticated
  --memory=2Gi
  --cpu=1
  --cpu-boost
  --max-instances=1
  --timeout=300
)

echo "Deploying $SERVICE_NAME to project $PROJECT_ID ($REGION)"
if $LOCAL_BUILD; then
  REGISTRY="$REGION-docker.pkg.dev"
  IMAGE="$REGISTRY/$PROJECT_ID/$REPOSITORY/$SERVICE_NAME:$(date +%Y%m%d-%H%M%S)"
  if ! gcloud artifacts repositories describe "$REPOSITORY" --project="$PROJECT_ID" --location="$REGION" >/dev/null 2>&1; then
    echo "Creating Artifact Registry repository $REPOSITORY"
    gcloud artifacts repositories create "$REPOSITORY" --project="$PROJECT_ID" --location="$REGION" --repository-format=docker
  fi
  gcloud auth configure-docker "$REGISTRY" --quiet
  # Cloud Run runs linux/amd64 images.
  docker build --platform linux/amd64 -t "$IMAGE" .
  docker push "$IMAGE"
  gcloud run deploy "$SERVICE_NAME" --image="$IMAGE" "${DEPLOY_ARGS[@]}"
else
  # Uploads the source (only what .dockerignore allows) and builds the Dockerfile in Cloud Build.
  gcloud run deploy "$SERVICE_NAME" --source=. "${DEPLOY_ARGS[@]}"
fi

URL="$(gcloud run services describe "$SERVICE_NAME" --project="$PROJECT_ID" --region="$REGION" --format='value(status.url)')"
echo
echo "Deployed: $URL"
echo "  Portal demo:  $URL/portal"
echo "  Health:       $URL/health"
echo "  Dev UI:       $URL/dev   (dev key below)"
echo "  Widget tag:   <script src=\"$URL/widget.js\" defer></script>"
if $GENERATED_DEV_KEY; then
  echo
  echo "Generated dev key: $DEV_API_KEY"
  echo "Add DEV_API_KEY=$DEV_API_KEY to .env to keep it on the next deploy (a new one is generated otherwise)."
fi
