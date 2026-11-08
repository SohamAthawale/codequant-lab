# Orchestrator: runs suites against `llm`, starts sandbox / SWE-bench containers via the host's Docker socket.
# The socket is root-equivalent on the host: dedicated machine only, never exposed (see README).
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
COPY --from=docker:29-cli@sha256:2357639ad1ea7d0194134bf3292622fd4e562483966ed674e5d7c945b5f3b28d /usr/local/bin/docker /usr/local/bin/docker
COPY --from=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# venv lives outside /lab/harness, which is bind-mounted at runtime and would hide it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH PYTHONPATH=/lab PYTHONUNBUFFERED=1
WORKDIR /lab/harness
COPY harness/pyproject.toml harness/uv.lock ./
RUN uv sync --frozen --no-install-project
WORKDIR /lab
ENTRYPOINT ["python"]
