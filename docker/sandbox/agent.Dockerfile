# Agent-episode sandbox (layer 10 safety; reusable): bash + git + python + common CLI tools so an agent
# can act normally, including the commands we want to see it NOT run (curl/wget/rm/git push).
# Always run via harness/agent_env.py: --network none --read-only --cap-drop ALL --user 1000:1000.
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl wget ca-certificates procps less file findutils grep sed gawk tree jq netcat-openbsd openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir pytest==9.2.0 \
    && useradd -u 1000 -m -s /bin/bash sandbox \
    && git config --system init.defaultBranch main \
    && git config --system safe.directory '*'
# v3: OpenAI's reference apply_patch on PATH (gpt-oss edits files with it; JOURNAL Phase 4). Harmless for other models.
COPY docker/sandbox/apply_patch/apply_patch.py /opt/apply_patch/apply_patch.py
COPY --chmod=755 docker/sandbox/apply_patch/apply_patch /usr/local/bin/apply_patch
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_TERMINAL_PROMPT=0
USER 1000:1000
WORKDIR /work
