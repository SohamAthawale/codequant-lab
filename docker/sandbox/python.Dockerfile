# Runs untrusted model-written Python. Always started with the hardened flags in plan §4.4
# (see harness sandbox runner): --network none --read-only --cap-drop ALL --pids-limit ... --user 1000:1000
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
RUN pip install --no-cache-dir pytest==9.2.0 \
    && useradd -u 1000 -m -s /bin/bash sandbox
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
USER 1000:1000
WORKDIR /work
