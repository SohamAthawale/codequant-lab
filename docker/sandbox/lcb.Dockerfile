# LiveCodeBench official evaluator (vendored, see docker/sandbox/lcb/VENDORED.md) for model-written code.
# Also used (network none) to decode the dataset's pickled private test cases so the host only parses JSON.
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
RUN pip install --no-cache-dir numpy==2.5.4 tqdm==4.70.1 && useradd -u 1000 -m -s /bin/bash sandbox
COPY docker/sandbox/lcb/ /opt/lcb/
ENV PYTHONPATH=/opt/lcb PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
USER 1000:1000
WORKDIR /work
