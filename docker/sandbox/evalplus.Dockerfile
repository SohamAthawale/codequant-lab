# EvalPlus evaluator (HumanEval+ v0.1.10, MBPP+ v0.2.0) for model-written code. Datasets AND the
# ground-truth output caches are baked in at build time, so runs are offline and the rootfs can be
# read-only. Run only with the hardened sandbox flags (harness/sandbox.py): --network none --read-only
# --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 + cpu/mem/pids limits.
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
COPY docker/sandbox/evalplus-requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/req.txt \
    && pip install --no-cache-dir --no-deps evalplus==0.3.1 \
    && useradd -u 1000 -m -s /bin/bash sandbox \
    && printf 'def load_dataset(*a, **k):\n    raise RuntimeError("datasets is not installed in the sandbox (EvalPerf unsupported)")\n' \
       > /usr/local/lib/python3.12/site-packages/datasets.py
# ^ evalplus.data imports `datasets` at module level but only EvalPerf uses it; a stub avoids pyarrow/pandas.
# appdirs honours XDG_CACHE_HOME -> evalplus CACHE_DIR=/opt/cache/evalplus (read-only at runtime)
ENV XDG_CACHE_HOME=/opt/cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /opt/cache && python - <<'PY'
from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
from evalplus.evaluate import get_groundtruth
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
he = get_human_eval_plus(); get_groundtruth(he, get_human_eval_plus_hash(), [])
mb = get_mbpp_plus(); get_groundtruth(mb, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
print("humaneval+", len(he), "mbpp+", len(mb))
PY
RUN chmod -R a+rX /opt/cache && ls -la /opt/cache/evalplus
USER 1000:1000
ENV HOME=/tmp
WORKDIR /work
