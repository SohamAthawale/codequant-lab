# LoRA / QLoRA training for the Experiment Bench's Fine-tune tab (harness/train/train_lora.py, mounted at run time).
# Base: PyTorch 2.14.1 built for CUDA 13.2 (sm_120 / RTX 5060 Ti verified). The lock (uv pip compile) pins every
# transitive dependency; torch and its CUDA wheels are filtered out so the image's validated torch stack is kept.
FROM pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime@sha256:c4ab67f95221a342dff0e8ca4543a7b8885f79f7a0029c0e2e39685d5eaf1722
COPY docker/train/requirements.lock.txt /tmp/req.lock.txt
ENV PATH=/opt/train/bin:$PATH
RUN python -m venv --without-pip --system-site-packages /opt/train \
    && grep -vE '^((torch|triton|sympy|networkx|mpmath|filelock|fsspec|jinja2|markupsafe|typing-extensions|setuptools)==|nvidia-|cuda-)' /tmp/req.lock.txt > /tmp/req.txt \
    && python -m pip install --no-cache-dir --no-deps -r /tmp/req.txt \
    && python -c "import torch, transformers, peft, accelerate, bitsandbytes; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'bitsandbytes', bitsandbytes.__version__)"
RUN if ! getent passwd 1000 > /dev/null; then useradd -u 1000 -m -s /bin/bash trainer; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HOME=/tmp PYTHONPATH=/lab
USER 1000:1000
WORKDIR /tmp
