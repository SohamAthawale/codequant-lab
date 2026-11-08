# llama.cpp for the RTX 5060 Ti (Blackwell, sm_120 -> built as 120a-real so the native FP4 MMA path is compiled in).
# Pinned: release tag + commit SHA (checked at build time), CUDA base images by digest.
#
# Stages:
#   build   - compiler image (not used directly)
#   server  - slim runtime with llama-server                -> compose service `llm`
#   tools   - devel image with all llama.cpp binaries + convert_hf_to_gguf.py venv -> compose service `tools`

ARG CUDA_DEVEL=nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66
ARG CUDA_RUNTIME=nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867

FROM ${CUDA_DEVEL} AS build
ARG LLAMA_CPP_REF=b12144
ARG LLAMA_CPP_SHA=69ee2ecc0150ba7d1204a7f7393dfd651569db8c
# Host has 14.5 GiB RAM with swap full: nvcc/cicc peak ~1+ GB per job. Raise only with free RAM.
ARG BUILD_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake build-essential ca-certificates libssl-dev \
      python3 python3-pip python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${LLAMA_CPP_REF} https://github.com/ggml-org/llama.cpp /src \
    && test "$(git -C /src rev-parse HEAD)" = "${LLAMA_CPP_SHA}" \
    || (echo "llama.cpp ${LLAMA_CPP_REF} is not ${LLAMA_CPP_SHA}" >&2; exit 1)

# - CMAKE_CUDA_ARCHITECTURES=120: llama.cpp rewrites this to 120a-real (FP4 tensor-core instructions).
# - GGML_NATIVE=ON: CPU backend tuned for this host (AVX2/AVX-VNNI); matters for CPU-offloaded references.
#   Explicit CUDA archs bypass GPU auto-detection, so no GPU is needed at build time.
# - FA kernels: default set (f16-f16, q8_0-q8_0, q4_0-q4_0, bf16-bf16) covers the KV-cache matrix in plan §8.7.
#   Uncompiled K/V combos silently fall back to f16 with a warning -> harness greps server logs for it.
# - No web UI: --no-ui at runtime; skip the HF download so the build is offline-reproducible after clone.
RUN cmake -S /src -B /build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGGML_NATIVE=ON \
      -DLLAMA_OPENSSL=ON \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build /build --config Release -j${BUILD_JOBS} \
    && mkdir -p /app \
    && cp -P /build/bin/* /app/ \
    && find /build -name '*.so*' -exec cp -P {} /app/ \; \
    && git -C /src rev-parse HEAD > /app/LLAMA_CPP_COMMIT

FROM ${CUDA_RUNTIME} AS server
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3t64 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/ /app/
ENV LD_LIBRARY_PATH=/app
HEALTHCHECK NONE
ENTRYPOINT ["/app/llama-server"]

FROM build AS tools
RUN python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir -r /src/requirements/requirements-convert_hf_to_gguf.txt \
    && /venv/bin/pip install --no-cache-dir /src/gguf-py
ENV PATH=/app:/venv/bin:$PATH LD_LIBRARY_PATH=/app
WORKDIR /src
