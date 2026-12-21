# Multi-stage CUDA 12.4 build for llama-server-rs v10 (/viz + U-Space + LoRA Studio)
# Target: Cloud Run GPU (NVIDIA L4, sm_89)

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        ninja-build \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Ensure CUDA driver stub is discoverable by the linker during container build
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1

WORKDIR /src
COPY llama.cpp /src/llama.cpp

# Build shared libllama + libggml + libggml-cuda targeting NVIDIA L4 (sm_89)
RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_SSE42=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_COMMON=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DCMAKE_SHARED_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && cmake --build /src/llama.cpp/build --target llama ggml ggml-base ggml-cpu ggml-cuda -j"$(nproc)" \
    && mkdir -p /opt/llama-lib \
    && find /src/llama.cpp/build -name "lib*.so*" -exec cp -a {} /opt/llama-lib/ \; \
    && ls -la /opt/llama-lib

# Install minimal Rust toolchain and build llama-server-rs (zero external crates)
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable

COPY rust_llama_server /src/rust_llama_server
RUN LLAMA_CPP_DIR=/src/llama.cpp \
    LLAMA_LIB_DIR=/opt/llama-lib \
    RUSTFLAGS="-C link-arg=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs -C link-arg=-Wl,-rpath,/app/bin" \
    cargo build --release --manifest-path /src/rust_llama_server/Cargo.toml

# ---------------------------------------------------------------------------
# Runtime stage: lightweight CUDA 12.4 runtime + Python 3.12 bridge + /viz
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Install uv and provision isolated Python 3.12 venv for local_llm_adk.refusal.ui_bridge
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app
RUN mkdir -p /app/bin /app/models/gguf /app/output/traces/llama_server_rs /app/data

# Copy Rust binary and compiled libllama / libggml-cuda shared libraries
COPY --from=builder /opt/llama-lib/lib*.so* /app/bin/
COPY --from=builder /src/rust_llama_server/target/release/llama-server-rs /app/bin/llama-server-rs

# Copy Python refusal/LoRA/MoA backend + gguf-py + minimal evaluation & attribution data
COPY llama.cpp/gguf-py /app/llama.cpp/gguf-py
COPY local_llm_adk /app/local_llm_adk
COPY data/gemma4_benign_overrefusal_eval_60.json /app/data/gemma4_benign_overrefusal_eval_60.json
COPY output/2026-11-01_1147_gemma4_refusal_weight_attribution_results.json /app/output/2026-11-01_1147_gemma4_refusal_weight_attribution_results.json
COPY deploy/cloudrun-gpu/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh /app/bin/llama-server-rs

# Install Python 3.12 + packages required by ui_bridge, directions/gguf-py, and MoA registry
RUN uv venv --python 3.12 /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache \
        numpy \
        pyyaml \
        tqdm \
        requests \
        httpx \
        aiohttp \
        pydantic \
        orjson \
        zstandard \
        fastapi \
        uvicorn \
        mcp \
        "google-adk[a2a]" \
    && uv pip install --python /app/.venv/bin/python --no-cache --no-deps /app/llama.cpp/gguf-py \
    && /app/.venv/bin/python -c "import numpy, gguf, local_llm_adk.refusal.ui_bridge as ub; print('ui_bridge OK')"

ENV LD_LIBRARY_PATH=/app/bin:/usr/local/cuda/lib64 \
    LOCAL_LLM_ADK_ROOT=/app \
    LOCAL_LLM_PYTHON=/app/.venv/bin/python \
    PYTHONPATH=/app \
    LLAMA_SERVER_ENGINE=rust \
    LLAMA_SERVER_NO_RESTART=1 \
    LLAMA_LORA_ADMIN=on \
    LLAMA_ACTIVATIONS=on \
    PORT=8080

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
