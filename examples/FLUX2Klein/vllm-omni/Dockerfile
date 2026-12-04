# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# vLLM 0.34 targets PyTorch 2.14, which is provided by the 26.09 NGC PyTorch image.
ARG FROM_IMAGE_NAME=nvcr.io/nvidia/pytorch:26.09-py3
FROM ${FROM_IMAGE_NAME}

ARG AITUNE_VERSION=0.0.0
ARG VLLM_VERSION=0.34.0
ARG VLLM_OMNI_VERSION=0.34.0
ARG MAX_JOBS=2

ENV UV_BREAK_SYSTEM_PACKAGES=1
ENV UV_LINK_MODE=copy
ENV UV_SYSTEM_PYTHON=1
ENV UV_CONSTRAINT=${PIP_CONSTRAINT}
ENV UV_BUILD_CONSTRAINT=${PIP_CONSTRAINT}
ENV MAX_JOBS=${MAX_JOBS}
ENV NVCC_THREADS=1

# Pin the uv image so a new release does not invalidate the vLLM compilation cache.
COPY --from=ghcr.io/astral-sh/uv@sha256:adc68cd785ca65ea25c0611043b0a00b4ea3a22e1b54102fc084406d888082ee /uv /usr/local/bin/uv

# Preserve the bundled GPU/backend packages, including those NGC leaves unpinned.
# Incompatible dependencies must fail resolution rather than replace this stack.
RUN mkdir -p "$(dirname "${PIP_CONSTRAINT}")" && \
    python -c '\
from importlib.metadata import distributions; \
prefixes = ("torch", "triton", "pytorch-triton", "tensorrt", "nvidia-", "cuda-"); \
print("\n" + "\n".join(sorted( \
    "{}=={}".format(dist.metadata["Name"], dist.version) for dist in distributions() \
    if dist.metadata["Name"].lower().replace("_", "-").startswith(prefixes) \
)))' >> "${PIP_CONSTRAINT}"

# vLLM 0.34 pins CUTLASS DSL 4.8.0, which differs from the version that NGC pins, and requires
# cuDNN frontend 1.31.0 or later to replay CUDA graphs correctly; NGC 26.09 pins 1.28.0.
# Allow these packages to resolve without unpinning the CUDA runtime or PyTorch.
RUN sed -i -E '/^nvidia[-_](cutlass[-_]dsl|cudnn[-_]frontend)/d' "${PIP_CONSTRAINT}"

# vLLM's DeepGEMM extension includes elfutils headers, which the NGC image does not provide.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libdw-dev && \
    rm -rf /var/lib/apt/lists/*

# Set to the target GPUs' compute capabilities, for example "12.0", to compile fewer kernels.
# The NGC image sets TORCH_CUDA_ARCH_LIST, which would override a build argument of the same name.
ARG CUDA_ARCH_LIST=""

# Build vLLM against the PyTorch and CUDA stack provided by the NGC image.
RUN export TORCH_CUDA_ARCH_LIST="${CUDA_ARCH_LIST:-${TORCH_CUDA_ARCH_LIST}}" && \
    git clone --branch "v${VLLM_VERSION}" --depth 1 https://github.com/vllm-project/vllm.git /tmp/vllm && \
    cd /tmp/vllm && \
    python tools/use_existing_torch.py && \
    uv pip install -r requirements/build/cuda.txt && \
    uv pip install --no-build-isolation . && \
    rm -rf /tmp/vllm

RUN uv pip install "vllm-omni==${VLLM_OMNI_VERSION}"

WORKDIR /workspace/aitune
COPY . .

# Check GPU-dependent imports at runtime, where the host NVIDIA driver is available.
RUN SETUPTOOLS_SCM_PRETEND_VERSION_FOR_AITUNE="${AITUNE_VERSION}" uv pip install .

# OpenCV requires these system libraries even when no GUI is used.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libxcb1 libgl1 && \
    rm -rf /var/lib/apt/lists/*

# AIPerf is only a benchmark client, so it gets its own environment and cannot change the serving stack.
RUN env -u UV_CONSTRAINT -u UV_BUILD_CONSTRAINT UV_TOOL_BIN_DIR=/usr/local/bin uv tool install aiperf==0.14.0
