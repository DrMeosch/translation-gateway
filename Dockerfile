# syntax=docker/dockerfile:1.29
#
# Translation with OPUS-MT models and CTranslate2, OpenAI-compatible POST /v1/chat/completions on port 8000.
# One image per platform from this file (README "Build locally"):
#   linux/amd64   NVIDIA GPU when one is present (compute capability 5.0 and newer; host driver 575 or newer, or
#                 a 535, 550, 560, 565, 570 or 580 branch), CPU otherwise
#   linux/arm64   CPU
# The target `test` runs the unit tests and the linter in the image: docker build --target test .
# The workflow .github/workflows/image.yml builds, tests and publishes both platforms.
#
# The models of models.toml are downloaded at build time from their pinned Hugging Face revision, checked against
# their SHA-256 and converted for CTranslate2, so a container downloads nothing and needs no volume. The licences of
# the gateway and of what the image adds to its base image are in /usr/share/doc/translation-gateway.

ARG TARGETARCH

FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS ubuntu
FROM nvidia/cuda:12.9.2-devel-ubuntu24.04@sha256:16656a1ef115bca9e1f820c6349876f1486d2b3c9a0e615773799fe402960dc5 AS cuda-devel
FROM nvidia/cuda:12.9.2-base-ubuntu24.04@sha256:bb0d3cf98bade70e5bf3e15d92355d1418b9628f59b7ed853e83ea66ff20fa49 AS cuda-base

# CTranslate2 4.9.3 with CUDA kernels down to compute capability 5.0, which its release wheels lack, and oneDNN for
# the CPU (docker/build-ctranslate2.sh). Sources by release tag, checked against the expected commits.
FROM cuda-devel AS ctranslate2-build
ARG CTRANSLATE2_VERSION=4.9.3
ARG CTRANSLATE2_COMMIT=d2922925f438c7056d6a746f409333a9b509ecee
ARG ONEDNN_VERSION=3.1.1
ARG ONEDNN_COMMIT=64f6bcbcbab628e96f33a62c3e975f8535a7bde4
# Parallel compile jobs; each CUDA one needs a few GB of memory.
ARG BUILD_JOBS
# The GPU architectures to compile for, in CMake's format; empty: the list in docker/build-ctranslate2.sh. For local
# builds and tests only: the image translates on those GPU generations only, so never publish one built with it.
ARG CUDA_ARCHITECTURES
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential cmake git ca-certificates python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src/ctranslate2 \
    && git -C /src/ctranslate2 fetch -q --depth 1 https://github.com/OpenNMT/CTranslate2 "refs/tags/v$CTRANSLATE2_VERSION" \
    && [ "$(git -C /src/ctranslate2 rev-parse FETCH_HEAD^{commit})" = "$CTRANSLATE2_COMMIT" ] \
    && git -C /src/ctranslate2 checkout -q FETCH_HEAD \
    && git -C /src/ctranslate2 submodule update -q --init --depth 1 \
        third_party/spdlog third_party/cpu_features third_party/thrust third_party/cutlass \
    && git init -q /src/onednn \
    && git -C /src/onednn fetch -q --depth 1 https://github.com/uxlfoundation/oneDNN "refs/tags/v$ONEDNN_VERSION" \
    && [ "$(git -C /src/onednn rev-parse FETCH_HEAD^{commit})" = "$ONEDNN_COMMIT" ] \
    && git -C /src/onednn checkout -q FETCH_HEAD
COPY docker/patches/ /src/patches/
RUN git -C /src/ctranslate2 apply /src/patches/ctranslate2-*.patch
COPY requirements-build.txt /tmp/
COPY docker/build-ctranslate2.sh /usr/local/bin/
RUN BUILD_JOBS=${BUILD_JOBS:-$(nproc)} CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES \
    build-ctranslate2.sh /src/ctranslate2 /src/onednn /opt/ctranslate2

# Only the result of the build (/opt/ctranslate2), which the workflow caches: it exports this stage and passes it
# back with --build-context ctranslate2-build=<directory>.
FROM scratch AS ctranslate2-amd64
COPY --from=ctranslate2-build /opt/ctranslate2/ /opt/ctranslate2/

# arm64 installs CTranslate2's release wheel (CPU only) from requirements.txt instead.
# The wheel carries no licence texts, so those of CTranslate2, of the code compiled into it and of its OpenBLAS are
# taken from the sources of the same release, checked against the expected commits.
FROM ubuntu AS ctranslate2-arm64
ARG CTRANSLATE2_VERSION=4.9.3
ARG CTRANSLATE2_COMMIT=d2922925f438c7056d6a746f409333a9b509ecee
ARG OPENBLAS_VERSION=0.3.26
ARG OPENBLAS_COMMIT=6c77e5e314474773a7749357b153caba4ec3817d
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src/ctranslate2 \
    && git -C /src/ctranslate2 fetch -q --depth 1 https://github.com/OpenNMT/CTranslate2 "refs/tags/v$CTRANSLATE2_VERSION" \
    && [ "$(git -C /src/ctranslate2 rev-parse FETCH_HEAD^{commit})" = "$CTRANSLATE2_COMMIT" ] \
    && git -C /src/ctranslate2 checkout -q FETCH_HEAD \
    && git -C /src/ctranslate2 submodule update -q --init --depth 1 \
        third_party/spdlog third_party/cpu_features third_party/ruy \
    && git -C /src/ctranslate2/third_party/ruy submodule update -q --init --depth 1 third_party/cpuinfo \
    && git init -q /src/openblas \
    && git -C /src/openblas fetch -q --depth 1 https://github.com/OpenMathLib/OpenBLAS "refs/tags/v$OPENBLAS_VERSION" \
    && [ "$(git -C /src/openblas rev-parse FETCH_HEAD^{commit})" = "$OPENBLAS_COMMIT" ] \
    && git -C /src/openblas checkout -q FETCH_HEAD \
    && mkdir -p /opt/ctranslate2/lib /opt/ctranslate2/wheel /opt/ctranslate2/licences \
    && cp /src/ctranslate2/LICENSE /opt/ctranslate2/licences/CTranslate2-LICENSE \
    && cp /src/openblas/LICENSE /opt/ctranslate2/licences/OpenBLAS-LICENSE \
    && for dir in spdlog cpu_features ruy ruy/third_party/cpuinfo; do \
        found=; \
        for file in /src/ctranslate2/third_party/$dir/LICENSE*; do \
            [ -f "$file" ] || continue; \
            cp "$file" "/opt/ctranslate2/licences/$(basename "$dir")-$(basename "$file")" && found=1; \
        done; \
        [ -n "$found" ] || { echo "no licence in third_party/$dir" >&2; exit 1; }; \
    done

FROM ctranslate2-${TARGETARCH} AS ctranslate2

# The models of models.toml: downloaded at their pinned revision, checked against their SHA-256 and converted for
# CTranslate2 (docker/convert-models.py). The converted files do not depend on the platform, so this stage runs on
# the platform of the build machine. torch and transformers are needed here only, not in the image.
FROM --platform=$BUILDPLATFORM ubuntu AS models
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-convert.txt /tmp/
RUN python3 -m venv /opt/convert \
    && /opt/convert/bin/pip install --no-cache-dir --require-hashes -r /tmp/requirements-convert.txt
COPY models.toml docker/convert-models.py /tmp/convert/
COPY translation_gateway/__init__.py translation_gateway/catalogue.py /tmp/convert/translation_gateway/
RUN PYTHONPATH=/tmp/convert /opt/convert/bin/python /tmp/convert/convert-models.py /tmp/convert/models.toml /opt/models

# amd64: CUDA 12 with cuBLAS, the only CUDA library CTranslate2 loads (at runtime, when it finds a GPU).
FROM cuda-base AS base-amd64
ARG CUBLAS_VERSION=12.9.2.10-1
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends libcublas-12-9="$CUBLAS_VERSION" \
    && rm -rf /var/lib/apt/lists/*
FROM ubuntu AS base-arm64

FROM base-${TARGETARCH} AS app
ARG CTRANSLATE2_VERSION=4.9.3
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/translation-gateway/
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /opt/translation-gateway/requirements.txt
COPY --from=ctranslate2 /opt/ctranslate2/ /opt/ctranslate2/
RUN if [ -n "$(ls /opt/ctranslate2/wheel)" ]; then \
        /opt/venv/bin/pip install --no-cache-dir --no-deps /opt/ctranslate2/wheel/*.whl && rm -r /opt/ctranslate2/wheel; \
    fi \
    && /opt/venv/bin/python -c "import ctranslate2, sys; print('CTranslate2', ctranslate2.__version__); \
sys.exit(ctranslate2.__version__ != '$CTRANSLATE2_VERSION')"
COPY --from=models /opt/models/ /opt/models/
COPY models.toml /opt/translation-gateway/
COPY translation_gateway /opt/translation-gateway/translation_gateway
COPY LICENSE THIRD-PARTY.md /usr/share/doc/translation-gateway/
RUN cp -r /opt/ctranslate2/licences /usr/share/doc/translation-gateway/ctranslate2 \
    && chmod -R a+rX /opt/models /opt/translation-gateway /usr/share/doc/translation-gateway
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/translation-gateway \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN useradd --system --uid 10001 --no-create-home --home-dir /nonexistent translator
WORKDIR /tmp

FROM app AS test
COPY requirements-test.txt /opt/translation-gateway/
RUN /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /opt/translation-gateway/requirements-test.txt
COPY pyproject.toml /opt/translation-gateway/
COPY tests /opt/translation-gateway/tests
COPY docker /opt/translation-gateway/docker
USER translator
WORKDIR /opt/translation-gateway
RUN ruff check --no-cache . && ruff format --no-cache --check . && python -m pytest -p no:cacheprovider -q

FROM app AS runtime
LABEL org.opencontainers.image.title="translation-gateway" \
      org.opencontainers.image.description="Text translation with OPUS-MT models and CTranslate2, OpenAI-compatible POST /v1/chat/completions on port 8000. Bundled third-party licences: /usr/share/doc/translation-gateway." \
      org.opencontainers.image.licenses="MIT"
USER translator
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\") or 8000}/health', timeout=4)"]
ENTRYPOINT ["python", "-m", "translation_gateway"]
