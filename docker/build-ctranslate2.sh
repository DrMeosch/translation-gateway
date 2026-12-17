#!/usr/bin/env bash
# Builds CTranslate2 for the amd64 image: the library with its CPU backend (oneDNN) and CUDA kernels, and its Python
# module as a wheel. The release wheels on PyPI have no kernels for compute capability 5.0 (Maxwell), so this build
# adds them. Run in the stage ctranslate2 of the Dockerfile, on the CUDA development image.
#
# Usage: build-ctranslate2.sh <ctranslate2 source> <oneDNN source> <prefix>
#   <prefix>/lib      libctranslate2.so
#   <prefix>/wheel    the Python module, linked to <prefix>/lib
#   <prefix>/licences the licences of CTranslate2 and of the code compiled into it
# Environment: BUILD_JOBS (parallel compile jobs, default: the number of CPUs), CUDA_ARCHITECTURES (see below).
set -euo pipefail

src=${1:?usage: build-ctranslate2.sh <ctranslate2 source> <oneDNN source> <prefix>}
onednn_src=${2:?usage: build-ctranslate2.sh <ctranslate2 source> <oneDNN source> <prefix>}
prefix=${3:?usage: build-ctranslate2.sh <ctranslate2 source> <oneDNN source> <prefix>}
jobs=${BUILD_JOBS:-$(nproc)}
onednn=/opt/onednn

# GPUs: compute capability 5.0 (Maxwell, the oldest CUDA 12 supports) and the list of the release wheels (5.3 is
# left out, a Jetson that has no amd64 CPU). "86" also embeds PTX, which newer GPUs compile at load time.
# CUDA_ARCHITECTURES replaces the list, for example "50-real" for a build that translates on Maxwell GPUs only (any
# other GPU fails with "no kernel image is available"); for local builds and tests only, never publish such an image.
cuda_architectures=${CUDA_ARCHITECTURES:-"50-real;60-real;61-real;70-real;75-real;80-real;86;100-real;120-real"}

# oneDNN, the CPU matrix products in float32 and int8 on any x86-64 CPU, as the release wheels configure it.
cmake -S "$onednn_src" -B /tmp/onednn-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$onednn" \
  -DONEDNN_LIBRARY_TYPE=STATIC -DONEDNN_BUILD_EXAMPLES=OFF -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_GRAPH=OFF \
  -DONEDNN_ENABLE_WORKLOAD=INFERENCE -DONEDNN_ENABLE_PRIMITIVE="CONVOLUTION;REORDER"
cmake --build /tmp/onednn-build -j "$jobs" --target install

# CTranslate2 as the release wheels build it, without Intel MKL (oneDNN instead, on every CPU), without the tensor
# parallelism (several GPUs) and with these GPU architectures. cuBLAS is loaded at runtime, so the library also
# loads on a machine without CUDA.
cmake -S "$src" -B /tmp/ctranslate2-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_PREFIX_PATH="$onednn" -DCMAKE_CXX_FLAGS="-msse4.1" -DBUILD_CLI=OFF -DWITH_MKL=OFF -DWITH_DNNL=ON \
  -DOPENMP_RUNTIME=COMP -DWITH_CUDA=ON -DWITH_CUDNN=OFF -DCUDA_DYNAMIC_LOADING=ON \
  -DCMAKE_CUDA_FLAGS="-Xfatbin=-compress-all -Wno-deprecated-gpu-targets" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_architectures"
cmake --build /tmp/ctranslate2-build -j "$jobs" --target install
rm -rf /tmp/onednn-build /tmp/ctranslate2-build

# The library must hold code for every architecture asked for.
library=$(readlink -f "$prefix/lib/libctranslate2.so")
elves=$(cuobjdump --list-elf "$library")
for arch in ${cuda_architectures//;/ }; do
  arch=${arch%-real}
  grep -q "\.sm_${arch}\." <<<"$elves" || { echo "libctranslate2 has no code for sm_$arch" >&2; exit 1; }
done

# The Python module, linked to the library in <prefix>/lib.
python3 -m venv /tmp/build-venv
/tmp/build-venv/bin/pip install --no-cache-dir --require-hashes -r /tmp/requirements-build.txt
CTRANSLATE2_ROOT=$prefix /tmp/build-venv/bin/pip wheel --no-cache-dir --no-build-isolation --no-deps \
  -w "$prefix/wheel" "$src/python"
# The headers and CMake files were needed for the module only.
rm -rf /tmp/build-venv "$prefix/include" "$prefix/lib/cmake"

mkdir -p "$prefix/licences"
cp "$src/LICENSE" "$prefix/licences/CTranslate2-LICENSE"
cp "$onednn_src/LICENSE" "$prefix/licences/oneDNN-LICENSE"
cp "$onednn_src/THIRD-PARTY-PROGRAMS" "$prefix/licences/oneDNN-THIRD-PARTY-PROGRAMS"
for dir in spdlog cpu_features thrust cutlass; do
  found=
  for file in "$src/third_party/$dir"/LICENSE*; do
    [ -f "$file" ] || continue
    cp "$file" "$prefix/licences/$dir-$(basename "$file")"
    found=1
  done
  [ -n "$found" ] || { echo "no licence in third_party/$dir" >&2; exit 1; }
done
