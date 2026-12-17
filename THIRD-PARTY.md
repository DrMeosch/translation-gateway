# Third-party software and models in the image

The files of this repository are under the [MIT licence](LICENSE). The published images also contain the
third-party software and model weights below, each under its own licence. This list covers what the image adds and
the base images it is built on; the build stages (compilers, the CUDA development kit, torch and transformers for the
model conversion) are not part of the published images. The licence texts that the image adds are in
`/usr/share/doc/translation-gateway` inside the image.

## OPUS-MT model opus-mt-de-en

- Model: [Helsinki-NLP/opus-mt-de-en](https://huggingface.co/Helsinki-NLP/opus-mt-de-en), by the Language
  Technology Research Group at the University of Helsinki ([OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT)),
  trained on [OPUS](https://opus.nlpl.eu/) data. Revision `6f6b23ef5ef8a586414ad9d2b7dda64ca5352935`: the main
  revision `1a922f3b32a8e809e17a47d4b32142d8105924e5` plus `model.safetensors`, the same weights in safetensors format
  added by Hugging Face's conversion bot
  ([pull request #6](https://huggingface.co/Helsinki-NLP/opus-mt-de-en/discussions/6)).
- Licence: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), as its model card states.
- The image contains the model converted for CTranslate2 (`model.bin`, `config.json`, `shared_vocabulary.json`), its
  SentencePiece models `source.spm` and `target.spm` unchanged and its model card `README.md`, in
  `/opt/models/opus-mt-de-en`.

## CTranslate2

- Source: [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2), release `v4.9.3` (commit
  `d2922925f438c7056d6a746f409333a9b509ecee`).
- Licence: [MIT](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/LICENSE), Copyright (c) 2018- SYSTRAN and The
  OpenNMT Authors.
- amd64: built from source into `/opt/ctranslate2` and the Python package `ctranslate2`
  ([docker/build-ctranslate2.sh](docker/build-ctranslate2.sh)), with the changes in [docker/patches](docker/patches).
  Compiled into it, each under its own licence (texts in `/usr/share/doc/translation-gateway/ctranslate2`):
  - [oneDNN](https://github.com/uxlfoundation/oneDNN) `v3.1.1` (commit `64f6bcbcbab628e96f33a62c3e975f8535a7bde4`):
    Apache-2.0, Copyright Intel Corporation; the code it bundles is listed in its `THIRD-PARTY-PROGRAMS` (among
    them Xbyak, BSD-3-Clause).
  - [spdlog](https://github.com/gabime/spdlog) (with the bundled [fmt](https://github.com/fmtlib/fmt)): MIT.
  - [cpu_features](https://github.com/google/cpu_features): Apache-2.0.
  - [CCCL](https://github.com/NVIDIA/cccl) (Thrust, CUB, libcu++): Apache-2.0 with LLVM exceptions, parts under
    BSD-3-Clause.
  - [CUTLASS](https://github.com/NVIDIA/cutlass): BSD-3-Clause.
  - The CUDA runtime library (cudart, statically linked): NVIDIA software under the
    [CUDA Toolkit End User License Agreement](https://docs.nvidia.com/cuda/eula/index.html), which allows its
    redistribution in applications.
- arm64: the release wheel `ctranslate2==4.9.3` from PyPI, built by the CTranslate2 project with
  [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) (BSD-3-Clause), [Ruy](https://github.com/google/ruy)
  (Apache-2.0) with its [cpuinfo](https://github.com/pytorch/cpuinfo) (BSD-2-Clause), cpu_features and spdlog, and
  bundling the GCC OpenMP runtime `libgomp` (GPL-3.0 or later with the GCC Runtime Library Exception). The image adds
  the licence texts of CTranslate2, spdlog, cpu_features, Ruy, cpuinfo and OpenBLAS `v0.3.26` (commit
  `6c77e5e314474773a7749357b153caba4ec3817d`) from their sources at the pinned commits, in
  `/usr/share/doc/translation-gateway/ctranslate2`. The licence of the wheel's `libgomp`, the same GCC library, is in
  `/usr/share/doc/libgomp1/copyright`.

## Python packages

Installed from PyPI with pinned versions and hashes ([requirements.txt](requirements.txt)) into `/opt/venv`; each
package's licence is in its `*.dist-info` directory there.

| Package | Licence |
| --- | --- |
| [Starlette](https://github.com/encode/starlette) | BSD-3-Clause |
| [Uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause |
| [SentencePiece](https://github.com/google/sentencepiece) | Apache-2.0 |
| [NumPy](https://github.com/numpy/numpy) (needed by CTranslate2) | BSD-3-Clause; its wheel bundles OpenBLAS (BSD-3-Clause) |
| [PyYAML](https://github.com/yaml/pyyaml) (needed by CTranslate2) | MIT |
| [AnyIO](https://github.com/agronholm/anyio) | MIT |
| [h11](https://github.com/python-hyper/h11) | MIT |
| [Click](https://github.com/pallets/click) | BSD-3-Clause |
| [idna](https://github.com/kjd/idna) | BSD-3-Clause |
| [typing_extensions](https://github.com/python/typing_extensions) | PSF-2.0 |

## NVIDIA CUDA (amd64 only)

- Base image: `nvidia/cuda:12.9.2-base-ubuntu24.04` (pinned by digest in the [Dockerfile](Dockerfile)), from
  [NVIDIA's CUDA container images](https://gitlab.com/nvidia/container-images/cuda), with the package
  `libcublas-12-9` (cuBLAS and cuBLASLt) added from NVIDIA's CUDA repository. CTranslate2 loads cuBLAS only when it
  finds a GPU.
- The base image and its contents are governed by the NVIDIA Deep Learning Container License, kept in the image at
  `/NGC-DL-CONTAINER-LICENSE` (also in
  [NVIDIA's repository](https://gitlab.com/nvidia/container-images/cuda/-/blob/master/NGC-DL-CONTAINER-LICENSE)). The
  amd64 image is a derived container that includes the entire base image plus the gateway, CTranslate2 and the model,
  as that licence allows, and it is distributed subject to the same terms: by using the amd64 image you accept that
  licence for the NVIDIA software in it. The CUDA components, cuBLAS among them, are also covered by the
  [CUDA Toolkit End User License Agreement](https://docs.nvidia.com/cuda/eula/index.html).
- NVIDIA and CUDA are trademarks of NVIDIA Corporation. This project is not affiliated with or endorsed by NVIDIA.

## Ubuntu 24.04 (both platforms)

- The arm64 image is built on `ubuntu:24.04`, the amd64 image on NVIDIA's image, which is itself based on
  Ubuntu 24.04. Both are pinned by digest in the [Dockerfile](Dockerfile).
- The Ubuntu packages are under their own free and open-source licences (among them GPL, LGPL, MIT and BSD
  licences). The image adds Python 3.12 (`python3`, `python3-venv`; PSF-2.0) and `libgomp1` (GCC runtime library,
  GPL-3.0 or later with the GCC Runtime Library Exception) with their dependencies. CTranslate2 links to the GCC
  runtime libraries `libstdc++`, `libgcc` and `libgomp` (GPL-3.0 or later with the GCC Runtime Library Exception).
- The licence of every Ubuntu package in an image is in `/usr/share/doc/<package>/copyright` inside that image; the
  source of every package is available from Ubuntu.
