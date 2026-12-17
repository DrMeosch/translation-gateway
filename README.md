# translation-gateway

Text translation with [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) models as a container image, with an
OpenAI-compatible API, for self-hosting behind an OpenAI-compatible proxy such as LiteLLM.

The image serves [Helsinki-NLP/opus-mt-de-en](https://huggingface.co/Helsinki-NLP/opus-mt-de-en) (German to English),
a MarianMT text-to-text model, with [CTranslate2](https://github.com/OpenNMT/CTranslate2) 4.9.3. It answers
`POST /v1/chat/completions` on port 8000: the last user message is translated and returned as the assistant message.
The same amd64 image runs on an NVIDIA GPU when one is present and on the CPU otherwise. The model is converted at
build time from a pinned revision whose files are checked against their SHA-256, so a container downloads nothing and
needs no volume. More language pairs can be added in [`models.toml`](models.toml) without code changes.

> Status: alpha. Image tags, defaults and the API details can still change between releases. Pin an image by its
> digest (see [Image tags](#image-tags)).

## Platforms

| Platform | Runs on |
| --- | --- |
| `linux/amd64` | An NVIDIA GPU (compute capability 5.0, Maxwell, and newer; driver 575 or newer, or a 535, 550, 560, 565, 570 or 580 branch) when the container gets one, else the CPU (any x86-64 CPU) |
| `linux/arm64` | The CPU (64-bit ARM) |

Both are published under one multi-platform tag, so `docker pull` picks the right one, and under a tag per platform.

## Run

On the CPU:

```sh
docker run -d --name translation-gateway -p 127.0.0.1:8000:8000 \
  --read-only --tmpfs /tmp:size=16m --memory 2g --cap-drop ALL --security-opt no-new-privileges:true \
  ghcr.io/drmeosch/translation-gateway:<short commit SHA>@sha256:<digest>
```

On an NVIDIA GPU (amd64 host with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) and an NVIDIA driver 575
or newer, or a driver of the 535, 550, 560, 565, 570 or 580 branch, as the CUDA 12.9 base image requires), add
`--gpus all` (or `--gpus device=<n>` for one GPU). The gateway uses the first GPU it sees. With any other, older driver
the Toolkit refuses to start the container with `--gpus` (it does not fall back to the CPU); `-e
NVIDIA_DISABLE_REQUIRE=true` bypasses that check, at your own risk.

The gateway has no authentication: keep the port on a private network or behind a proxy that checks keys, as above
where it is only published on the loopback address. The container runs as an unprivileged user, works with a
read-only root file system and reports its state through the Docker health check (`GET /health`).

Translate:

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "opus-mt-de-en", "messages": [{"role": "user", "content": "Guten Morgen! Wie geht es Ihnen?"}]}'
```

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1765900000,
  "model": "opus-mt-de-en",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Good morning! How are you?", "refusal": null},
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}
}
```

### With LiteLLM

Register the gateway with LiteLLM's `openai/` provider and its base URL:

```yaml
model_list:
  - model_name: opus-mt-de-en
    litellm_params:
      model: openai/opus-mt-de-en
      api_base: http://translation-gateway:8000/v1
      api_key: none # the gateway checks no key, but the provider needs one
```

## API

### `POST /v1/chat/completions`

The request follows the [OpenAI chat completions API](https://platform.openai.com/docs/api-reference/chat/create):

- `model` is the id of a model of `GET /v1/models`, for example `opus-mt-de-en` (source and target language in the
  name).
- `messages`: the last message with the role `user` is translated. Its `content` is a string or an array of `text`
  parts (joined with a line break); other kinds of parts, such as images, are refused. System, assistant and earlier
  user messages are ignored: the model translates, it does not follow instructions.
- `stream`: `true` is supported, see [Streaming](#streaming).
- `stream_options.include_usage`: `true` adds the usage chunk at the end of a stream.

All other fields are ignored, in particular the sampling fields: `temperature`, `top_p`, `n`, `max_tokens`,
`max_completion_tokens`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `logprobs`, `tools` and
`response_format`. The translation is a beam search with the model's beam size (4), so the same text always gets the
same translation, and there is always one choice whose `finish_reason` is `stop`.

`usage` counts the model's SentencePiece tokens: `prompt_tokens` are the source tokens (with one end-of-sentence
token per translated piece), `completion_tokens` the tokens of the translation.

### Streaming

With `"stream": true` the answer is a stream of server-sent events in OpenAI's format (`chat.completion.chunk`), ended
by `data: [DONE]`. The first chunk carries the role, then the translation comes as it is done, batch by batch of
sentences (not token by token): a short text arrives in one chunk, a long one in several. If the translation fails
after the stream has started, the last event is an error object in OpenAI's shape (`{"error": {...}}`) and there is
no `[DONE]`.

### Text and layout

The text is translated sentence by sentence and the layout is kept: line breaks, blank lines between paragraphs,
indentation, list markers (`-`, `*`, `•`, `1.`, `a)`), Markdown headings (`#`) and lines without letters (such as `---`
or a table rule) stay where they are. Sentences end at `.`, `!`, `?` or `…` followed by a capital letter, a digit or an
opening quote or bracket; common German and English abbreviations (`z. B.`, `Dr.`, `e.g.`), ordinal numbers (`3. Mai`)
and initials do not end a sentence. A sentence longer than 200 tokens is cut at a semicolon or colon, else at a comma,
else between words near its middle, and each piece is translated on its own. Nothing is truncated: the models read up
to 512 tokens, and no piece comes near that.

A text is at most **100,000 characters** (about 30 pages); a longer one is refused with `400` and the code
`input_too_long`, so split it into several requests. The request body is at most 8 MiB.

### Other endpoints

- `GET /v1/models` lists the models (`{"object": "list", "data": [{"id": "opus-mt-de-en", "object": "model", ...}]}`),
  `GET /v1/models/{id}` shows one.
- `GET /health` answers `{"status": "ok", "models": [...]}` with, for each model, whether it is loaded and on which
  device and with which compute type (precision).

### Errors

Errors have OpenAI's shape: `{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}`.

| Status | `code` | When |
| --- | --- | --- |
| 400 | `null`, `invalid_json`, `input_too_long` | The request is not valid: a field is missing or has the wrong type, there is no user message, a part is not text, the body is not JSON, or the text is longer than 100,000 characters |
| 404 | `model_not_found` | `model` is not one of `GET /v1/models` |
| 413 | `request_too_large` | The body is larger than 8 MiB |
| 429 | `busy` | The queue is full (see [Concurrency](#concurrency)); the `Retry-After` header says when to retry (5 seconds) |
| 500 | `translation_failed` | The model could not be loaded or did not translate; the message says why |

## Concurrency

The gateway translates one request at a time: a translation uses all the CPU threads or the GPU, so running two at
once would not make either faster and would need more memory. Up to `QUEUE_SIZE` further requests (4 by default) wait
for their turn in the order they arrived; a request that finds the queue full is answered at once with `429` and
`Retry-After: 5`, which OpenAI clients and LiteLLM retry. A client that goes away stops its translation after the
current batch.

## Model loading and unloading

A model is loaded by the first request for it, in a worker process of its own, and unloaded when it has had no
request for `IDLE_TIMEOUT` seconds (10 minutes by default). Unloading ends the worker process, which gives all its
memory back to the system, on the GPU too (including the CUDA context), so an idle gateway holds no GPU memory. The
next request loads the model again, which adds the load time to that request (see
[Memory and speed](#memory-and-speed)). `IDLE_TIMEOUT=0` keeps a loaded model until the container stops.

## Devices and precision

With `DEVICE=auto` (the default) the gateway uses the first NVIDIA GPU when the container has one and the CPU
otherwise. It picks the fastest precision (CTranslate2 compute type) the device supports:

| Device | Compute type |
| --- | --- |
| CPU | `int8` (8-bit weights) |
| GPU, compute capability 7.0 and newer | `int8_float16` |
| GPU, compute capability 6.1 to 6.x | `int8` |
| GPU, compute capability 5.0 to 6.0 (Maxwell, first Pascal) | `float32` |

The CTranslate2 release wheels have no GPU code for compute capability 5.x, so the amd64 image builds CTranslate2 from
source with it (see [How it is built](#how-it-is-built)).

## Settings

All settings are environment variables; an unset or empty variable keeps its default.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Address to listen on |
| `PORT` | `8000` | Port to listen on |
| `IDLE_TIMEOUT` | `600` | Seconds without a request after which a loaded model is unloaded; `0` keeps it loaded |
| `THREADS` | `0` | CPU threads of a translation; `0` lets CTranslate2 choose (`OMP_NUM_THREADS` if set, else up to 4) |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `QUEUE_SIZE` | `4` | Requests that may wait while one is translated; `0` refuses every request that would wait |
| `MAX_BATCH_TOKENS` | `1024` | Largest batch of sentences translated at once, in tokens (number of sentences times the longest), at least 200. It bounds the memory of a translation step; lower it on a small shared GPU |

## Memory and speed

**CPU, measured** with the amd64 image on an x86-64 machine with 2 vCPUs (Intel Xeon E3-1225 v5, AVX2) that ran
other jobs at the same time, `int8`, the default settings. Memory is the resident memory of the gateway process and
the model's worker process together:

| State | Memory |
| --- | --- |
| Idle, no model loaded | 29 MiB |
| While the model loads (peak) | 360 MiB |
| Loaded, after a short text | 170 MiB |
| Loaded, after a page | 255 MiB |
| Loaded, after the longest text (100,000 characters) | 320 MiB (peak 375 MiB) |
| After the idle unload (the gateway keeps the tokenizers) | 47 MiB |

The memory of a translation is bounded by `MAX_BATCH_TOKENS`, not by the length of the text: the longest text needs
about 150 MiB more than a short one. CTranslate2 keeps the memory of its largest batch until the model unloads.

| Request | Time |
| --- | --- |
| A short sentence (32 characters) that loads the model | 0.8-1.5 s |
| A short sentence, model loaded | 0.1-0.6 s |
| Three short paragraphs (367 characters, 74 tokens) | 0.7-1.2 s |
| A page (2,212 characters, 444 tokens) | 3-4 s |
| The longest text accepted (100,000 characters, 20,054 tokens) | 115-120 s |

That is about 160-170 English tokens a second on 2 shared vCPUs; more cores make it faster (`THREADS`).

**GPU, derived** (no GPU was available to measure; the figures add up the parts, check them with `nvidia-smi` on the
GPU). A GPU of compute capability 5.x runs `float32`:

| Part | GPU memory |
| --- | --- |
| Model weights (`float32`) | 300 MB |
| CUDA context and cuBLAS | 150-300 MB, depends on the GPU and the driver |
| Largest batch (`MAX_BATCH_TOKENS=1024`, beam size 4) | 150-350 MB, the CPU measurement above is about 150 MB |
| **Total while loaded** | **about 0.6-1.0 GB**; 0 after the idle unload |

On a 2 GB GPU shared with other services, `MAX_BATCH_TOKENS=512` lowers the batch part by about half and makes long
texts somewhat slower. With `int8` (compute capability 6.1 and newer) the weights take about 80 MB, with
`int8_float16` (7.0 and newer) the batch about half. The worker process also needs more CPU memory on a GPU than on
the CPU (the CUDA libraries), which was not measured.

## Adding a language pair

The models are listed in [`models.toml`](models.toml). To add an OPUS-MT model, add a `[[model]]` table with its
Hugging Face repository, the full commit of a revision with the weights in safetensors format (`model.safetensors`;
many OPUS-MT repositories have one from Hugging Face's conversion bot as an open pull request) and the SHA-256 of its
files, and rebuild the image: the build downloads, checks and converts it, and the gateway serves it under its `id`.
No code changes are needed. Each model gets its own worker process, loaded on demand and unloaded when idle, and all
models share the one translation at a time.

## Image tags

Images are published to `ghcr.io/drmeosch/translation-gateway` by every push to `main`:

| Tag | Content |
| --- | --- |
| `<short commit SHA>` | The build of that commit for `linux/amd64` and `linux/arm64` |
| `<short commit SHA>-amd64`, `<short commit SHA>-arm64` | The build of that commit for one platform |

Each run prints the exact references, `ghcr.io/drmeosch/translation-gateway:<tag>@sha256:<digest>`, in its summary.
For a deployment, use such a reference with its digest: it always names the same image, even if a tag is pushed again.

## Build locally

```sh
docker build --target runtime -t translation-gateway .
```

On amd64 the build compiles CTranslate2 with its CUDA kernels, which takes a long time (two hours or more on 4 cores)
but needs no GPU; `--build-arg BUILD_JOBS=<n>` limits the parallel compile jobs, each of which needs a few GB of
memory. `--build-arg CUDA_ARCHITECTURES=<list>` (for example `50-real`, Maxwell, compute capability 5.x) compiles for
the listed GPU generations only, which is much faster; an image built so translates on a GPU only for those
generations (on any other GPU every translation fails with "no kernel image is available"). It is meant for local
builds and tests only and must not be published; the published images always use the full list in
`docker/build-ctranslate2.sh`. On arm64 the build uses the CTranslate2 release wheel and takes a few minutes.

Run the unit tests (in the image, with the real model) and the linter, then the smoke test (needs only Docker):

```sh
docker build --target test .
tests/smoke-test.sh translation-gateway
```

The smoke test starts the image read-only on an internal Docker network, translates a German text of three
paragraphs and checks that the English is not empty and keeps the paragraphs, that the streamed translation is the
same, that errors are answered, and that the model is unloaded when idle and loaded again by the next request. It
prints the times and the memory of the container. `SMOKE_MEASURE=1` also times a page and a text of 100,000
characters. `SMOKE_NAME=<prefix>` sets the prefix of the container and network names the test creates (default
`translation-gateway-smoke`); set it to avoid name clashes on a shared Docker host.

The unit tests also run outside the image, with a stand-in for CTranslate2:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-test.txt
.venv/bin/python -m pytest && .venv/bin/ruff check . && .venv/bin/ruff format --check .
```

## How it is built

- [`Dockerfile`](Dockerfile): the base images are pinned by digest; CTranslate2 and oneDNN are fetched by release tag
  and checked against the expected commits; the Python packages are pinned with their hashes (`requirements*.txt`,
  compiled from `requirements*.in`); the model files are pinned by revision and SHA-256.
- [`docker/build-ctranslate2.sh`](docker/build-ctranslate2.sh): CTranslate2 for amd64, with oneDNN for the CPU
  (instead of Intel MKL, on any x86-64 CPU) and CUDA kernels for compute capability 5.0 to 12.0, as a library and a
  Python wheel.
- [`docker/patches`](docker/patches): changes to the CTranslate2 source, each explained at its top. One lets the AWQ
  (4-bit weights) dequantize kernel compile for compute capability 5.x, like CTranslate2's other AWQ kernels; OPUS-MT
  models do not use AWQ.
- [`docker/convert-models.py`](docker/convert-models.py): downloads and checks the models of `models.toml` and converts
  them for CTranslate2 (float32 weights, quantized when loaded). It reads the weights in safetensors format only,
  never pickled weights (`pytorch_model.bin`), which can run code when loaded. torch and transformers are used in
  this build stage only and are not in the image.
- [`.github/workflows/image.yml`](.github/workflows/image.yml): builds both platforms natively on GitHub-hosted runners,
  runs the unit tests and the smoke test on each, checks that the amd64 image finds its CUDA libraries, and on `main`
  publishes the tested images.

## Licence

The files of this repository are under the [MIT licence](LICENSE). The image bundles third-party software and model
weights under their own licences, listed in [THIRD-PARTY.md](THIRD-PARTY.md). Security issues: see
[SECURITY.md](SECURITY.md).
