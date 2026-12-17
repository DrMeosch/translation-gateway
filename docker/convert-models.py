"""Download, check and convert the models of models.toml for CTranslate2. Runs at build time (Dockerfile, stage models).

Usage: python convert-models.py <models.toml> <output directory>

Every file of a model is downloaded from its Hugging Face repository at the pinned revision and must match its SHA-256.
The model is then converted with CTranslate2's Transformers converter, unquantized (float32): the gateway chooses the
precision when it loads the model (int8 on a CPU, what the GPU supports on a GPU). Each model ends up in
<output directory>/<id> with the two SentencePiece models and the model card (README.md) when it is listed.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request

# The conversion must not reach the network: everything it reads was downloaded and checked here.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from translation_gateway import catalogue  # noqa: E402

# Files the gateway reads besides the converted model.
COPIED = ("source.spm", "target.spm", "README.md")


def download(url: str, path: str, sha256: str) -> None:
    for attempt in range(1, 4):
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as out:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as e:
            if attempt == 3:
                raise
            print(f"  {url}: {e}; retrying", flush=True)
            time.sleep(5 * attempt)
            continue
        if digest.hexdigest() != sha256:
            raise SystemExit(f"{url}: SHA-256 {digest.hexdigest()}, expected {sha256}")
        return


def convert(model: catalogue.Model, output: str) -> None:
    import ctranslate2

    with tempfile.TemporaryDirectory(prefix=f"{model.id}-") as source:
        for name, sha256 in model.files:
            url = f"https://huggingface.co/{model.repository}/resolve/{model.revision}/{urllib.parse.quote(name)}"
            print(f"{model.id}: {name}", flush=True)
            download(url, os.path.join(source, name), sha256)
        names = dict(model.files)
        converter = ctranslate2.converters.TransformersConverter(
            source, copy_files=[name for name in COPIED if name in names]
        )
        target = os.path.join(output, model.id)
        converter.convert(target, quantization=None)
    for name in ("model.bin", "config.json", "source.spm", "target.spm"):
        if not os.path.isfile(os.path.join(target, name)):
            raise SystemExit(f"{model.id}: the conversion wrote no {name}")
    print(f"{model.id}: converted to {target}: {', '.join(sorted(os.listdir(target)))}", flush=True)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    models_toml, output = sys.argv[1:]
    models = catalogue.load(models_toml)
    shutil.rmtree(output, ignore_errors=True)
    os.makedirs(output)
    for model in models:
        convert(model, output)


if __name__ == "__main__":
    main()
