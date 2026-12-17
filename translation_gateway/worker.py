"""The worker process: holds one CTranslate2 model and translates batches of tokens for the gateway.

    python -m translation_gateway.worker --model <dir> --device auto|cpu|cuda --threads <n> --beam-size <n>

The gateway starts one worker per model on the first request and ends it after the idle timeout, so all the memory
of the model, on the CPU and on the GPU, is given back when the process exits. They talk in JSON lines: the worker
first writes {"ready": true, "device": ..., "compute_type": ...} (or {"error": ...} when the model does not load),
then answers every request {"batch": [[token, ...], ...], "max_decoding_length": n} with
{"output": [[token, ...], ...]} or {"error": ...}. It exits when its input ends.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Iterable
from typing import Any, TextIO

log = logging.getLogger("translation_gateway.worker")

# Precisions tried in this order; the first one the device supports is used. CPU: 8-bit weights. GPU: 8-bit weights
# with 16-bit activations where the GPU has the instructions for both, else 16 bits, else 8-bit weights alone, else
# 32 bits (compute capability below 6.1, Maxwell for example).
COMPUTE_TYPES = {
    "cpu": ("int8", "int8_float32", "float32"),
    "cuda": ("int8_float16", "float16", "int8", "int8_float32", "float32"),
}


def choose_device(device: str, ctranslate2: Any) -> str:
    if device == "auto":
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    return device


def choose_compute_type(device: str, ctranslate2: Any) -> str:
    supported = ctranslate2.get_supported_compute_types(device)
    for compute_type in COMPUTE_TYPES[device]:
        if compute_type in supported:
            return compute_type
    raise RuntimeError(f"no supported compute type on {device}: {sorted(supported)}")


def load(model: str, device: str, threads: int, ctranslate2: Any = None) -> tuple[Any, str, str]:
    """The translator of the model in directory `model`, its device and its compute type."""
    if ctranslate2 is None:
        import ctranslate2
    device = choose_device(device, ctranslate2)
    compute_type = choose_compute_type(device, ctranslate2)
    translator = ctranslate2.Translator(
        model, device=device, compute_type=compute_type, inter_threads=1, intra_threads=threads
    )
    return translator, device, compute_type


def serve(requests: Iterable[str], out: TextIO, translator: Any, beam_size: int) -> None:
    """Answers every request line of `requests` on `out` until the input ends."""
    for line in requests:
        try:
            request = json.loads(line)
            results = translator.translate_batch(
                request["batch"],
                beam_size=beam_size,
                max_batch_size=0,
                max_decoding_length=request["max_decoding_length"],
            )
            answer: dict[str, Any] = {"output": [result.hypotheses[0] for result in results]}
        except Exception as e:  # the gateway reports it; the worker keeps serving
            log.exception("translation failed")
            answer = {"error": f"{type(e).__name__}: {e}"}
        send(out, answer)


def send(out: TextIO, message: dict[str, Any]) -> None:
    # ASCII JSON (non-ASCII characters escaped), so the lines do not depend on an encoding.
    out.write(json.dumps(message) + "\n")
    out.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m translation_gateway.worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--beam-size", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # The answers go to the original standard output; whatever a library prints goes to standard error.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="ascii")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    name = os.path.basename(os.path.normpath(args.model))
    start = time.monotonic()
    try:
        translator, device, compute_type = load(args.model, args.device, args.threads)
    except Exception as e:
        log.exception("%s: the model did not load", name)
        send(out, {"error": f"{type(e).__name__}: {e}"})
        return 1
    log.info("%s: loaded on %s (%s) in %.1f s", name, device, compute_type, time.monotonic() - start)
    send(out, {"ready": True, "device": device, "compute_type": compute_type})
    serve(sys.stdin, out, translator, args.beam_size)
    log.info("%s: unloaded", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
