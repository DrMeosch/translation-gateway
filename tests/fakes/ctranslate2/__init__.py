"""A stand-in for CTranslate2 in the tests of the worker process (on PYTHONPATH before the real one).

Its "translation" writes every token in capitals. Environment variables steer it:
  FAKE_CT2_GPUS        number of GPUs it reports (default 0)
  FAKE_CT2_LOAD_ERROR  when set, loading a model fails with this message
  FAKE_CT2_DELAY       seconds every batch takes (default 0)
  FAKE_CT2_LOG         file to which it appends "load <pid> ..." and "batch <pid> <size>" lines
A token "CRASH" ends the process at once, a token "FAIL" makes the batch fail.
"""

import os
import time
from types import SimpleNamespace

__version__ = "0.0-fake"


def _log(line):
    path = os.environ.get("FAKE_CT2_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{line}\n")


def get_cuda_device_count():
    return int(os.environ.get("FAKE_CT2_GPUS", "0"))


def get_supported_compute_types(device, device_index=0):
    return {"cpu": {"int8", "int8_float32", "float32"}, "cuda": {"float32"}}[device]


class Translator:
    def __init__(self, model_path, device="cpu", compute_type="default", inter_threads=1, intra_threads=0):
        error = os.environ.get("FAKE_CT2_LOAD_ERROR")
        if error:
            raise RuntimeError(error)
        if not os.path.isdir(model_path):
            raise RuntimeError(f"Unable to open file 'model.bin' in model '{model_path}'")
        print("a library message on standard output", flush=True)
        _log(f"load {os.getpid()} {device} {compute_type} {intra_threads}")

    def translate_batch(self, batch, beam_size=2, max_batch_size=0, max_decoding_length=256):
        _log(f"batch {os.getpid()} {len(batch)} {beam_size} {max_decoding_length}")
        time.sleep(float(os.environ.get("FAKE_CT2_DELAY", "0")))
        tokens = [t.removeprefix("▁") for sentence in batch for t in sentence]
        if "CRASH" in tokens:
            os._exit(3)
        if "FAIL" in tokens:
            raise ValueError("the batch failed")
        return [
            SimpleNamespace(hypotheses=[[t.upper() for t in sentence if t != "</s>"][:max_decoding_length]])
            for sentence in batch
        ]
