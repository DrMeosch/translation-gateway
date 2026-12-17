import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from translation_gateway import worker


def fake(gpus=0, supported=None):
    supported = supported or {"cpu": {"int8", "int8_float32", "float32"}, "cuda": {"float32"}}
    return SimpleNamespace(
        get_cuda_device_count=lambda: gpus,
        get_supported_compute_types=lambda device: supported[device],
    )


@pytest.mark.parametrize(("device", "gpus", "chosen"), [("auto", 0, "cpu"), ("auto", 1, "cuda"), ("cpu", 1, "cpu")])
def test_choose_device(device, gpus, chosen):
    assert worker.choose_device(device, fake(gpus)) == chosen


@pytest.mark.parametrize(
    ("device", "supported", "chosen"),
    [
        ("cpu", {"int8", "int8_float32", "float32", "int16"}, "int8"),
        ("cpu", {"float32"}, "float32"),
        # Compute capability 5.0 (Maxwell): 32 bits only.
        ("cuda", {"float32"}, "float32"),
        # Compute capability 6.1 (Pascal): 8-bit weights, no fast 16-bit.
        ("cuda", {"float32", "int8", "int8_float32"}, "int8"),
        # Compute capability 7.0 and later.
        ("cuda", {"float32", "int8", "int8_float32", "float16", "int8_float16", "bfloat16"}, "int8_float16"),
    ],
)
def test_choose_compute_type(device, supported, chosen):
    assert worker.choose_compute_type(device, fake(supported={device: supported})) == chosen


def test_choose_compute_type_fails_without_a_known_type():
    with pytest.raises(RuntimeError, match="no supported compute type on cuda"):
        worker.choose_compute_type("cuda", fake(supported={"cuda": {"bfloat16"}}))


def test_load_passes_the_choice_to_the_translator():
    made = {}

    def translator(model, **kwargs):
        made.update(model=model, **kwargs)
        return "translator"

    ct2 = fake(gpus=1)
    ct2.Translator = translator
    assert worker.load("/m", "auto", 2, ct2) == ("translator", "cuda", "float32")
    assert made == {
        "model": "/m",
        "device": "cuda",
        "compute_type": "float32",
        "inter_threads": 1,
        "intra_threads": 2,
    }


class Translator:
    def translate_batch(self, batch, beam_size, max_batch_size, max_decoding_length):
        if batch == [["FAIL"]]:
            raise ValueError("broken")
        return [SimpleNamespace(hypotheses=[[t.upper() for t in s][:max_decoding_length]]) for s in batch]


def test_serve_answers_every_line_and_keeps_serving_after_an_error():
    requests = [
        json.dumps({"batch": [["▁ä", "b"], ["c"]], "max_decoding_length": 8}) + "\n",
        json.dumps({"batch": [["FAIL"]], "max_decoding_length": 8}) + "\n",
        "not json\n",
        json.dumps({"batch": [["d", "e", "f"]], "max_decoding_length": 2}) + "\n",
    ]
    out = io.StringIO()
    worker.serve(requests, out, Translator(), beam_size=4)
    lines = out.getvalue().splitlines()
    assert all(line.isascii() for line in lines)
    answers = [json.loads(line) for line in lines]
    assert answers[0] == {"output": [["▁Ä", "B"], ["C"]]}
    assert answers[1] == {"error": "ValueError: broken"}
    assert answers[2]["error"].startswith("JSONDecodeError")
    assert answers[3] == {"output": [["D", "E"]]}


def run_worker(model, *args, stdin="", env=None):
    return subprocess.run(
        [sys.executable, "-m", "translation_gateway.worker", "--model", str(model), *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **(env or {})},
    )


def test_the_worker_process_speaks_json_lines(fake_ctranslate2, tmp_path):
    request = json.dumps({"batch": [["▁hallo", "</s>"]], "max_decoding_length": 20})
    done = run_worker(tmp_path, "--threads", "3", "--beam-size", "2", stdin=request + "\n")
    assert done.returncode == 0, done.stderr
    # What the library prints goes to standard error, not into the answers.
    assert done.stdout.splitlines() == [
        json.dumps({"ready": True, "device": "cpu", "compute_type": "int8"}),
        json.dumps({"output": [["▁HALLO"]]}),
    ]
    assert "a library message on standard output" in done.stderr
    pid = fake_ctranslate2.read_text().split()[1]
    assert fake_ctranslate2.read_text().splitlines() == [f"load {pid} cpu int8 3", f"batch {pid} 1 2 20"]


def test_the_worker_uses_a_gpu_when_there_is_one(fake_ctranslate2, tmp_path):
    done = run_worker(tmp_path, env={"FAKE_CT2_GPUS": "1"})
    assert json.loads(done.stdout.splitlines()[0]) == {"ready": True, "device": "cuda", "compute_type": "float32"}
    done = run_worker(tmp_path, "--device", "cpu", env={"FAKE_CT2_GPUS": "1"})
    assert json.loads(done.stdout.splitlines()[0])["device"] == "cpu"


def test_the_worker_reports_a_model_that_does_not_load(fake_ctranslate2, tmp_path):
    done = run_worker(tmp_path / "missing")
    assert done.returncode == 1
    assert json.loads(done.stdout) == {
        "error": f"RuntimeError: Unable to open file 'model.bin' in model '{tmp_path / 'missing'}'"
    }
