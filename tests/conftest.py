import os

import pytest

from translation_gateway import catalogue
from translation_gateway.config import Settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKES = os.path.join(ROOT, "tests", "fakes")


class WordTokenizer:
    """A tokenizer for the tests: one token per word, marked like SentencePiece marks the start of a word."""

    def __init__(self, model_dir: str = "") -> None:
        self.model_dir = model_dir

    def encode(self, text: str) -> list[str]:
        return ["▁" + word for word in text.split()]

    def decode(self, tokens: list[str]) -> str:
        return " ".join(t.removeprefix("▁") for t in tokens if t != "</s>")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def models():
    return catalogue.load(os.path.join(ROOT, "models.toml"))


@pytest.fixture
def fake_ctranslate2(monkeypatch, tmp_path):
    """The worker processes import the fake CTranslate2 of tests/fakes; returns the file it logs to."""
    log = tmp_path / "ct2.log"
    path = os.pathsep.join([FAKES, ROOT, os.environ.get("PYTHONPATH", "")])
    monkeypatch.setenv("PYTHONPATH", path)
    monkeypatch.setenv("FAKE_CT2_LOG", str(log))
    return log


@pytest.fixture
def settings(tmp_path, models):
    for model in models:
        (tmp_path / "models" / model.id).mkdir(parents=True)
    return Settings(models_dir=str(tmp_path / "models"), idle_timeout=0, load_timeout=20, batch_timeout=20)
