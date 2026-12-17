"""Tests with the real model, in the image (the test stage of the Dockerfile); skipped where it is not installed."""

import json
import os

import pytest

from translation_gateway import catalogue
from translation_gateway.config import Settings
from translation_gateway.engine import Engine
from translation_gateway.translate import SentencePieceTokenizer

SETTINGS = Settings(idle_timeout=0, device="cpu")
MODEL = "opus-mt-de-en"
MODEL_DIR = os.path.join(SETTINGS.models_dir, MODEL)

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(MODEL_DIR, "model.bin")), reason="the model is installed in the image only"
)

GERMAN = (
    "Die Sonne schien über dem kleinen Dorf. Die Kinder spielten im Garten, und ihre Eltern tranken Kaffee.\n"
    "\n"
    "Am Abend zog ein Gewitter auf. Alle gingen ins Haus und schlossen die Fenster."
)


@pytest.fixture
async def engine(anyio_backend):
    engine = Engine(SETTINGS, catalogue.load(SETTINGS.catalogue))
    yield engine
    await engine.close()


async def translate(engine, text):
    job = engine.job(MODEL, text)
    return "".join([part async for part in engine.translate(MODEL, job)]), job


def test_the_conversion_does_not_add_the_end_of_sentence_token():
    # The gateway appends </s> to every segment itself, as the Hugging Face tokenizer of the model does.
    with open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    assert not config.get("add_source_eos", False)
    assert not config.get("add_source_bos", False)


def test_the_source_pieces_are_in_the_vocabulary():
    tokenizer = SentencePieceTokenizer(MODEL_DIR)
    vocabulary_file = next(
        os.path.join(MODEL_DIR, name)
        for name in ("shared_vocabulary.json", "source_vocabulary.json")
        if os.path.exists(os.path.join(MODEL_DIR, name))
    )
    with open(vocabulary_file, encoding="utf-8") as f:
        vocabulary = set(json.load(f))
    pieces = tokenizer.encode(GERMAN)
    assert pieces
    assert set(pieces) <= vocabulary
    assert "</s>" in vocabulary


@pytest.mark.anyio
async def test_a_translation_keeps_the_paragraphs(engine):
    english, job = await translate(engine, GERMAN)
    paragraphs = english.split("\n\n")
    assert len(paragraphs) == 2
    assert all(p.strip() and p.isascii() for p in paragraphs)
    assert job.completion_tokens > 0
    assert engine.status()[0]["compute_type"] == "int8"


@pytest.mark.anyio
async def test_a_sentence_longer_than_a_segment_is_translated_whole(engine):
    # One sentence of about 400 tokens: cut into segments, none of it dropped.
    sentence = ", ".join(["der Hund lief durch den Wald"] * 60) + "."
    english, job = await translate(engine, sentence)
    assert len(job.segments) > 1
    assert english.lower().count("dog") >= 50
