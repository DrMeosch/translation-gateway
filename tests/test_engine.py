import asyncio
import os

import pytest

from translation_gateway.engine import Engine, TranslationFailed, Worker

from .conftest import WordTokenizer

pytestmark = pytest.mark.anyio

MODEL = "opus-mt-de-en"


def make_engine(settings, models, **changes):
    return Engine(settings.__class__(**{**settings.__dict__, **changes}), models, tokenizer=WordTokenizer)


async def translate(engine, text):
    job = engine.job(MODEL, text)
    parts = [part async for part in engine.translate(MODEL, job)]
    return "".join(parts), job


def loads(log):
    return [line for line in log.read_text().splitlines() if line.startswith("load ")] if log.exists() else []


async def eventually(condition, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the condition did not become true")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_the_model_is_loaded_by_the_first_request(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models)
    try:
        assert engine.status() == [{"id": MODEL, "loaded": False, "device": None, "compute_type": None}]
        assert loads(fake_ctranslate2) == []
        text, job = await translate(engine, "Guten Morgen.\n\nWie geht es dir?")
        assert text == "GUTEN MORGEN.\n\nWIE GEHT ES DIR?"
        assert (job.prompt_tokens, job.completion_tokens) == (8, 6)
        assert engine.status() == [{"id": MODEL, "loaded": True, "device": "cpu", "compute_type": "int8"}]
        await translate(engine, "Noch einmal.")
        assert len(loads(fake_ctranslate2)) == 1
    finally:
        await engine.close()
    assert engine.status()[0]["loaded"] is False


async def test_the_parts_come_batch_by_batch(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models, max_batch_tokens=200, max_batch_size=1)
    try:
        job = engine.job(MODEL, "  Eins. Zwei. Drei.")
        parts = [part async for part in engine.translate(MODEL, job)]
        assert parts == ["  ", "EINS. ", "ZWEI. ", "DREI."]
    finally:
        await engine.close()


async def test_an_idle_model_is_unloaded_and_its_process_ends(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models, idle_timeout=1)
    try:
        await translate(engine, "Eins.")
        process = engine.workers[MODEL].process
        assert process is not None and alive(process.pid)
        await asyncio.sleep(0.5)
        await translate(engine, "Zwei.")  # within the timeout: the timer starts again
        await asyncio.sleep(0.5)
        assert engine.workers[MODEL].loaded
        await eventually(lambda: process.returncode is not None)
        assert engine.status()[0] == {"id": MODEL, "loaded": False, "device": None, "compute_type": None}
        # The process, and with it all the memory of the model, is gone.
        assert process.returncode == 0
        assert not alive(process.pid)
        assert engine.idle_tasks == {}
        # The next request loads the model again.
        text, _ = await translate(engine, "Drei.")
        assert text == "DREI."
        assert len(loads(fake_ctranslate2)) == 2
    finally:
        await engine.close()


async def test_text_without_words_does_not_load_the_model(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models)
    try:
        text, job = await translate(engine, " \n---\n")
        assert (text, job.prompt_tokens, job.completion_tokens) == (" \n---\n", 0, 0)
        assert not engine.workers[MODEL].loaded
    finally:
        await engine.close()


async def test_a_model_that_does_not_load(fake_ctranslate2, settings, models, monkeypatch):
    engine = make_engine(settings, models)
    try:
        monkeypatch.setenv("FAKE_CT2_LOAD_ERROR", "out of memory")
        with pytest.raises(TranslationFailed, match="did not load: RuntimeError: out of memory"):
            await translate(engine, "Eins.")
        assert not engine.workers[MODEL].loaded
        monkeypatch.delenv("FAKE_CT2_LOAD_ERROR")
        assert (await translate(engine, "Eins."))[0] == "EINS."
    finally:
        await engine.close()


async def test_a_failed_batch_keeps_the_model(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models)
    try:
        await translate(engine, "Eins.")
        pid = engine.workers[MODEL].process.pid
        with pytest.raises(TranslationFailed, match="ValueError: the batch failed"):
            await translate(engine, "Bitte FAIL jetzt.")
        assert engine.workers[MODEL].process.pid == pid
        assert (await translate(engine, "Zwei."))[0] == "ZWEI."
    finally:
        await engine.close()


async def test_a_crashed_worker_is_started_again(fake_ctranslate2, settings, models):
    engine = make_engine(settings, models)
    try:
        await translate(engine, "Eins.")
        with pytest.raises(TranslationFailed, match="exited with status 3"):
            await translate(engine, "Bitte CRASH jetzt.")
        assert not engine.workers[MODEL].loaded
        assert (await translate(engine, "Zwei."))[0] == "ZWEI."
        assert len(loads(fake_ctranslate2)) == 2
    finally:
        await engine.close()


async def test_a_slow_worker_times_out(fake_ctranslate2, settings, models, monkeypatch):
    monkeypatch.setenv("FAKE_CT2_DELAY", "1.5")
    engine = make_engine(settings, models, batch_timeout=0.3)
    try:
        with pytest.raises(TranslationFailed, match="no answer within 0.3 s"):
            await translate(engine, "Eins.")
        assert not engine.workers[MODEL].loaded
    finally:
        await engine.close()


async def test_the_answer_of_a_cancelled_request_is_not_given_to_the_next(
    fake_ctranslate2, settings, models, monkeypatch
):
    monkeypatch.setenv("FAKE_CT2_DELAY", "0.3")
    engine = make_engine(settings, models)
    try:
        await translate(engine, "Eins.")
        task = asyncio.create_task(translate(engine, "Verloren."))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine.workers[MODEL].unread == 1
        assert (await translate(engine, "Zwei."))[0] == "ZWEI."
        assert engine.workers[MODEL].unread == 0
    finally:
        await engine.close()


async def test_a_worker_that_writes_garbage(settings):
    worker = Worker("x", ["sh", "-c", "echo '{\"ready\": true}'; read line; echo nonsense; cat >/dev/null"], settings)
    try:
        with pytest.raises(TranslationFailed, match="the worker wrote b'nonsense"):
            await worker.translate([["a"]], 10)
        assert not worker.loaded
    finally:
        await worker.stop()


async def test_a_worker_that_answers_the_wrong_number(settings):
    worker = Worker("x", ["sh", "-c", "echo '{\"ready\": true}'; read line; echo '{\"output\": []}'; cat"], settings)
    try:
        with pytest.raises(TranslationFailed, match="answered 0 translations for 1"):
            await worker.translate([["a"]], 10)
        assert not worker.loaded
    finally:
        await worker.stop()


async def test_a_worker_that_does_not_end_is_killed(settings, monkeypatch):
    worker = Worker("x", ["sh", "-c", "echo '{\"ready\": true}'; exec sleep 60"], settings)
    await worker._start()
    process = worker.process
    monkeypatch.setattr(asyncio, "wait_for", _expire)
    await worker.stop()
    assert process.returncode is not None


async def _expire(awaitable, timeout):
    awaitable.close()
    raise TimeoutError
