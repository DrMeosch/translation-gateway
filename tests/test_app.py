import asyncio
import json
import socket

import httpx
import pytest
import uvicorn

from translation_gateway.app import ApiError, Gate, create_app, text_to_translate
from translation_gateway.engine import Engine

from .conftest import WordTokenizer

pytestmark = pytest.mark.anyio

MODEL = "opus-mt-de-en"
TEXT = "Guten Morgen. Wie geht es dir?\n\nDas ist ein zweiter Absatz."
ENGLISH = "GUTEN MORGEN. WIE GEHT ES DIR?\n\nDAS IST EIN ZWEITER ABSATZ."


@pytest.fixture
async def make_client(anyio_backend, fake_ctranslate2, settings, models):
    """Makes clients of the app (with worker processes of the fake CTranslate2); the settings can be changed."""
    made = []

    def make(**changes):
        s = settings.__class__(**{**settings.__dict__, **changes})
        app = create_app(s, models, Engine(s, models, tokenizer=WordTokenizer))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=30)
        client.app = app
        made.append(client)
        return client

    yield make
    for client in made:
        await client.aclose()
        await client.app.state.engine.close()


@pytest.fixture
async def client(make_client):
    return make_client()


def chat(text=TEXT, **extra):
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], **extra}


def events(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("\n\n")
    blocks = [block for block in response.text.split("\n\n") if block]
    assert all(block.startswith("data: ") for block in blocks)
    return [block.removeprefix("data: ") for block in blocks]


def error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"message", "type", "param", "code"}
    assert body["error"]["code"] == code
    return body["error"]


async def test_health_shows_the_models_and_whether_they_are_loaded(client):
    response = await client.get("/health")
    assert response.json() == {
        "status": "ok",
        "models": [{"id": MODEL, "loaded": False, "device": None, "compute_type": None}],
    }
    await client.post("/v1/chat/completions", json=chat())
    assert (await client.get("/health")).json()["models"][0] == {
        "id": MODEL,
        "loaded": True,
        "device": "cpu",
        "compute_type": "int8",
    }


async def test_the_models_are_listed(client):
    response = await client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == [MODEL]
    assert set(body["data"][0]) == {"id", "object", "created", "owned_by"}
    response = await client.get(f"/v1/models/{MODEL}")
    assert response.json() == body["data"][0]
    error(await client.get("/v1/models/opus-mt-xx-yy"), 404, "model_not_found")


async def test_a_translation(client):
    response = await client.post("/v1/chat/completions", json=chat(temperature=0.2, top_p=0.5, max_tokens=3, n=2))
    assert response.status_code == 200
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert body["model"] == MODEL
    assert isinstance(body["created"], int)
    # The sampling fields are ignored: one whole translation.
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": ENGLISH, "refusal": None},
            "logprobs": None,
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {"prompt_tokens": 14, "completion_tokens": 11, "total_tokens": 25}


async def test_the_last_user_message_is_translated(client):
    messages = [
        {"role": "system", "content": "Translate."},
        {"role": "user", "content": "Erste Nachricht."},
        {"role": "assistant", "content": "First message."},
        {"role": "user", "content": [{"type": "text", "text": "Zweite"}, {"type": "text", "text": "Nachricht."}]},
    ]
    response = await client.post("/v1/chat/completions", json={"model": MODEL, "messages": messages})
    assert response.json()["choices"][0]["message"]["content"] == "ZWEITE\nNACHRICHT."


async def test_a_streamed_translation(client):
    whole = (await client.post("/v1/chat/completions", json=chat())).json()
    response = await client.post("/v1/chat/completions", json=chat(stream=True))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    data = events(response)
    assert data[-1] == "[DONE]"
    chunks = [json.loads(d) for d in data[:-1]]
    assert all(c["object"] == "chat.completion.chunk" and c["model"] == MODEL for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[-1]["choices"] == [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": "stop"}]
    assert "usage" not in chunks[-1]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == whole["choices"][0]["message"]["content"]


async def test_a_streamed_translation_with_usage(client):
    response = await client.post("/v1/chat/completions", json=chat(stream=True, stream_options={"include_usage": True}))
    data = events(response)
    usage = json.loads(data[-2])
    assert usage["choices"] == []
    assert usage["usage"] == {"prompt_tokens": 14, "completion_tokens": 11, "total_tokens": 25}
    assert json.loads(data[-3])["choices"][0]["finish_reason"] == "stop"


async def test_a_long_text_is_streamed_part_by_part(make_client):
    client = make_client(max_batch_tokens=200, max_batch_size=1)
    words = ["Eins", "Zwei", "Drei", "Vier", "Fünf"]
    text = " ".join(f"{w}." for w in words)
    data = events(await client.post("/v1/chat/completions", json=chat(text, stream=True)))
    contents = [json.loads(d)["choices"][0]["delta"].get("content") for d in data[1:-2]]
    assert contents == [f"{w.upper()}. " for w in words[:4]] + ["FÜNF."]


@pytest.mark.parametrize("stream", [False, True])
async def test_text_without_words_is_answered_without_the_model(client, stream):
    response = await client.post("/v1/chat/completions", json=chat(" \n---\n", stream=stream))
    assert response.status_code == 200
    if stream:
        contents = [json.loads(d)["choices"][0]["delta"].get("content") for d in events(response)[:-1]]
        assert "".join(c or "" for c in contents) == " \n---\n"
    else:
        assert response.json()["choices"][0]["message"]["content"] == " \n---\n"
        assert response.json()["usage"]["total_tokens"] == 0
    assert (await client.get("/health")).json()["models"][0]["loaded"] is False


@pytest.mark.parametrize(
    ("body", "status", "code", "param"),
    [
        ([1, 2], 400, None, None),
        ({"messages": [{"role": "user", "content": "x"}]}, 400, None, "model"),
        (chat(model="gpt-4o"), 404, "model_not_found", "model"),
        (chat(stream="yes"), 400, None, "stream"),
        ({"model": MODEL}, 400, None, "messages"),
        ({"model": MODEL, "messages": []}, 400, None, "messages"),
        ({"model": MODEL, "messages": [{"role": "system", "content": "x"}]}, 400, None, "messages"),
        ({"model": MODEL, "messages": ["x"]}, 400, None, "messages"),
        ({"model": MODEL, "messages": [{"role": "user", "content": 3}]}, 400, None, "messages"),
        (
            {"model": MODEL, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
            400,
            None,
            "messages",
        ),
    ],
)
async def test_invalid_requests(client, body, status, code, param):
    response = await client.post("/v1/chat/completions", json=body)
    assert error(response, status, code)["param"] == param


async def test_invalid_json(client):
    response = await client.post("/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"})
    assert error(response, 400, "invalid_json")["type"] == "invalid_request_error"


async def test_a_text_longer_than_the_limit_is_refused(make_client):
    client = make_client(max_input_chars=50)
    assert (await client.post("/v1/chat/completions", json=chat("a" * 50))).status_code == 200
    message = error(await client.post("/v1/chat/completions", json=chat("a" * 51)), 400, "input_too_long")["message"]
    assert "51 characters, more than the 50 accepted" in message


async def test_a_body_larger_than_the_limit_is_refused(make_client):
    client = make_client(max_body_bytes=1000)
    error(await client.post("/v1/chat/completions", json=chat("a" * 1000)), 413, "request_too_large")

    async def chunks():  # without a Content-Length
        for _ in range(20):
            yield b"x" * 100

    error(await client.post("/v1/chat/completions", content=chunks()), 413, "request_too_large")


async def test_unknown_routes_and_methods_answer_in_the_openai_shape(client):
    assert error(await client.get("/v1/nothing"), 404, None)["type"] == "invalid_request_error"
    response = await client.get("/v1/chat/completions")
    assert error(response, 405, None)["message"] == "Method Not Allowed"
    assert response.headers["allow"] == "POST"


async def test_a_failed_translation(client):
    response = await client.post("/v1/chat/completions", json=chat("Bitte FAIL jetzt."))
    body = error(response, 500, "translation_failed")
    assert body["type"] == "server_error"
    assert "ValueError: the batch failed" in body["message"]
    # The model stays loaded and translates the next request.
    assert (await client.post("/v1/chat/completions", json=chat())).json()["choices"][0]["message"]["content"] == (
        ENGLISH
    )


async def test_a_failed_streamed_translation_ends_with_an_error_event(client):
    response = await client.post("/v1/chat/completions", json=chat("Gut. Bitte FAIL jetzt.", stream=True))
    assert response.status_code == 200
    data = events(response)
    assert "[DONE]" not in data
    last = json.loads(data[-1])
    assert last["error"]["code"] == "translation_failed"
    assert last["error"]["type"] == "server_error"


async def test_a_model_that_does_not_load(client, monkeypatch):
    monkeypatch.setenv("FAKE_CT2_LOAD_ERROR", "CUDA failed with error out of memory")
    message = error(await client.post("/v1/chat/completions", json=chat()), 500, "translation_failed")["message"]
    assert "did not load: RuntimeError: CUDA failed with error out of memory" in message


async def test_requests_wait_in_a_queue_then_are_refused(make_client, monkeypatch):
    monkeypatch.setenv("FAKE_CT2_DELAY", "0.3")
    client = make_client(queue_size=2, retry_after=7)
    gate = client.app.state.gate
    first = asyncio.create_task(client.post("/v1/chat/completions", json=chat("Eins.")))
    while not gate.lock.locked():
        await asyncio.sleep(0.01)
    waiting = [asyncio.create_task(client.post("/v1/chat/completions", json=chat(t))) for t in ("Zwei.", "Drei.")]
    while gate.waiting < 2:
        await asyncio.sleep(0.01)
    refused = await client.post("/v1/chat/completions", json=chat("Vier."))
    assert error(refused, 429, "busy")["type"] == "rate_limit_error"
    assert refused.headers["retry-after"] == "7"
    answers = [(await t).json()["choices"][0]["message"]["content"] for t in [first, *waiting]]
    assert answers == ["EINS.", "ZWEI.", "DREI."]
    assert not gate.lock.locked() and gate.waiting == 0
    assert (await client.post("/v1/chat/completions", json=chat("Fünf."))).status_code == 200


async def test_the_gate_lets_requests_in_in_order():
    gate = Gate(queue_size=3)
    order = []

    async def request(name):
        async with gate.turn(retry_after=1):
            order.append(name)
            await asyncio.sleep(0.01)

    tasks = []
    for name in "abcd":
        tasks.append(asyncio.create_task(request(name)))
        await asyncio.sleep(0)
    await asyncio.gather(*tasks)
    assert order == list("abcd")


async def test_a_queue_of_zero_refuses_every_request_while_one_runs():
    gate = Gate(queue_size=0)
    async with gate.turn(retry_after=1):
        with pytest.raises(ApiError) as refused:
            async with gate.turn(retry_after=1):
                pass
        assert refused.value.status == 429
    async with gate.turn(retry_after=1):
        pass


@pytest.fixture
async def live_client(anyio_backend, fake_ctranslate2, settings, models):
    """A client of the app served by uvicorn on a local port, for what needs a real connection."""
    s = settings.__class__(**{**settings.__dict__, "max_batch_tokens": 200, "max_batch_size": 1})
    app = create_app(s, models, Engine(s, models, tokenizer=WordTokenizer))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    port = sock.getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        client.app = app
        yield client
    server.should_exit = True
    await task
    sock.close()


async def test_a_streamed_request_whose_client_goes_away_gives_back_its_turn(
    live_client, monkeypatch, fake_ctranslate2
):
    monkeypatch.setenv("FAKE_CT2_DELAY", "0.2")
    gate = live_client.app.state.gate
    text = " ".join(["Ein Satz."] * 20)
    async with live_client.stream("POST", "/v1/chat/completions", json=chat(text, stream=True)) as response:
        async for line in response.aiter_lines():
            if '"content": "EIN SATZ. "' in line:
                break
    await eventually(lambda: not gate.lock.locked())
    # The translation stopped: not all 20 sentences were translated.
    assert len([line for line in fake_ctranslate2.read_text().splitlines() if line.startswith("batch")]) < 10
    response = await live_client.post("/v1/chat/completions", json=chat("Eins."))
    assert response.json()["choices"][0]["message"]["content"] == "EINS."


async def test_a_request_whose_client_goes_away_stops_between_batches(live_client, monkeypatch, fake_ctranslate2):
    monkeypatch.setenv("FAKE_CT2_DELAY", "0.2")
    gate = live_client.app.state.gate
    request = asyncio.create_task(live_client.post("/v1/chat/completions", json=chat(" ".join(["Ein Satz."] * 20))))
    await eventually(lambda: fake_ctranslate2.exists() and "batch" in fake_ctranslate2.read_text())
    request.cancel()
    await eventually(lambda: not gate.lock.locked())
    assert len([line for line in fake_ctranslate2.read_text().splitlines() if line.startswith("batch")]) < 10


async def eventually(condition, timeout=10.0):
    for _ in range(int(timeout / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the condition did not become true")


def test_text_to_translate_joins_the_text_parts():
    assert text_to_translate([{"role": "user", "content": [{"type": "text", "text": "a"}]}]) == "a"
    assert text_to_translate([{"role": "user", "content": ""}]) == ""
