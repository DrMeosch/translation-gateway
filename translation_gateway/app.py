"""The OpenAI-compatible HTTP API."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .catalogue import Model
from .config import Settings
from .engine import Engine, TranslationFailed
from .translate import Job

log = logging.getLogger("translation_gateway.app")


class ApiError(Exception):
    """An error answered in OpenAI's shape."""

    def __init__(
        self,
        status: int,
        message: str,
        kind: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.kind = kind
        self.code = code
        self.param = param
        self.headers = headers

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}

    def response(self) -> JSONResponse:
        return JSONResponse(self.body(), status_code=self.status, headers=self.headers)


class Gate:
    """One translation at a time. Up to `queue_size` requests wait their turn in order of arrival; a request that
    finds the queue full is refused at once."""

    def __init__(self, queue_size: int) -> None:
        self.queue_size = queue_size
        self.lock = asyncio.Lock()
        self.waiting = 0

    @contextlib.asynccontextmanager
    async def turn(self, retry_after: int) -> AsyncIterator[None]:
        if self.lock.locked() and self.waiting >= self.queue_size:
            raise ApiError(
                429,
                "busy translating other requests; retry later",
                "rate_limit_error",
                "busy",
                headers={"Retry-After": str(retry_after)},
            )
        self.waiting += 1
        try:
            await self.lock.acquire()
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self.lock.release()


async def read_json(request: Request, limit: int) -> Any:
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > limit:
        raise ApiError(413, f"the request body is larger than {limit} bytes", code="request_too_large")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise ApiError(413, f"the request body is larger than {limit} bytes", code="request_too_large")
    try:
        return json.loads(body)
    except ValueError as e:
        raise ApiError(400, f"the request body is not valid JSON: {e}", code="invalid_json") from None


def text_to_translate(messages: Any) -> str:
    """The text of the last user message."""
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "`messages` must be a non-empty array", param="messages")
    for message in reversed(messages):
        if not isinstance(message, dict):
            raise ApiError(400, "every message must be an object", param="messages")
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for part in content:
                if not (isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)):
                    raise ApiError(400, "only text content can be translated", param="messages")
                texts.append(part["text"])
            return "\n".join(texts)
        raise ApiError(
            400, "the content of the user message must be a string or an array of text parts", param="messages"
        )
    raise ApiError(400, "there is no user message to translate", param="messages")


def create_app(settings: Settings, models: Sequence[Model], engine: Engine | None = None) -> Starlette:
    engine = engine or Engine(settings, models)
    gate = Gate(settings.queue_size)
    created = int(time.time())

    def model_object(model: Model) -> dict[str, Any]:
        return {"id": model.id, "object": "model", "created": created, "owned_by": "translation-gateway"}

    def find_model(name: Any) -> Model:
        if not isinstance(name, str) or not name:
            raise ApiError(400, "`model` must name one of the models of GET /v1/models", param="model")
        model = engine.models.get(name)
        if model is None:
            raise ApiError(404, f"The model `{name}` does not exist", param="model", code="model_not_found")
        return model

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok", "models": engine.status()})

    async def list_models(_: Request) -> Response:
        return JSONResponse({"object": "list", "data": [model_object(m) for m in engine.models.values()]})

    async def get_model(request: Request) -> Response:
        return JSONResponse(model_object(find_model(request.path_params["model"])))

    async def chat_completions(request: Request) -> Response:
        body = await read_json(request, settings.max_body_bytes)
        if not isinstance(body, dict):
            raise ApiError(400, "the request body must be a JSON object")
        model = find_model(body.get("model"))
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise ApiError(400, "`stream` must be true or false", param="stream")
        options = body.get("stream_options")
        include_usage = isinstance(options, dict) and options.get("include_usage") is True
        text = text_to_translate(body.get("messages"))
        if len(text) > settings.max_input_chars:
            raise ApiError(
                400,
                f"the text to translate has {len(text)} characters, more than the {settings.max_input_chars} "
                "accepted; split it into several requests",
                param="messages",
                code="input_too_long",
            )
        reply = Reply(model.id, len(text))

        # The turn is held from here until the reply has been sent (or the client went away), so the text is split
        # and tokenized only when the request is not refused, and one request at a time.
        turn = contextlib.AsyncExitStack()
        await turn.enter_async_context(gate.turn(settings.retry_after))
        try:
            job = await asyncio.to_thread(engine.job, model.id, text)
        except BaseException:
            await turn.aclose()
            raise
        if stream:
            return TurnStreamingResponse(
                reply.stream(engine.translate(model.id, job), job, include_usage),
                turn,
                media_type=SSE,
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        async with turn:
            pieces = engine.translate(model.id, job)
            text = ""
            try:
                async for piece in pieces:
                    text += piece
                    if await request.is_disconnected():
                        log.info("%s: the client went away; translation stopped", model.id)
                        break
                else:
                    reply.log(job)
            except TranslationFailed as e:
                log.error("%s", e)
                raise ApiError(500, str(e), "server_error", "translation_failed") from None
            finally:
                await pieces.aclose()  # type: ignore[attr-defined]
        return JSONResponse(reply.completion(text, job))

    async def api_error(_: Request, exc: Exception) -> Response:
        assert isinstance(exc, ApiError)
        return exc.response()

    async def http_error(_: Request, exc: Exception) -> Response:
        assert isinstance(exc, HTTPException)
        kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return ApiError(exc.status_code, str(exc.detail), kind, headers=exc.headers).response()

    async def internal_error(_: Request, exc: Exception) -> Response:
        # Starlette raises the exception again after this answer, so the server logs it.
        return ApiError(
            500, f"internal error: {type(exc).__name__}: {exc}", "server_error", "internal_error"
        ).response()

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await engine.close()

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/models/{model:path}", get_model, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ],
        exception_handlers={ApiError: api_error, HTTPException: http_error, Exception: internal_error},
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.gate = gate
    return app


SSE = "text/event-stream"


class TurnStreamingResponse(StreamingResponse):
    """A stream that holds the request's turn (Gate) until it has been sent or the client went away, also when the
    client goes away before the stream starts."""

    def __init__(self, content: AsyncIterator[str], turn: contextlib.AsyncExitStack, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self.content = content
        self.turn = turn

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self.content.aclose()  # type: ignore[attr-defined]
            finally:
                await self.turn.aclose()


class Reply:
    """The answer to one chat completion request, whole or streamed as server-sent events."""

    def __init__(self, model_id: str, characters: int) -> None:
        self.model_id = model_id
        self.characters = characters
        self.id = f"chatcmpl-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.start = time.monotonic()

    def log(self, job: Job) -> None:
        log.info(
            "%s: %d characters, %d segments, %d + %d tokens in %.2f s",
            self.model_id,
            self.characters,
            len(job.segments),
            job.prompt_tokens,
            job.completion_tokens,
            time.monotonic() - self.start,
        )

    @staticmethod
    def usage(job: Job) -> dict[str, int]:
        return {
            "prompt_tokens": job.prompt_tokens,
            "completion_tokens": job.completion_tokens,
            "total_tokens": job.prompt_tokens + job.completion_tokens,
        }

    def completion(self, text: str, job: Job) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text, "refusal": None},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": self.usage(job),
        }

    def chunk(self, choices: list[dict[str, Any]], **extra: Any) -> str:
        data = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": choices,
            **extra,
        }
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    def delta(self, delta: dict[str, Any], finish_reason: str | None = None) -> str:
        return self.chunk([{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}])

    async def stream(self, pieces: AsyncIterator[str], job: Job, include_usage: bool) -> AsyncIterator[str]:
        """The translation as server-sent events, sent as it grows. A failure after the start is sent as an error
        event in OpenAI's shape, without the final [DONE]."""
        yield self.delta({"role": "assistant", "content": ""})
        try:
            async for piece in pieces:
                if piece:
                    yield self.delta({"content": piece})
        except TranslationFailed as e:
            log.error("%s", e)
            body = ApiError(500, str(e), "server_error", "translation_failed").body()
            yield f"data: {json.dumps(body, ensure_ascii=False)}\n\n"
            return
        finally:
            await pieces.aclose()  # type: ignore[attr-defined]
        self.log(job)
        yield self.delta({}, "stop")
        if include_usage:
            yield self.chunk([], usage=self.usage(job))
        yield "data: [DONE]\n\n"
