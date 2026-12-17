"""The models: a worker process per loaded model, started on demand and ended when the model has been idle."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from .catalogue import Model
from .config import Settings
from .translate import Job, SentencePieceTokenizer, Tokenizer

log = logging.getLogger("translation_gateway.engine")

# Longest line of the worker protocol, in bytes: a batch of translations is far shorter.
LINE_LIMIT = 64 * 1024 * 1024


class TranslationFailed(Exception):
    """The model could not be loaded or did not translate."""


class Worker:
    """The worker process of one model (translation_gateway.worker). It is started by the first batch and stopped
    by stop(); a batch that fails or times out stops it, so the next one starts a fresh process."""

    def __init__(self, name: str, command: Sequence[str], settings: Settings) -> None:
        self.name = name
        self.command = list(command)
        self.settings = settings
        self.process: asyncio.subprocess.Process | None = None
        self.device: str | None = None
        self.compute_type: str | None = None
        self.lock = asyncio.Lock()
        self.unread = 0  # requests sent whose answers have not been read

    @property
    def loaded(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def translate(self, batch: list[list[str]], max_decoding_length: int) -> list[list[str]]:
        async with self.lock:
            if not self.loaded:
                await self._start()
            assert self.process is not None and self.process.stdin is not None
            try:
                # The answers of requests whose caller went away come first; they are read and dropped.
                while self.unread:
                    await self._read(self.settings.batch_timeout)
                    self.unread -= 1
                request = {"batch": batch, "max_decoding_length": max_decoding_length}
                self.process.stdin.write(json.dumps(request).encode() + b"\n")
                # Counted from the write on: a caller cancelled from here on leaves its answer unread.
                self.unread += 1
                await self.process.stdin.drain()
                answer = await self._read(self.settings.batch_timeout)
                self.unread -= 1
            except (OSError, TranslationFailed) as e:
                await self._stop()
                raise TranslationFailed(f"{self.name}: the worker failed: {e}") from None
            if "error" in answer:
                raise TranslationFailed(f"{self.name}: {answer['error']}")
            output = answer.get("output")
            if not isinstance(output, list) or len(output) != len(batch):
                await self._stop()
                count = len(output) if isinstance(output, list) else "no"
                raise TranslationFailed(f"{self.name}: the worker answered {count} translations for {len(batch)}")
            return output

    async def _start(self) -> None:
        start = time.monotonic()
        log.info("%s: loading", self.name)
        self.process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=LINE_LIMIT,
        )
        self.unread = 0
        try:
            ready = await self._read(self.settings.load_timeout)
        except (TranslationFailed, asyncio.CancelledError):
            await self._stop()
            raise
        if not ready.get("ready"):
            await self._stop()
            raise TranslationFailed(f"{self.name}: the model did not load: {ready.get('error', ready)}")
        self.device = ready.get("device")
        self.compute_type = ready.get("compute_type")
        log.info("%s: loaded on %s (%s) in %.1f s", self.name, self.device, self.compute_type, time.monotonic() - start)

    async def _read(self, timeout: float) -> dict[str, Any]:
        assert self.process is not None and self.process.stdout is not None
        try:
            line = await asyncio.wait_for(self.process.stdout.readline(), timeout)
        except TimeoutError:
            raise TranslationFailed(f"no answer within {timeout:g} s") from None
        except ValueError as e:  # a line longer than LINE_LIMIT
            raise TranslationFailed(str(e)) from None
        if not line:
            code = await self.process.wait()
            raise TranslationFailed(f"the worker exited with status {code}")
        try:
            message = json.loads(line)
        except ValueError:
            raise TranslationFailed(f"the worker wrote {line[:200]!r}") from None
        if not isinstance(message, dict):
            raise TranslationFailed(f"the worker wrote {line[:200]!r}")
        return message

    async def stop(self) -> None:
        async with self.lock:
            await self._stop()

    async def _stop(self) -> None:
        process, self.process = self.process, None
        self.device = self.compute_type = None
        self.unread = 0
        if process is None:
            return
        if process.returncode is None:
            # The end of its input ends the worker; a worker that does not exit in time is killed.
            with contextlib.suppress(OSError):
                assert process.stdin is not None
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                process.kill()
                await process.wait()
        log.info("%s: unloaded", self.name)


class Engine:
    """The models of the catalogue, translated one request at a time (the caller serialises the requests)."""

    def __init__(
        self,
        settings: Settings,
        models: Sequence[Model],
        command: Callable[[str], Sequence[str]] | None = None,
        tokenizer: Callable[[str], Tokenizer] | None = None,
    ) -> None:
        self.settings = settings
        self.models = {m.id: m for m in models}
        self._command = command or self.worker_command
        self._tokenizer = tokenizer or SentencePieceTokenizer
        self.tokenizers: dict[str, Tokenizer] = {}
        self.workers = {m.id: Worker(m.id, self._command(self.model_dir(m.id)), settings) for m in models}
        self.idle_tasks: dict[str, asyncio.Task[None]] = {}

    def model_dir(self, model_id: str) -> str:
        return os.path.join(self.settings.models_dir, model_id)

    def worker_command(self, model_dir: str) -> list[str]:
        s = self.settings
        return [
            *(sys.executable, "-m", "translation_gateway.worker", "--model", model_dir),
            *("--device", s.device, "--threads", str(s.threads), "--beam-size", str(s.beam_size)),
        ]

    def tokenizer(self, model_id: str) -> Tokenizer:
        if model_id not in self.tokenizers:
            self.tokenizers[model_id] = self._tokenizer(self.model_dir(model_id))
        return self.tokenizers[model_id]

    def job(self, model_id: str, text: str) -> Job:
        s = self.settings
        return Job(text, self.tokenizer(model_id), s.max_segment_tokens, s.max_batch_tokens, s.max_batch_size)

    async def translate(self, model_id: str, job: Job) -> AsyncIterator[str]:
        """Translates `job` batch by batch and yields the text that is complete after each batch (empty strings
        included); the job counts the tokens. The model is loaded first if it is not, and unloaded after the idle
        timeout once the translation ends."""
        worker = self.workers[model_id]
        idle = self.idle_tasks.pop(model_id, None)
        if idle is not None:
            idle.cancel()
        try:
            first = job.take()
            if first:
                yield first
            for batch in job.batches():
                outputs = await worker.translate([job.segments[i] for i in batch.segments], batch.max_decoding_length)
                job.put(batch, outputs)
                yield job.take()
        finally:
            if self.settings.idle_timeout > 0:
                self.idle_tasks[model_id] = asyncio.create_task(self._unload_when_idle(worker))

    async def _unload_when_idle(self, worker: Worker) -> None:
        await asyncio.sleep(self.settings.idle_timeout)
        if worker.loaded:
            log.info("%s: idle for %g s", worker.name, self.settings.idle_timeout)
        self.idle_tasks.pop(worker.name, None)
        # Not cut short when a new request comes in meanwhile: that one waits for the worker to end, then starts it.
        await asyncio.shield(worker.stop())

    def status(self) -> list[dict[str, Any]]:
        return [
            {
                "id": w.name,
                "loaded": w.loaded,
                "device": w.device if w.loaded else None,
                "compute_type": w.compute_type if w.loaded else None,
            }
            for w in self.workers.values()
        ]

    async def close(self) -> None:
        for task in self.idle_tasks.values():
            task.cancel()
        self.idle_tasks.clear()
        for worker in self.workers.values():
            await worker.stop()
