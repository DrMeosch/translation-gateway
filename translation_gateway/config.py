"""Settings: the deployment settings come from environment variables, everything else is fixed here."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class Settings:
    # Address the gateway listens on.
    host: str = "0.0.0.0"
    port: int = 8000
    # A loaded model is unloaded (its worker process ends) after this many seconds without a request; 0 keeps it.
    idle_timeout: float = 600.0
    # CPU threads of a translation; 0 lets CTranslate2 choose (OMP_NUM_THREADS, else up to 4).
    threads: int = 0
    # auto: the first NVIDIA GPU when there is one, else the CPU. cpu or cuda force one.
    device: str = "auto"
    # Requests that wait while another one is translated; one more is answered with 429.
    queue_size: int = 4
    # Largest batch, in source tokens counted with padding (batch size x longest sentence). It bounds the memory of a
    # translation step, on a GPU too; at least max_segment_tokens.
    max_batch_tokens: int = 1024

    # The models (models.toml) and the directory of the converted models, one subdirectory per model id.
    catalogue: str = "/opt/translation-gateway/models.toml"
    models_dir: str = "/opt/models"
    # Longest text translated in one request, in characters, and largest request body, in bytes.
    max_input_chars: int = 100_000
    max_body_bytes: int = 8 * 1024 * 1024
    # Longest piece of text translated at once, in tokens with the end-of-sentence token. A longer sentence is cut at
    # clause or word boundaries. The models read at most 512 tokens; the limit leaves room for a translation that is
    # longer than its source (max_decoding_length).
    max_segment_tokens: int = 200
    # Most sentences in one batch.
    max_batch_size: int = 32
    # Beam search width, the num_beams of the OPUS-MT models' generation config.
    beam_size: int = 4
    # Retry-After of the 429 answer, in seconds.
    retry_after: int = 5
    # Longest wait for a worker to load its model, and for one batch to be translated, in seconds.
    load_timeout: float = 300.0
    batch_timeout: float = 600.0


# The settings read from the environment, each from the variable of its name in capitals.
ENVIRONMENT = ("host", "port", "idle_timeout", "threads", "device", "queue_size", "max_batch_tokens")


def load(env: Mapping[str, str] = os.environ) -> Settings:
    """Settings with the deployment values from `env`; a variable that is unset or empty keeps its default."""
    types = {f.name: type(getattr(Settings, f.name)) for f in fields(Settings)}
    values: dict[str, object] = {}
    for name in ENVIRONMENT:
        raw = env.get(name.upper(), "").strip()
        if not raw:
            continue
        kind = types[name]
        try:
            values[name] = kind(raw)
        except ValueError:
            word = "an integer" if kind is int else "a number"
            raise ValueError(f"{name.upper()} must be {word}, not {raw!r}") from None
    settings = Settings(**values)
    check(settings)
    return settings


def check(settings: Settings) -> None:
    """Raises ValueError for settings that cannot work."""
    if settings.device not in DEVICES:
        raise ValueError(f"DEVICE must be one of {', '.join(DEVICES)}, not {settings.device!r}")
    if not 0 < settings.port < 65536:
        raise ValueError(f"PORT must be 1 to 65535, not {settings.port}")
    if settings.idle_timeout < 0:
        raise ValueError(f"IDLE_TIMEOUT must be 0 or more seconds, not {settings.idle_timeout:g}")
    if settings.threads < 0:
        raise ValueError(f"THREADS must be 0 or more, not {settings.threads}")
    if settings.queue_size < 0:
        raise ValueError(f"QUEUE_SIZE must be 0 or more, not {settings.queue_size}")
    if settings.max_batch_tokens < settings.max_segment_tokens:
        raise ValueError(
            f"MAX_BATCH_TOKENS must be at least {settings.max_segment_tokens} (the longest piece of text translated "
            f"at once), not {settings.max_batch_tokens}"
        )
