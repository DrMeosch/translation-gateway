"""The models of the image, from models.toml. The model conversion at build time reads the same file."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass

ID = re.compile(r"[a-z0-9][a-z0-9.-]*")
REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
LANGUAGE = re.compile(r"[a-z]{2,3}")
# Files every model needs: the conversion reads the model (its weights in safetensors format) and its tokenizer, the
# gateway the two SentencePiece models.
REQUIRED_FILES = ("config.json", "model.safetensors", "source.spm", "target.spm", "vocab.json", "tokenizer_config.json")
# Weights in formats that are loaded with pickle, which can run code: the conversion must not read them.
PICKLED = re.compile(r".*\.(bin|pt|pth|pkl|pickle|ckpt)", re.IGNORECASE)


@dataclass(frozen=True)
class Model:
    id: str
    repository: str
    revision: str
    source: str
    target: str
    licence: str
    files: tuple[tuple[str, str], ...]  # (file name, SHA-256)


def parse(text: str) -> list[Model]:
    """The models of a models.toml; raises ValueError for anything missing or malformed."""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"models.toml: {e}") from None
    tables = document.get("model")
    if not isinstance(tables, list) or not tables:
        raise ValueError("models.toml: no [[model]] table")
    models = []
    for number, table in enumerate(tables, 1):
        where = f"models.toml, model {number}"
        if not isinstance(table, dict):
            raise ValueError(f"{where}: not a table")
        model_id = _text(table, "id", where, ID)
        where = f"models.toml, model {model_id}"
        files = table.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError(f"{where}: `files` must be a table of file names and SHA-256")
        for name, digest in files.items():
            if "/" in name or name.startswith("."):
                raise ValueError(f"{where}: file name {name!r} must be a plain file name")
            if PICKLED.fullmatch(name):
                raise ValueError(f"{where}: {name} holds pickled weights; use the model.safetensors of the model")
            if not isinstance(digest, str) or not SHA256.fullmatch(digest):
                raise ValueError(f"{where}: the SHA-256 of {name} must be 64 lowercase hex digits")
        missing = [name for name in REQUIRED_FILES if name not in files]
        if missing:
            raise ValueError(f"{where}: `files` lacks {', '.join(missing)}")
        models.append(
            Model(
                id=model_id,
                repository=_text(table, "repository", where, REPOSITORY),
                revision=_text(table, "revision", where, REVISION),
                source=_text(table, "source", where, LANGUAGE),
                target=_text(table, "target", where, LANGUAGE),
                licence=_text(table, "licence", where),
                files=tuple(sorted(files.items())),
            )
        )
    ids = [m.id for m in models]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"models.toml: model id {', '.join(duplicates)} is listed more than once")
    return models


def _text(table: dict, name: str, where: str, pattern: re.Pattern[str] | None = None) -> str:
    value = table.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: `{name}` must be a non-empty string")
    if pattern is not None and not pattern.fullmatch(value):
        raise ValueError(f"{where}: `{name}` {value!r} does not match {pattern.pattern}")
    return value


def load(path: str) -> list[Model]:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())
