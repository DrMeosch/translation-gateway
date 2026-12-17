"""Planning a translation: the text cut into token segments that fit the model, grouped into batches, and the
translations put back together in the order and the layout of the source."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from . import segment

# The models read and write at most this many tokens (max_position_embeddings of the OPUS-MT models).
MODEL_MAX_TOKENS = 512
END_OF_SENTENCE = "</s>"
# Tokens of a translation that are not text.
SPECIAL = frozenset({"</s>", "<pad>", "<unk>", "<s>"})

# Places to cut a sentence that is too long, best first: after a semicolon or colon, after a comma, between words.
CUTS = (re.compile(r"(?<=[;:])\s+"), re.compile(r"(?<=,)\s+"), re.compile(r"\s+"))


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[str]:
        """The source tokens of `text`, without the end-of-sentence token."""
        ...

    def decode(self, tokens: list[str]) -> str:
        """The text of the target tokens `tokens`."""
        ...


class SentencePieceTokenizer:
    """The two SentencePiece models of an OPUS-MT model, as its Hugging Face tokenizer (MarianTokenizer) uses them."""

    def __init__(self, model_dir: str) -> None:
        import sentencepiece

        self.source = sentencepiece.SentencePieceProcessor(model_file=os.path.join(model_dir, "source.spm"))
        self.target = sentencepiece.SentencePieceProcessor(model_file=os.path.join(model_dir, "target.spm"))

    def encode(self, text: str) -> list[str]:
        return self.source.encode(text, out_type=str)

    def decode(self, tokens: list[str]) -> str:
        return self.target.decode_pieces([t for t in tokens if t not in SPECIAL])


@dataclass(frozen=True)
class Batch:
    segments: tuple[int, ...]  # indices into Job.segments
    max_decoding_length: int


class Job:
    """One text to translate.

    The text is split into parts (segment.split); every part to translate is encoded and, when it is longer than
    `max_segment_tokens`, cut at clause or word boundaries into segments that fit. The layout lists, in order, the
    text that is kept and the index of each segment. Translations come back segment by segment and `take()` returns
    the text that is complete so far, so a stream can send it as it grows.
    """

    def __init__(
        self, text: str, tokenizer: Tokenizer, max_segment_tokens: int, max_batch_tokens: int, max_batch_size: int
    ) -> None:
        if not 1 < max_segment_tokens <= max_batch_tokens:
            raise ValueError("max_segment_tokens must be more than 1 and at most max_batch_tokens")
        self.tokenizer = tokenizer
        self.max_segment_tokens = max_segment_tokens
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        self.segments: list[list[str]] = []  # source tokens, with the end-of-sentence token
        self.layout: list[str | int] = []
        for part in segment.split(text):
            if part.translate:
                self._fit(part.text)
            else:
                self.layout.append(part.text)
        self.translations: list[str | None] = [None] * len(self.segments)
        self.prompt_tokens = sum(len(s) for s in self.segments)
        self.completion_tokens = 0
        self._taken = 0  # layout items already returned by take()

    def _fit(self, text: str) -> None:
        """Adds `text` as one or more segments of at most max_segment_tokens tokens each."""
        stack: list[tuple[str, bool]] = [(text, False)]  # (text, kept as it is), the next one last
        while stack:
            piece, keep = stack.pop()
            tokens = [] if keep else self.tokenizer.encode(piece)
            if not tokens:
                self.layout.append(piece)
            elif len(tokens) + 1 <= self.max_segment_tokens:
                self._add(tokens)
            elif (cut := best_cut(piece)) is not None:
                start, end = cut
                stack += [(piece[end:], False), (piece[start:end], True), (piece[:start], False)]
            else:  # no white space to cut at: cut the tokens
                size = self.max_segment_tokens - 1
                for start in range(0, len(tokens), size):
                    self._add(tokens[start : start + size])

    def _add(self, tokens: list[str]) -> None:
        self.layout.append(len(self.segments))
        self.segments.append([*tokens, END_OF_SENTENCE])

    def batches(self) -> Iterator[Batch]:
        """The segments in order, grouped so that a batch has at most max_batch_size segments and, padded to its
        longest segment, at most max_batch_tokens tokens."""
        group: list[int] = []
        longest = 0
        for index, tokens in enumerate(self.segments):
            length = len(tokens)
            if group and (
                len(group) + 1 > self.max_batch_size or (len(group) + 1) * max(longest, length) > self.max_batch_tokens
            ):
                yield self._batch(group, longest)
                group, longest = [], 0
            group.append(index)
            longest = max(longest, length)
        if group:
            yield self._batch(group, longest)

    @staticmethod
    def _batch(group: list[int], longest: int) -> Batch:
        # A translation may be longer than its source, up to twice as long and more for very short ones; a longer one
        # is a model repeating itself. The models hold at most MODEL_MAX_TOKENS.
        return Batch(tuple(group), min(MODEL_MAX_TOKENS, 2 * longest + 16))

    def put(self, batch: Batch, outputs: list[list[str]]) -> None:
        """Stores the translated tokens of `batch`."""
        if len(outputs) != len(batch.segments):
            raise ValueError(f"{len(outputs)} translations for {len(batch.segments)} segments")
        for index, tokens in zip(batch.segments, outputs, strict=True):
            self.translations[index] = self.tokenizer.decode(tokens)
            self.completion_tokens += len(tokens)

    def take(self) -> str:
        """The text that is complete and was not returned before."""
        out = []
        while self._taken < len(self.layout):
            item = self.layout[self._taken]
            if isinstance(item, int):
                translation = self.translations[item]
                if translation is None:
                    break
                out.append(translation)
            else:
                out.append(item)
            self._taken += 1
        return "".join(out)


def best_cut(text: str) -> tuple[int, int] | None:
    """Where to cut a sentence that is too long: the start and end of the white space to cut at, in its middle half
    at the best kind of place (clause, comma, word), else the white space nearest its middle; None when it has no
    white space inside."""
    middle = len(text) / 2
    nearest: tuple[int, int] | None = None
    for pattern in CUTS:
        spaces = [m.span() for m in pattern.finditer(text) if 0 < m.start() and m.end() < len(text)]
        if not spaces:
            continue
        best = min(spaces, key=lambda span: abs(span[0] - middle))
        if abs(best[0] - middle) <= len(text) / 4:
            return best
        if nearest is None or abs(best[0] - middle) < abs(nearest[0] - middle):
            nearest = best
    return nearest
