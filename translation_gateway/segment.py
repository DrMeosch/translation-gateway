"""Splitting a text into the sentences that are translated and the parts that are kept as they are.

The text is cut into lines; blank lines, the white space around and between sentences, list markers and lines without
any letter stay as they are, so a translation keeps the paragraphs, the line breaks and the indentation of its source.
Each line is cut into sentences at sentence-ending punctuation followed by white space and the start of a new
sentence, except after common abbreviations, initials and ordinal numbers ("am 3. Oktober"). A sentence that runs
over several lines is translated line by line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Part:
    text: str
    translate: bool


# Abbreviations after which a period does not end a sentence, in lowercase without their final period (German and
# English). Words with an inner period such as "z.B." or "d.h." are recognised by that period.
ABBREVIATIONS = frozenset(
    """
    abb abs abschn abt adr al allg anh anl anm apr art aug bd bde bearb bes betr bhf bspw bzgl bzw ca cf chr co dez
    di dipl dr dt ebd ehem eigtl einschl entspr erg etc ev evtl exkl fa feb ff fig fr frl gebr geb gem ges ggf ggfs gr
    hbf hl hr hrn hrsg inc inkl ing jan jh jhd jr jul jun kap kath kfm kl lfd lt ltd mag max mi min mio mo mr mrd mrs
    ms nachf nr nov okt pkt prof rd resp sa sen sep sept sog sr st std str stud tab tel tsd usw verf vgl vol vs wg zb
    ziff zit zt zzgl
    """.split()
)

# A line: leading white space and an optional list marker or heading mark, the content, trailing white space.
LINE = re.compile(r"(?P<lead>\s*(?:(?:[-*•+]|\d{1,3}[.)]|[a-zA-Z]\)|#{1,6})\s+)?)(?P<body>.*?)(?P<trail>\s*)", re.S)
# A possible sentence end: punctuation, closing quotes or brackets, white space, and what follows.
END = re.compile(r"""(?<=[^\s])([.!?…]+["'“”‘’»«)\]]*)(\s+)(?=(?P<next>.))""")
# Characters that can open a sentence besides an uppercase letter.
OPENERS = "\"'„“‚‘»«([0123456789¿¡"
WORD_BEFORE = re.compile(r"(\S+)$")


def split(text: str) -> list[Part]:
    """`text` as consecutive parts; joining their texts gives `text` back."""
    parts: list[Part] = []
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        newline = line[len(content) :]
        parts.extend(split_line(content))
        if newline:
            parts.append(Part(newline, False))
    return merge(parts)


def split_line(line: str) -> list[Part]:
    if not any(c.isalpha() for c in line):
        return [Part(line, False)] if line else []
    match = LINE.fullmatch(line)
    assert match is not None  # the pattern matches any line
    lead, body, trail = match.group("lead", "body", "trail")
    parts = [Part(lead, False)] if lead else []
    for i, piece in enumerate(sentences(body)):
        if i % 2:
            parts.append(Part(piece, False))
        elif any(c.isalpha() for c in piece):
            parts.append(Part(piece, True))
        else:
            parts.append(Part(piece, False))
    if trail:
        parts.append(Part(trail, False))
    return parts


def sentences(body: str) -> list[str]:
    """`body` cut into sentence, white space, sentence, ... (the white space between sentences on odd indices)."""
    pieces: list[str] = []
    start = 0
    for match in END.finditer(body):
        punctuation, space = match.group(1), match.group(2)
        if not ends_sentence(body[start : match.start(1)], punctuation, match.group("next")):
            continue
        pieces.append(body[start : match.end(1)])
        pieces.append(space)
        start = match.end(2)
    pieces.append(body[start:])
    return pieces


def ends_sentence(before: str, punctuation: str, following: str) -> bool:
    """Whether `punctuation` after the text `before` ends a sentence when the next sentence would start with
    `following`."""
    if not (following.isupper() or following in OPENERS):
        return False
    if punctuation[0] != "." or punctuation.startswith(".."):
        return True  # ! ? … and ... always end a sentence before a new one
    word = WORD_BEFORE.search(before)
    if word is None:
        return True
    token = word.group(1).lstrip("\"'„“‚‘»«([").lower()
    if token.isdigit():
        return False  # an ordinal number: "am 3. Oktober"
    if len(token) == 1 and token.isalpha():
        return False  # an initial: "J. S. Bach"
    if "." in token:
        return False  # an abbreviation with inner periods: "z.B.", "d.h."
    return token not in ABBREVIATIONS


def merge(parts: list[Part]) -> list[Part]:
    """Adjacent parts that are kept as they are, joined."""
    merged: list[Part] = []
    for part in parts:
        if not part.text:
            continue
        if merged and not part.translate and not merged[-1].translate:
            merged[-1] = Part(merged[-1].text + part.text, False)
        else:
            merged.append(part)
    return merged
