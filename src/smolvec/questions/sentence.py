"""The sentence writer: the chunk's most informative sentence, used as its question.

Free and always available, but it reuses the chunk's own words, so chunks look easier to
reach than they are: results are labelled "optimistic lower bound".
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from smolvec.questions.base import OPTIMISTIC, tokens

_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_STOP = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    this that these those it its they them their we our you your he she his her i me my not no
    can could will would should may might must do does did done has have had which who whom
    what when where why how than then there here also such into about over under more
    most""".split()
)
MAX_WORDS = 40


class SentenceWriter:
    name = "sentence"
    model = "sentence"
    label = OPTIMISTIC
    remote = False

    def write(self, texts: Sequence[str]) -> list[str | None]:
        return [best_sentence(t) for t in texts]


def best_sentence(text: str) -> str | None:
    """The sentence with the most distinct content words (first one wins ties)."""
    best, best_score = None, 0
    for s in _SPLIT.split(text or ""):
        words = tokens(s)
        content = {w for w in words if w not in _STOP and len(w) > 2 and not w.isdigit()}
        if len(content) > best_score:
            best, best_score = s.strip(), len(content)
    if best is None:
        return None
    return " ".join(best.split()[:MAX_WORDS])
