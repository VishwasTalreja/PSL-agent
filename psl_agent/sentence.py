"""Recognised signs -> readable sentence.

Deliberately conservative: it only uses the dictionary's own translations of
the recognised signs (English / Urdu / Roman Urdu), joins them in signing
order and tidies punctuation. It never adds words that were not signed, and
rejected (unknown) signs are left out rather than guessed.
"""

from __future__ import annotations

import re
from typing import List, Sequence

from .recognizer import Prediction

LANGUAGES = {"English": "english", "Roman Urdu": "roman", "Urdu (اردو)": "urdu"}


def _clean(text: str) -> str:
    text = re.sub(r"\s*\([^)]*\)", "", text or "")   # "azure (sky blue)" -> "azure"
    text = re.split(r"\s*/\s*", text)[0]             # "Tum / Aap" -> "Tum"
    return re.sub(r"\s+", " ", text).strip()


def word_of(pred: Prediction, lang: str) -> str:
    c = pred.best
    if c is None:
        return ""
    value = {"english": c.english, "roman": c.roman or c.english, "urdu": c.urdu or c.english}[lang]
    return _clean(value)


def build_sentence(preds: Sequence[Prediction], lang: str, collapse_repeats: bool = True) -> str:
    words: List[str] = []
    for p in preds:
        if not p.accepted:
            continue
        w = word_of(p, lang)
        if not w:
            continue
        if collapse_repeats and words and words[-1].lower() == w.lower():
            continue  # signers often repeat a sign; say it once
        words.append(w)
    if not words:
        return ""
    text = " ".join(words)
    if lang == "urdu":
        return text if text[-1] in "۔؟!" else text + "۔"
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".?!" else text + "."
