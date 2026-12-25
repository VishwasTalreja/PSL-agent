"""Practice mode: compare a real prediction with the word the user was asked to sign."""

from __future__ import annotations

from typing import Tuple

from .recognizer import Prediction
from .sentence import word_of


def judge(p: Prediction, target: dict, lang: str = "english") -> Tuple[str, str]:
    """Return (verdict, message), verdict in {"correct", "close", "wrong"}.

    Only an *accepted* top prediction counts as correct; a correct but rejected top guess, or the
    target in the top-3, counts as "close".
    """
    t = target["english"].strip().lower()
    best = p.best.english.strip().lower() if p.best else None
    alts = [a.english.strip().lower() for a in p.alternatives]
    seen = word_of(p, lang) or (p.best.english if p.best else "nothing")
    if p.accepted and best == t:
        return "correct", f"✅ **Correct!** Recognised with {p.best.probability:.0%} confidence."
    if best == t:
        return "close", f"🟡 **Almost.** It was the top guess, but not confident enough ({p.reason})."
    if t in alts:
        return "close", f"🟡 **Close.** It was in the top 3; best guess was *{seen}*. Watch the video again."
    if p.accepted:
        return "wrong", f"❌ It saw ***{seen}*** instead. Compare your sign with the video."
    return "wrong", f"❌ Not recognised ({p.reason}). Try again, slower and fully in frame."
