"""Text-to-speech (English and Urdu).

Primary: Microsoft Edge neural voices via ``edge-tts`` (needs internet, no
key). Fallback: Google Translate TTS via ``gTTS`` (also online).
Roman Urdu has no TTS voice anywhere, so Roman Urdu output is spoken with the
Urdu voice from the dictionary's Urdu-script text.
"""

from __future__ import annotations

import asyncio
import io
from functools import lru_cache

VOICES = {
    "english": {"female": "en-US-JennyNeural", "male": "en-US-GuyNeural"},
    "urdu": {"female": "ur-PK-UzmaNeural", "male": "ur-PK-AsadNeural"},
}


async def _edge(text: str, voice: str) -> bytes:
    import edge_tts

    audio = b""
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return audio


@lru_cache(maxsize=64)
def synthesize(text: str, lang: str, gender: str = "female") -> bytes:
    """Return MP3 bytes for ``text`` (``lang`` is 'english' or 'urdu')."""
    if not text.strip():
        return b""
    try:
        audio = asyncio.run(_edge(text, VOICES[lang][gender]))
        if audio:
            return audio
    except Exception:  # noqa: BLE001 - fall through to gTTS
        pass
    from gtts import gTTS

    buf = io.BytesIO()
    gTTS(text=text, lang="ur" if lang == "urdu" else "en").write_to_fp(buf)
    return buf.getvalue()
