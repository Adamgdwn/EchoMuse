"""A local replay prompt for a private wake followed by unclear speech."""

from __future__ import annotations

import asyncio
from functools import lru_cache
import logging
import os
import wave

log = logging.getLogger("echomuse")
RETRY_PROMPT = "ECHOMUSE_RETRY_PROMPT_WAV"
RETRY_SECONDS = 8
RATE = 48_000
MAX_FRAMES = RATE * 3


@lru_cache(maxsize=2)
def _load_prompt(path: str) -> bytes:
    try:
        with wave.open(path, "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
                return b""
            frames = audio.getnframes()
            if not 0 < frames <= MAX_FRAMES:
                return b""
            pcm = audio.readframes(frames)
            return pcm if len(pcm) == frames * 2 else b""
    except (OSError, EOFError, wave.Error):
        return b""


async def _chunks(pcm):
    for offset in range(0, len(pcm), 9_600):
        yield pcm[offset:offset + 9_600]


async def async_retry_seconds(device, trace, play) -> int:
    """Speak locally, then allow one fresh listening window if playback succeeded."""
    weak_opening = trace.outcome == "no_speech" and trace.weak_speech and not trace.audio_frames
    empty_recognition = (
        trace.outcome == "no_tts" and trace.audio_frames > 0 and not trace.stt_text
        and trace.pipeline_error == "stt-no-text-recognized"
    )
    if not (weak_opening or empty_recognition):
        return 0
    timeout = min(getattr(device, "active_follow_up_seconds", 0), RETRY_SECONDS)
    path = os.environ.get(RETRY_PROMPT)
    if not path or timeout < 5 or device.muted or device.cancel_event.is_set():
        return 0
    audio = await asyncio.to_thread(_load_prompt, path)
    if not audio or device.muted or device.cancel_event.is_set():
        return 0
    try:
        played = await play(_chunks(audio))
    except Exception as error:
        log.warning("[%s] Retry prompt playback failed: %s", device.device_id, type(error).__name__)
        return 0
    if not played or device.muted or device.cancel_event.is_set():
        return 0
    log.info("[%s] Unclear speech — played retry prompt; listening for %ss", device.device_id, timeout)
    return timeout
