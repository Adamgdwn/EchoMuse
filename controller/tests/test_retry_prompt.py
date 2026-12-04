"""Check the local retry prompt without synthesizing or streaming speech."""

import asyncio
from types import SimpleNamespace
import wave

import pytest

import em_retry_prompt


@pytest.fixture
def retry_input(tmp_path, monkeypatch):
    path = tmp_path / "prompt.wav"
    pcm = bytes(range(256)) * 50
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    monkeypatch.setenv(em_retry_prompt.RETRY_PROMPT, str(path))
    device = SimpleNamespace(
        active_follow_up_seconds=15,
        muted=False,
        cancel_event=asyncio.Event(),
        device_id="echo",
    )
    trace = SimpleNamespace(
        outcome="no_speech", weak_speech=True, audio_frames=0, stt_text="", pipeline_error="",
    )
    return device, trace, pcm


@pytest.mark.parametrize("empty_recognition", [False, True])
def test_retry_plays_the_local_audio_and_grants_a_short_window(retry_input, empty_recognition):
    device, trace, expected = retry_input
    if empty_recognition:
        trace.outcome = "no_tts"
        trace.audio_frames = 14
        trace.pipeline_error = "stt-no-text-recognized"
        trace.weak_speech = False

    async def play(chunks):
        got = b"".join([chunk async for chunk in chunks])
        assert got == expected
        return len(got)

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 8


@pytest.mark.parametrize("override", [
    {"muted": True},
    {"active_follow_up_seconds": 0},
    {"audio_frames": 1},
    {"weak_speech": False},
    {"outcome": "no_ha"},
    {"outcome": "cancelled"},
])
def test_retry_needs_a_fresh_near_miss_and_an_opening_window(retry_input, override):
    device, trace, _ = retry_input
    for name, value in override.items():
        setattr(device if hasattr(device, name) else trace, name, value)

    async def play(chunks):
        pytest.fail("The retry prompt should stay silent")

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


@pytest.mark.parametrize("code, frames, text", [
    ("stt-stream-failed", 14, ""),
    ("stt-no-text-recognized", 0, ""),
    ("stt-no-text-recognized", 14, "weather"),
])
def test_other_pipeline_failures_cannot_trigger_retry(retry_input, code, frames, text):
    device, trace, _ = retry_input
    trace.outcome = "no_tts"
    trace.audio_frames = frames
    trace.stt_text = text
    trace.pipeline_error = code
    trace.weak_speech = False

    async def play(chunks):
        pytest.fail("This error should stay silent")

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


def test_cancelled_prompt_does_not_reopen_the_microphone(retry_input):
    device, trace, _ = retry_input

    async def play(chunks):
        device.cancel_event.set()
        return len(await anext(chunks))

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


def test_missing_prompt_is_silent(retry_input, monkeypatch):
    device, trace, _ = retry_input
    monkeypatch.delenv(em_retry_prompt.RETRY_PROMPT)

    async def play(chunks):
        pytest.fail("No local audio was configured")

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


@pytest.mark.parametrize("mode", ["lost", "error"])
def test_playback_failure_never_reopens_the_microphone(retry_input, mode):
    device, trace, _ = retry_input

    async def play(chunks):
        if mode == "error":
            raise OSError("test playback failure")
        return 0

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


def test_invalid_local_file_keeps_the_retry_silent(tmp_path, monkeypatch, retry_input):
    device, trace, _ = retry_input
    not_a_wave = tmp_path / "invalid.wav"
    not_a_wave.write_bytes(b"not audio")
    monkeypatch.setenv(em_retry_prompt.RETRY_PROMPT, str(not_a_wave))

    async def play(chunks):
        pytest.fail("The clip did not have a PCM header")

    assert asyncio.run(em_retry_prompt.async_retry_seconds(device, trace, play)) == 0


def test_non_wire_sample_rate_is_rejected(tmp_path):
    path = tmp_path / "wrong-rate.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 2400)
    assert em_retry_prompt._load_prompt(str(path)) == b""
