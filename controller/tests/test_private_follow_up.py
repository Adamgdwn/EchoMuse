import asyncio
from types import SimpleNamespace

import pytest

import em_config_sections
import em_config_types
import em_esphome
import em_turnclock


@pytest.mark.parametrize("value,valid", [(0, True), (5, True), (15, True),
                                          (4, False), (16, False), ("5", False), (True, False)])
def test_follow_up_wait_validation(value, valid):
    assert em_config_types.fits(em_config_types.FOLLOW_UP_WAIT, value) is valid


def test_follow_up_settings_are_per_device():
    fleet = {"followUpSeconds": 15}
    assert em_config_sections.merge(fleet, {}, [])["followUpSeconds"] == 0
    assert em_config_sections.merge(fleet, {"followUpSeconds": 8}, [])["followUpSeconds"] == 8


def test_closing_requires_the_whole_phrase():
    phrase = "Okay, thank you, we're done"
    assert em_turnclock.is_closing_phrase("OKAY thank you, we’re done.", phrase)
    assert not em_turnclock.is_closing_phrase("stop the timer", phrase)
    assert not em_turnclock.is_closing_phrase("I said okay thank you we're done", phrase)
    assert not em_turnclock.is_closing_phrase(None, phrase)


@pytest.mark.parametrize("label,text,outcome,played,requested,enabled,expected", [
    ("wakeword-dev", "what is the forecast", "ok", 320, False, 15, True),
    ("button", "turn on the light", "ok", 320, False, 15, True),
    ("continuation", "okay thank you we're done", "ok", 320, True, 15, False),
    ("continuation", None, "no_speech", 0, False, 15, False),
    ("wakeword-dev", "how is the weather", "ok", 0, False, 15, False),
    ("wakeword-dev", "how is the weather", "barged", 320, False, 15, False),
    ("start_conversation", "yes", "ok", 320, False, 15, False),
    ("wakeword-dev", "how is the weather", "ok", 320, False, 0, False),
    ("wakeword-dev", "how is the weather", "ok", 320, True, 0, True),
])
def test_follow_up_after_confirmed_voice_reply(
    monkeypatch, label, text, outcome, played, requested, enabled, expected,
):
    async def completed_turn(**kw):
        trace = kw["trace"]
        trace.outcome, trace.stt_text, trace.tts_bytes = outcome, text, played

    satellite = SimpleNamespace(_continue_conversation=requested, run_esphome_voice_turn=completed_turn,
                                oww_model_info=SimpleNamespace(name="Hey Jarvis"))
    monkeypatch.setattr(em_esphome, "get_server", lambda _: SimpleNamespace(get_satellite=lambda: satellite))
    device = SimpleNamespace(device_id="test", last_wake=None, active_follow_up_seconds=enabled,
                             follow_up_close="Okay, thank you, we're done")
    assert asyncio.run(em_esphome.trigger_voice_turn(
        device, None, None, trigger_label=label,
    )) is expected
