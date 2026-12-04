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
    assert em_turnclock.is_closing_phrase("Ok, thank you, we are done.", phrase)
    assert not em_turnclock.is_closing_phrase("stop the timer", phrase)
    assert not em_turnclock.is_closing_phrase("I said okay thank you we're done", phrase)
    assert not em_turnclock.is_closing_phrase("Ok, thank you, we are done cooking.", phrase)
    assert not em_turnclock.is_closing_phrase(None, phrase)


@pytest.mark.parametrize("follow_up,burst_score,forwarded", [(0, 0.05, False), (15, 0.05, True), (15, 0.51, True)])
def test_a_rejected_audio_burst_keeps_the_private_follow_up_available(monkeypatch, follow_up, burst_score, forwarded):
    """The Dot's gate can close once on residue and reopen for real speech."""
    noise = b"\x00\x04" * 1280
    speech = b"\x00\x08" * 1280
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(em_esphome, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(
        em_esphome.em_speechgate,
        "new_turn",
        lambda: SimpleNamespace(prob=lambda frame: 0.8 if frame == speech else burst_score),
    )
    timeline = iter([
        (0.30, noise), (1.24, em_esphome.VAD_SENTINEL_END),
        (6.5, speech), (7.6, em_esphome.VAD_SENTINEL_END),
    ])

    async def get_frame():
        clock.now, frame = next(timeline)
        return frame

    async def lock_beam():
        pass

    async def stream():
        satellite = em_esphome.EchoMuseSatellite(
            device_id="G090LF0000000001", label="Test", mac_address="02:EC:00:00:00:01",
            oww_model_id="hey_jarvis_v0.1", on_disconnected_cb=lambda *_: None,
            oww_model_info=None,
        )
        sent = []
        satellite._send_one = sent.append
        device = SimpleNamespace(
            voice_queue=SimpleNamespace(get=get_frame), noise_floor=0.0,
            cancel_event=asyncio.Event(), beam_lock=lock_beam,
        )
        await satellite._stream_mic_audio(device, preroll_discard=0, follow_up_seconds=follow_up)
        assert b"".join(message.data for message in sent) == (speech if forwarded else b"")
        assert sum(message.end for message in sent) == 1

    asyncio.run(stream())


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


def test_follow_up_reuses_home_assistants_id_on_the_same_connection(monkeypatch):
    observed_ids = []
    replies = iter([
        ("How do I bake bread?", "bread-thread"),
        ("What if I use whole wheat flour?", "bread-thread"),
        ("How warm is the hallway?", "hallway-thread"),
        ("Okay, thank you, we are done", "hallway-thread"),
    ])

    async def completed_turn(**kw):
        text, reply_id = next(replies)
        observed_ids.append(kw["conversation_id"])
        trace = kw["trace"]
        trace.outcome, trace.stt_text, trace.tts_bytes = "ok", text, 320
        server.satellite._reply_conversation_id = reply_id

    def connected_satellite():
        return SimpleNamespace(
            _continue_conversation=False,
            run_esphome_voice_turn=completed_turn,
            oww_model_info=SimpleNamespace(name="Hey Jarvis"),
        )

    server = SimpleNamespace(satellite=connected_satellite())
    server.get_satellite = lambda: server.satellite
    monkeypatch.setattr(em_esphome, "get_server", lambda _: server)
    device = SimpleNamespace(device_id="test", last_wake=None, active_follow_up_seconds=15,
                             follow_up_close="Okay, thank you, we are done")
    session = em_esphome.VoiceConversation()

    async def run(label):
        return await em_esphome.trigger_voice_turn(
            device, None, None, trigger_label=label, conversation=session,
        )

    async def sequence():
        assert await run("wakeword-dev")
        assert await run("continuation")
        server.satellite = connected_satellite()
        assert await run("continuation")
        assert not await run("continuation")

    asyncio.run(sequence())
    assert observed_ids == ["", "bread-thread", "", "hallway-thread"]
    assert session.conversation_id == ""
