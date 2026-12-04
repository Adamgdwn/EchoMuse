"""
#1095: a follow-up question plays the wake sound when it reopens the mic.

When HA's agent asks a question, INTENT_END carries continue_conversation and
the turn loop reopens the mic for the answer with no wake word said. The ring
went back to listening and nothing else did, so from across the room there
was no telling whether the Echo was waiting for an answer or done.
"""

import asyncio
from types import SimpleNamespace

import pytest

import _oww_stub

_oww_stub.install()

import em_device
import em_leds
import em_turn
import em_controller  # noqa: E402 — must follow the stub
from esphome.vendor import api_pb2


@pytest.fixture(autouse=True, scope="module")
def _drop_the_stub():
    yield
    _oww_stub.uninstall()


def _run_turns(monkeypatch, continues, wake_sound=True, capabilities=("wake_cue",),
               private=False, follow_up=0, wake_trigger="wakeword(0.990)"):
    """
    Run a wake turn through _run_voice_locked, with HA answering each turn's
    continue_conversation from `continues`, and return the controls the Echo
    was sent, in order (a cue by its name).
    """
    sent = []
    d = em_device.Device("dev1", "10.0.0.1", list(capabilities), None)
    d.wake_sound = wake_sound
    monkeypatch.setattr(em_device.Device, "private_listening", property(lambda _d: private))
    monkeypatch.setattr(em_device.Device, "active_follow_up_seconds", property(lambda _d: follow_up))

    async def send_control(msg):
        sent.append(msg.get("follow_up_seconds") or msg.get("cue") or msg["type"])

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(d, "send_control", send_control)
    if continues is not None:
        answers = iter(continues)

        async def trigger_voice_turn(**_kw):
            return next(answers)

        monkeypatch.setattr(em_controller.esphome, "trigger_voice_turn", trigger_voice_turn)
    for name in ("leds_listening", "leds_turn_end"):
        monkeypatch.setattr(em_leds, name, nothing)
    monkeypatch.setattr(em_device, "push_device_state", nothing)
    monkeypatch.setattr(em_controller.em_player, "interrupt", nothing)
    monkeypatch.setattr(em_controller.em_player, "resume_interrupted", nothing)

    asyncio.run(em_turn.run_voice_locked(
        d, trigger_label=wake_trigger, is_wakeword=True))
    return sent


# The follow-up reopens the wake stream, or on a private Echo starts a bounded
# turn stream (mic_stop, then mic_start with lock_mic); the cue follows either.
@pytest.mark.parametrize("private", [False, True])
def test_a_follow_up_plays_the_wake_sound_once_the_mic_is_open(monkeypatch, private):
    sent = _run_turns(monkeypatch, [True, False], private=private)
    assert sent.count("wake") == 1
    assert sent.index("mic_start") < sent.index("wake")


def test_each_follow_up_plays_it_again(monkeypatch):
    assert _run_turns(monkeypatch, [True, True, False]).count("wake") == 2


@pytest.mark.parametrize("wake_sound, capabilities", [
    (False, ("wake_cue",)),  # the sound is off on this Echo
    (True, ()),              # its firmware cannot make the sound
])
def test_no_sound_unless_it_is_on_and_the_echo_can_play_it(monkeypatch, wake_sound, capabilities):
    sent = _run_turns(monkeypatch, [True, False], wake_sound, capabilities)
    assert "mic_start" in sent  # the follow-up still reopened the mic
    assert "wake" not in sent


def test_a_turn_ha_does_not_continue_plays_nothing(monkeypatch):
    assert "wake" not in _run_turns(monkeypatch, [False])


@pytest.mark.parametrize("previous_id", ["", "apollo-thread"])
def test_continued_turn_sensor_brackets_the_voice_request(monkeypatch, previous_id):
    esphome = em_controller.esphome
    satellite = esphome.EchoMuseSatellite(
        device_id="dev1", label="Test", mac_address="02:EC:00:00:00:01",
        oww_model_id="hey_jarvis_v0.1", on_disconnected_cb=lambda *_: None,
        oww_model_info=SimpleNamespace(name="Hey Jarvis"),
    )
    monkeypatch.setattr(satellite, "_transport", SimpleNamespace(is_closing=lambda: False))
    sent = []
    monkeypatch.setattr(satellite, "_send_one", sent.append)

    async def cancel_mic(*_args, **_kwargs):
        satellite._turn_cancelled = True

    monkeypatch.setattr(satellite, "_stream_mic_audio", cancel_mic)
    asyncio.run(satellite.run_esphome_voice_turn(
        device=SimpleNamespace(), on_thinking=None, post_turn_play=None,
        conversation_id=previous_id,
    ))

    listing = next(msg for msg in satellite.handle_message(api_pb2.ListEntitiesRequest())
                   if getattr(msg, "object_id", None) == "continued_voice_turn")
    assert listing.disabled_by_default
    assert sent[0] == api_pb2.BinarySensorStateResponse(key=listing.key, state=bool(previous_id))
    assert isinstance(sent[1], api_pb2.VoiceAssistantRequest) and sent[1].start
    if previous_id:
        assert sent[1].conversation_id == previous_id
        assert sent[-1] == api_pb2.BinarySensorStateResponse(key=listing.key, state=False)
    assert not satellite._continued_turn


@pytest.mark.parametrize("code,text,delay,retry,cancel,enabled,answered", [
    ("stt-no-text-recognized", "", 1.8, True, False, 15, True),
    ("stt-no-text-recognized", "", 13.8, True, False, 15, False),
    ("stt-no-text-recognized", "", 15.1, False, False, 15, False),
    ("stt-no-text-recognized", "switch lights off", 1.8, False, False, 15, False),
    ("stt-no-text-recognized", "", 1.8, False, True, 15, False),
    ("stt-no-text-recognized", "", 1.8, False, False, 0, False),
    ("stt-stream-failed", "", 1.8, False, False, 15, False),
])
def test_empty_follow_up_reopens_only_for_time_remaining(
        monkeypatch, code, text, delay, retry, cancel, enabled, answered):
    esphome = em_controller.esphome
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(em_turn, "time", SimpleNamespace(monotonic=lambda: clock.now), raising=False)
    satellite = esphome.EchoMuseSatellite(
        device_id="dev1", label="Test", mac_address="02:EC:00:00:00:01",
        oww_model_id="hey_jarvis_v0.1", on_disconnected_cb=lambda *_: None,
        oww_model_info=SimpleNamespace(name="Hey Jarvis"),
    )
    observed = []

    async def completed_turn(**kw):
        observed.append((kw["conversation_id"], kw["follow_up_seconds"]))
        trace = kw["trace"]
        if len(observed) == 1:
            trace.outcome, trace.stt_text, trace.tts_bytes = "ok", "tell me about Apollo", 320
            kw["device"].follow_up_close = "Okay, thank you, we're done"
            satellite._reply_conversation_id = "apollo-thread"
            satellite._continue_conversation = True
            return
        satellite._continue_conversation = False
        if answered and len(observed) >= 3:
            trace.outcome, trace.tts_bytes = "ok", 320
            trace.stt_text = "when did it land" if len(observed) == 3 else "Okay, thank you, we are done"
            return
        trace.outcome, trace.stt_text = "no_tts", text
        trace.audio_frames = 14
        event = api_pb2.VoiceAssistantEventResponse(
            event_type=api_pb2.VoiceAssistantEvent.VOICE_ASSISTANT_ERROR,
        )
        event.data.add(name="code", value=code)
        satellite._trace = trace
        satellite._handle_voice_event(event)
        satellite._trace = None
        clock.now += delay
        if cancel:
            kw["device"].cancel_event.set()

    satellite.run_esphome_voice_turn = completed_turn
    monkeypatch.setattr(esphome, "get_server", lambda _: SimpleNamespace(get_satellite=lambda: satellite))
    controls = _run_turns(monkeypatch, None, private=bool(enabled), follow_up=enabled,
                          capabilities=("wake_cue", "follow_up_wait"))
    assert controls.count("wake") == (2 if answered else 1)
    assert observed[:2] == [("", 0), ("apollo-thread", enabled)]
    if retry:
        assert len(observed) == (4 if answered else 3)
        conversation_id, seconds = observed[2]
        assert conversation_id == "apollo-thread" and seconds == pytest.approx(15.0 - delay)
        lengths = [entry for entry in controls if isinstance(entry, int)]
        assert lengths == ([15, 14, 15] if answered else [15, 5])
        if answered:
            assert observed[3] == ("apollo-thread", 15)  # A real reply starts the next window.
    else:
        assert len(observed) == 2


@pytest.mark.parametrize("answers_retry", [False, True])
@pytest.mark.parametrize("opening_outcome, opening_frames", [("no_speech", 0), ("no_tts", 14)])
def test_unclear_private_wake_retries_once_with_a_fresh_conversation(
        monkeypatch, answers_retry, opening_outcome, opening_frames):
    esphome = em_controller.esphome
    observed = []
    observed_prompts = []

    async def completed_turn(**kw):
        observed.append((kw["conversation_id"], kw["follow_up_seconds"]))
        trace = kw["trace"]
        if len(observed) == 1:
            trace.outcome, trace.audio_frames = opening_outcome, opening_frames
            if opening_frames:
                event = api_pb2.VoiceAssistantEventResponse(
                    event_type=api_pb2.VoiceAssistantEvent.VOICE_ASSISTANT_ERROR,
                )
                event.data.add(name="code", value="stt-no-text-recognized")
                satellite._trace = trace
                satellite._handle_voice_event(event)
                satellite._trace = None
            else:
                trace.weak_speech = True
        elif len(observed) == 2 and answers_retry:
            trace.outcome, trace.stt_text, trace.tts_bytes = "ok", "what is a siphon", 320
            satellite._reply_conversation_id = "new-subject"
        elif len(observed) == 2:
            trace.outcome, trace.audio_frames = "no_tts", 12
            trace.pipeline_error = "stt-no-text-recognized"
        else:
            trace.outcome = "no_speech"

    async def prompt(_device, trace, _play):
        observed_prompts.append((trace.outcome, trace.audio_frames))
        return 8

    satellite = esphome.EchoMuseSatellite(
        device_id="dev1", label="Test", mac_address="02:EC:00:00:00:01",
        oww_model_id="hey_jarvis_v0.1", on_disconnected_cb=lambda *_: None,
        oww_model_info=SimpleNamespace(name="Hey Jarvis"),
    )
    satellite.run_esphome_voice_turn = completed_turn
    monkeypatch.setattr(esphome, "get_server", lambda _: SimpleNamespace(get_satellite=lambda: satellite))
    monkeypatch.setattr(esphome.em_retry_prompt, "async_retry_seconds", prompt)
    controls = _run_turns(monkeypatch, None, private=True, follow_up=15,
                          capabilities=("wake_cue", "follow_up_wait"), wake_trigger="wakeword-dev(0.990)")
    assert observed_prompts == [(opening_outcome, opening_frames)]
    assert observed == ([("", 0), ("", 8), ("new-subject", 15)] if answers_retry else [("", 0), ("", 8)])
    assert controls.count("wake") == int(answers_retry)
    assert [entry for entry in controls if isinstance(entry, int)] == ([8, 15] if answers_retry else [8])
