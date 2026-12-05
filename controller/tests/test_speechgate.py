"""
The speech gate: a turn's audio reaches HA only once a frame scores as speech,
and when it does, HA receives the last RELEASE_LEAD_S of the held stream, in
order, then everything after.

Silero itself needs onnxruntime, which the suite does not have, so the model
is stubbed; its per-turn state handling is tested against a stub session.
"""

import numpy as np

import em_speechgate as sg


def _frames(n):
    return [bytes([i]) * 2560 for i in range(n)]


def test_holds_everything_below_threshold():
    g = sg.SpeechGate(threshold=0.5)
    for f in _frames(20):
        assert g.push(f, 0.03) == []
    assert not g.open
    assert g.peak == 0.03


def test_fresh_agreement_is_ignored_during_wake_tail_or_below_legacy_minimum():
    frames = _frames(sg.WAKE_TAIL_FRAMES + 2)
    gate = sg.SpeechGate(fresh_private_wake=True)
    for frame in frames[:sg.WAKE_TAIL_FRAMES]:
        assert gate.push(frame, 0.49, confirmed_fresh_wake=True) == []
    assert gate.push(frames[-2], 0.24, confirmed_fresh_wake=True) == []
    assert gate.push(frames[-1], 0.39, confirmed_fresh_wake=True) == frames
    assert gate.opened_on_fresh_agreement
    assert "fresh wake detector agreement" in gate.summary()


def test_fresh_agreement_does_not_fill_in_missing_voice_evidence_or_change_follow_ups():
    gate = sg.SpeechGate(fresh_private_wake=True)
    for frame in _frames(12):
        assert gate.push(frame, 0.48) == []
    for fresh in (sg.SpeechGate(), sg.SpeechGate(follow_up=True)):
        for frame in _frames(6):
            assert fresh.push(frame, 0.39, confirmed_fresh_wake=True) == []
    assert gate.push(b"ordinary", 0.55)
    assert not gate.opened_on_fresh_agreement


def test_supplemental_confirmation_only_releases_settled_follow_up_audio():
    frames = _frames(3)
    wake = sg.SpeechGate(fresh_private_wake=True)
    assert wake.push(frames[0], 0.2, confirmed_follow_up=True) == []
    follow_up = sg.SpeechGate(follow_up=True)
    assert follow_up.push(frames[0], 0.2, settling=True, confirmed_follow_up=True) == []
    assert follow_up.push(frames[1], 0.2, confirmed_follow_up=True) == frames[:2]
    assert follow_up.push(frames[2], 0.0) == frames[2:]
    assert follow_up.opened_on_follow_up_model


def test_follow_up_model_carries_chunk_boundaries_and_requires_audible_speech():
    class Session:
        def __init__(self):
            self.inputs = []

        def run(self, _, feeds):
            self.inputs.append(feeds["input"].copy())
            return np.array([[0.9]]), feeds["state"]

    session = Session()
    scorer = sg.FollowUpSilero(session)
    frame = (np.arange(1280, dtype="<i2") + 400).tobytes()
    assert not scorer.confirms(frame, 0.005)
    assert scorer.confirms(frame, 0.005)
    assert len(session.inputs) == 5
    assert session.inputs[0].shape == (1, 576)
    assert not np.any(session.inputs[0][0, :64])
    np.testing.assert_equal(session.inputs[1][0, :64], session.inputs[0][0, -64:])
    assert not sg.FollowUpSilero(Session()).confirms(bytes(4096), 0.005)


def test_follow_up_model_inference_failure_preserves_ordinary_gate():
    class FailedSession:
        def run(self, _, feeds):
            raise RuntimeError("missing tensor")

    scorer = sg.FollowUpSilero(FailedSession())
    assert not scorer.confirms(bytes(2560), 0.005)
    assert not scorer.confirms(bytes(2560), 0.005)
    assert sg.SpeechGate(follow_up=True).push(b"ordinary", 0.8) == [b"ordinary"]


def test_opening_releases_the_held_stream_in_order_then_passes_through():
    g = sg.SpeechGate(threshold=0.5)
    fs = _frames(6)
    for f in fs[:3]:
        g.push(f, 0.1)
    # The opening frame comes out LAST, after what was held before it: HA must
    # receive exactly the ungated stream, only later.
    assert g.push(fs[3], 0.9) == fs[:4]
    assert g.open and g.opened_at == 3
    # Once open, nothing is scored against the bar: speech has pauses.
    assert g.push(fs[4], 0.0) == [fs[4]]
    assert g.push(fs[5], 0.0) == [fs[5]]


def test_a_late_opening_releases_only_the_lead():
    # C95 2026-11-19 (barge heard as "Yeah."): loud residue, a 1.5s pause, the command
    # at frame 23. Released whole, HA's segmenter ended the turn on the
    # residue before the command arrived.
    g = sg.SpeechGate(threshold=0.5, release_lead_s=0.4)     # 5 frames
    fs = _frames(24)
    for f in fs[:23]:
        assert g.push(f, 0.1) == []
    assert g.push(fs[23], 0.9) == fs[18:24]
    assert g.trimmed == 18
    assert "first 1440ms not sent" in g.summary()


def test_an_opening_inside_the_lead_releases_everything():
    # A command run on from the wake word opens the gate early; nothing of
    # it may be cut.
    g = sg.SpeechGate(threshold=0.5, release_lead_s=0.4)
    fs = _frames(5)
    for f in fs[:4]:
        g.push(f, 0.1)
    assert g.push(fs[4], 0.9) == fs
    assert g.trimmed == 0
    assert "not sent" not in g.summary()


def test_the_default_lead_outlasts_ha_vad_warm_up():
    # HA's pymicro-vad 1.0.1 returns -1 for its first 760ms, and its
    # VoiceCommandSegmenter then needs speech_seconds=0.3 of speech (HA
    # 2026.11.2 assist_pipeline/vad.py). A shorter lead hands HA a command's
    # onset inside the warm-up, the failure ha_vad_stalled_verdict exists for.
    assert sg.RELEASE_LEAD_S >= 0.76 + 0.3
    g = sg.SpeechGate(threshold=0.5)
    fs = _frames(40)
    for f in fs[:39]:
        g.push(f, 0.0)
    out = g.push(fs[39], 1.0)
    assert len(out) * sg.FRAME_S >= sg.RELEASE_LEAD_S


def test_threshold_is_inclusive():
    g = sg.SpeechGate(threshold=0.5)
    assert g.push(b"x", 0.5) == [b"x"]


def test_quiet_follow_up_releases_the_held_onset_after_two_audible_frames():
    g = sg.SpeechGate(follow_up=True)
    fs = _frames(4)
    assert g.push(fs[0], 0.05) == []
    assert g.push(fs[1], 0.40, audible=True) == []
    assert g.push(fs[2], 0.44, audible=True) == fs[:3]
    assert "sustained follow-up speech" in g.summary()
    assert g.push(fs[3], 0.0) == [fs[3]]


def test_an_inaudible_frame_resets_the_follow_up_gate():
    g = sg.SpeechGate(follow_up=True)
    fs = _frames(5)
    assert g.push(fs[0], 0.41, audible=True) == []
    assert g.push(fs[1], 0.46, audible=False) == []
    assert g.push(fs[2], 0.43, audible=True) == []
    assert g.push(fs[3], 0.30, audible=True) == []
    assert g.push(fs[4], 0.45, audible=True) == []
    assert not g.open


def test_follow_up_settling_rejects_an_isolated_hit_without_cutting_speech():
    g = sg.SpeechGate(follow_up=True)
    fs = _frames(5)
    assert g.push(fs[0], 0.05, settling=True) == []
    assert g.push(fs[1], 0.51, audible=True, settling=True) == []
    assert g.push(fs[2], 0.08, settling=True) == []
    assert g.push(fs[3], 0.84, audible=True, settling=True) == []
    assert g.push(fs[4], 0.78, audible=True, settling=True) == fs


def test_follow_up_outside_settling_can_open_on_a_single_frame():
    g = sg.SpeechGate(follow_up=True)
    fs = _frames(2)
    assert g.push(fs[0], 0.05, settling=True) == []
    assert g.push(fs[1], 0.51, settling=False) == fs


def test_initial_turn_keeps_the_existing_threshold():
    g = sg.SpeechGate()
    fs = _frames(3)
    assert g.push(fs[0], 0.44, audible=True) == []
    assert g.push(fs[1], 0.48, audible=True) == []
    assert g.push(fs[2], 0.5, audible=True) == fs
    assert not g.opened_on_sustained_speech


def test_hold_is_bounded_and_keeps_the_newest():
    g = sg.SpeechGate(threshold=0.5, max_hold_s=0.4, release_lead_s=8.0)   # 5 frames
    fs = _frames(8)
    for f in fs[:7]:
        g.push(f, 0.0)
    assert g.dropped == 2
    assert g.push(fs[7], 1.0) == fs[3:8]


def test_summary_says_nothing_was_sent_when_it_never_opened():
    g = sg.SpeechGate()
    for f in _frames(3):
        g.push(f, 0.02)
    assert "nothing sent" in g.summary()
    assert "peak 0.02" in g.summary()


class _Session:
    """Stub ONNX session: probability = mean |x| of the chunk; counts state."""

    def __init__(self):
        self.calls = []

    def run(self, _outs, feeds):
        x = feeds["input"]
        assert x.shape == (1, sg.CHUNK)
        self.calls.append(float(feeds["h"][0, 0, 0]))
        h = feeds["h"] + 1.0     # state must be carried from call to call
        return [np.array([[float(np.abs(x).mean())]]), h, feeds["c"]]


def test_silero_scores_two_chunks_per_frame_and_carries_state():
    sess = _Session()
    v = sg.Silero(sess)
    loud = (np.ones(1280) * 16384).astype(np.int16).tobytes()
    p = v.prob(loud)
    assert abs(p - 0.5) < 1e-3
    v.prob(loud)
    assert sess.calls == [0.0, 1.0, 2.0, 3.0]


def test_a_new_turn_starts_from_clean_state():
    sess = _Session()
    sg.Silero(sess).prob(bytes(2560))
    sess.calls.clear()
    sg.Silero(sess).prob(bytes(2560))
    assert sess.calls[0] == 0.0


def test_private_wake_keeps_weak_onset_at_a_late_confirmation():
    # Measured physical replay. The weak opening syllables are followed by a
    # pause, then the rest of the question reaches the normal threshold late.
    frames = _frames(34)
    baseline = sg.SpeechGate()
    wake = sg.SpeechGate(fresh_private_wake=True)
    early = {5: 0.11, 6: 0.40, 7: 0.35, 8: 0.23, 16: 0.20, 22: 0.22, 31: 0.26, 32: 0.37}
    for index, frame in enumerate(frames[:-1]):
        prob = early.get(index, 0.08)
        assert baseline.push(frame, prob, audible=index in early) == []
        assert wake.push(frame, prob, audible=index in early) == []

    assert baseline.push(frames[-1], 0.51, audible=True) == frames[18:]
    assert wake.push(frames[-1], 0.51, audible=True) == frames[5:]
    assert wake.opened_at == baseline.opened_at == 33


def test_private_wake_does_not_keep_an_unseparated_wake_tail():
    wake = sg.SpeechGate(fresh_private_wake=True)
    frames = _frames(34)
    for index, frame in enumerate(frames[:-1]):
        assert wake.push(frame, 0.41 if index < 8 else 0.08, audible=index < 8) == []

    assert wake.push(frames[-1], 0.60, audible=True) == frames[18:]


def test_private_wake_does_not_replay_old_sounds_at_a_very_late_confirmation():
    wake = sg.SpeechGate(fresh_private_wake=True)
    frames = _frames(50)
    for index, frame in enumerate(frames[:-1]):
        weak = 5 <= index <= 8
        assert wake.push(frame, 0.35 if weak else 0.05, audible=weak) == []

    assert wake.push(frames[-1], 0.60, audible=True) == frames[34:]


def test_weak_private_wake_is_retryable_without_releasing_audio():
    gate = sg.SpeechGate(fresh_private_wake=True)
    # A weak opening, a pause, and a second weak phrase. Neither reaches the
    # unchanged speech gate threshold.
    hits = {8: 0.36, 9: 0.32, 10: 0.47, 11: 0.40, 39: 0.36, 40: 0.39}
    for index, frame in enumerate(_frames(55)):
        assert gate.push(frame, hits.get(index, 0.09), audible=index in hits) == []
    assert gate.weak_speech
    assert not gate.open
    assert gate.push(b"confirmed", 0.51, audible=True)
    assert not gate.weak_speech


def test_a_single_burst_or_silence_does_not_request_a_retry():
    hits = {8: 0.36, 9: 0.32, 10: 0.47, 11: 0.40}
    for observed in (hits, {}):
        gate = sg.SpeechGate(fresh_private_wake=True)
        for index, frame in enumerate(_frames(55)):
            assert gate.push(frame, observed.get(index, 0.09), audible=index in observed) == []
        assert not gate.weak_speech


def test_near_threshold_frame_needs_another_audible_frame_after_the_wake():
    for support in (0, 1):
        private = sg.SpeechGate(fresh_private_wake=True)
        ordinary = sg.SpeechGate()
        hits = {10: 0.49, **({8: 0.32} if support else {})}
        for index, frame in enumerate(_frames(40)):
            for gate in (private, ordinary):
                assert gate.push(frame, hits.get(index, 0.10), audible=index in hits) == []
        assert private.weak_speech == bool(support)
        assert not ordinary.weak_speech


def test_near_threshold_wake_tail_is_not_a_retry_signal():
    gate = sg.SpeechGate(fresh_private_wake=True)
    for index, frame in enumerate(_frames(40)):
        assert gate.push(frame, 0.49 if index < 4 else 0.09, audible=index < 4) == []
    assert not gate.weak_speech
