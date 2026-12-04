"""
Speech gate — a voice turn's audio reaches Home Assistant only once somebody
is actually speaking.

Why: Whisper does not return nothing for non-speech. A wake with nobody
talking after it — a false wake over music, or a person who changed their
mind — streamed ducked-music residue to HA, whose VAD engaged on it, and
Whisper transcribed it as "Thank you. Thank you." The assistant then answered
("you're very welcome") a question nobody asked. Measured 2026-09-22 on VVV:
four such turns in eight minutes over music.

HA's own VAD cannot be the gate, because it is what engaged. The RMS check
in `_stream_mic_audio` cannot either: residue is by definition above the
room's floor. Silero VAD separates the two cleanly on the recordings we have
— every real utterance peaked 0.72-1.00, both silent turns 0.02-0.03 — and
costs ~0.4ms per 80ms frame. The model ships inside openwakeword, which the
controller already carries, so nothing new is distributed.

The gate HOLDS audio rather than dropping it. Once a frame scores at the
threshold, the held audio is released in order ahead of it. That matters:
HA's microVAD spends its first 760ms returning a -1 sentinel, and trimming
the lead-in to a short preroll would eat the start of short commands ("stop")
— the failure `ha_vad_stalled_verdict` exists for. If the gate never opens,
nothing is sent and the turn ends on the ordinary no-speech timeout.

But only the last RELEASE_LEAD_S of it. Released whole, a late opening hands
HA everything at once: whatever loud non-speech led the turn (a barge's reply
tail and wake word tail), then the pause before the command. HA's segmenter
reads that as a command followed by silence and ends the turn before the
real command, so STT transcribes the residue. C95 2026-11-19: barge, 1.5s
pause, gate opened at +1840ms, HA ended 67ms later on "Yeah."; HA 2026.11.2's
vad.py with pymicro-vad 1.0.1 over the saved turn ends it at 1.89s, and
with only the last 1.0-1.2s released it is still listening. A gate that
opens within RELEASE_LEAD_S of the start (a command run on from the wake
word) still sends everything.

A fresh private wake can retain an earlier audible phrase separated from
the wake tail by a quiet gap. Retention is capped at 3.2 seconds. Only the
ordinary speech confirmation can release that audio.

Lives on the controller, not the device, so it covers both listening modes,
every trigger (wake, button, follow-up) and any board built against the wire
spec. Privacy is unaffected: this runs after the Echo's own gate has opened.

Fails open. Without the model the turn streams exactly as before.

`SpeechGate` is pure and tested; `Silero` needs onnxruntime and is not.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import deque

import numpy as np

log = logging.getLogger("echomuse")

# Silero's usual operating point. Speech measured 0.72-1.00, non-speech
# 0.02-0.03, so this is not a tight call on the data we have.
THRESHOLD = 0.5
# In a follow-up, short phrases can stay just below the ordinary threshold.
# Accept two adjacent frames at a lower score only when both are audible
# above the room's measured noise floor.
FOLLOW_UP_THRESHOLD = 0.36
FOLLOW_UP_FRAMES = 2
# An isolated speech-like frame can arrive as the mic resumes after playback.
# Use the same sustained test briefly, including for scores above THRESHOLD.
FOLLOW_UP_SETTLE_S = 0.6

# Bound on held audio. The no-speech timeout ends a turn after 5s of audio
# with no speech, so this is only reached if that stops being true; keeping
# the newest audio is right then, since speech onset is at the end.
MAX_HOLD_S = 8.0
# How much held audio goes out ahead of the opening frame. Above HA's 760ms
# microVAD warm-up plus its 0.3s speech_seconds, so a short command's onset
# that Silero scored under the bar still reaches HA after the warm-up. Older
# held audio scored as non-speech for over a second; it is residue or pause.
RELEASE_LEAD_S = 1.2
FRAME_S = 0.08

# A fresh on-device wake can leave early syllables below the opening threshold.
# Look for them after the wake tail's quiet gap, and retain them only after
# the ordinary speech detector confirms the turn.
WAKE_LEAD_MAX_FRAMES = 40
WAKE_ONSET_WINDOW_FRAMES = 15
WAKE_TAIL_FRAMES = 4
WAKE_QUIET_FRAMES = 3
WAKE_SYLLABLE_FRAMES = 3
WAKE_SYLLABLE_CONFIDENCE = 0.32
RETRY_SYLLABLE_CONFIDENCE = 0.35
RETRY_PEAK = 0.45
RETRY_NEAR_THRESHOLD = 0.48
RETRY_SUPPORT_FRAMES = 5
RETRY_SUPPORT_CONFIDENCE = 0.30

# 640 samples (40ms) per model call, two per 80ms frame. The frame's
# probability is their mean, which is how openwakeword's wrapper scores and
# what the thresholds above were measured with.
CHUNK = 640


class SpeechGate:
    """Holds a turn's frames until one scores as speech, then passes the
    last RELEASE_LEAD_S of them and everything after."""

    def __init__(self, threshold: float = THRESHOLD, max_hold_s: float = MAX_HOLD_S,
                 release_lead_s: float = RELEASE_LEAD_S, *, follow_up: bool = False,
                 fresh_private_wake: bool = False):
        self.threshold = threshold
        self.follow_up = follow_up
        self.fresh_private_wake = fresh_private_wake and not follow_up
        self._wake_onset = None
        self._wake_quiet = self._wake_audible = self._wake_confident = 0
        self._retry_quiet = self._retry_adjacent = 0
        self._retry_votes = deque(maxlen=RETRY_SUPPORT_FRAMES)
        self._retry_near_threshold = False
        self._audible_frames = 0
        self.opened_on_sustained_speech = False
        self._held: deque[bytes] = deque(maxlen=max(1, int(max_hold_s / FRAME_S)))
        self._lead = max(0, round(release_lead_s / FRAME_S))
        self.trimmed = 0         # held frames not released when it opened
        self.open = False
        self.peak = 0.0          # highest probability seen while held
        self.frames_seen = 0
        self.opened_at = -1      # frame index that opened it, -1 if never
        self.dropped = 0         # frames pushed out of a full hold

    def push(self, frame: bytes, prob: float, *, audible: bool = False,
             settling: bool = False) -> list[bytes]:
        """Take one frame and its speech probability; return what may be sent."""
        self.frames_seen += 1
        if self.open:
            return [frame]
        self.peak = max(self.peak, prob)
        if len(self._held) == self._held.maxlen:
            self.dropped += 1
        self._held.append(frame)
        if self.fresh_private_wake and self.frames_seen > WAKE_TAIL_FRAMES and not self._retry_near_threshold:
            self._retry_votes.append(audible and prob >= RETRY_SUPPORT_CONFIDENCE)
            self._retry_near_threshold = audible and prob >= RETRY_NEAR_THRESHOLD and sum(self._retry_votes) >= 2
        if self.fresh_private_wake and self._wake_onset is None and self.frames_seen <= WAKE_ONSET_WINDOW_FRAMES:
            self._note_wake_onset(prob, audible)
        elif self._wake_onset is not None and self._retry_adjacent < 2:
            self._note_retry_burst(prob, audible)
        if prob < self.threshold or (self.follow_up and settling):
            if self.follow_up and audible and prob >= FOLLOW_UP_THRESHOLD:
                self._audible_frames += 1
            else:
                self._audible_frames = 0
            if self._audible_frames < FOLLOW_UP_FRAMES:
                return []
            self.opened_on_sustained_speech = True
        self.open = True
        self.opened_at = self.frames_seen - 1
        out = list(self._held)
        self._held.clear()
        keep = self._lead + 1            # the lead plus the opening frame
        self.trimmed = max(0, len(out) - keep)
        if self._wake_onset is not None and self.frames_seen - self._wake_onset <= WAKE_LEAD_MAX_FRAMES:
            onset_in_buffer = max(0, self._wake_onset - self.dropped)
            self.trimmed = min(self.trimmed, onset_in_buffer)
        return out[self.trimmed:]

    def _note_wake_onset(self, prob: float, audible: bool) -> None:
        if not audible:
            self._wake_quiet += 1
            self._wake_audible = self._wake_confident = 0
            return

        gap_after_wake = self.frames_seen > WAKE_TAIL_FRAMES and self._wake_quiet >= WAKE_QUIET_FRAMES
        self._wake_quiet = 0
        if not (self._wake_audible or gap_after_wake):
            return

        self._wake_audible += 1
        if prob >= WAKE_SYLLABLE_CONFIDENCE:
            self._wake_confident += 1
        if self._wake_audible >= WAKE_SYLLABLE_FRAMES and self._wake_confident >= 2:
            self._wake_onset = self.frames_seen - self._wake_audible

    def _note_retry_burst(self, prob: float, audible: bool) -> None:
        if not audible:
            self._retry_quiet += 1
            self._retry_adjacent = 0
            return
        if prob >= RETRY_SYLLABLE_CONFIDENCE and (self._retry_quiet >= WAKE_QUIET_FRAMES or self._retry_adjacent):
            self._retry_adjacent += 1
        else:
            self._retry_adjacent = 0
        self._retry_quiet = 0

    @property
    def weak_speech(self) -> bool:
        """A fresh wake with enough probable speech to ask for a repeat."""
        separated_bursts = self._retry_adjacent >= 2 and self.peak >= RETRY_PEAK
        return not self.open and (separated_bursts or self._retry_near_threshold)

    def summary(self) -> str:
        """One clause for the turn log: what the gate did."""
        if self.open:
            trimmed = (f", first {self.trimmed * FRAME_S * 1000:.0f}ms not sent"
                       if self.trimmed else "")
            sustained = ", sustained follow-up speech" if self.opened_on_sustained_speech else ""
            return (f"opened at frame {self.opened_at} "
                    f"(+{self.opened_at * FRAME_S * 1000:.0f}ms){trimmed}{sustained}")
        return (f"never opened: {self.frames_seen} frames held, "
                f"peak {self.peak:.2f} < {self.threshold:.2f}, nothing sent to HA")


_lock = threading.Lock()
_session = None
_load_failed = False


def _model_path() -> str | None:
    override = os.environ.get("SPEECH_GATE_MODEL")
    if override:
        return override
    # Located, never imported: see em_oww_models.resources_dir.
    import em_oww_models
    d = em_oww_models.resources_dir()
    return str(d / "silero_vad.onnx") if d else None


def _get_session():
    """The shared inference session, loaded once. None if unavailable."""
    global _session, _load_failed
    with _lock:
        if _session is not None or _load_failed:
            return _session
        path = _model_path()
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            _session = ort.InferenceSession(path, sess_options=opts,
                                            providers=["CPUExecutionProvider"])
            log.info(f"Speech gate: Silero VAD loaded ({path})")
        except Exception as e:
            _load_failed = True
            log.warning(f"Speech gate unavailable ({e}) — turns stream ungated")
        return _session


class Silero:
    """Per-turn Silero state over the shared session. Not thread-safe: one
    turn scores its frames in order, one at a time."""

    def __init__(self, session):
        self._sess = session
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)

    def prob(self, frame: bytes) -> float:
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32767.0
        ps = []
        for i in range(0, len(x) - CHUNK + 1, CHUNK):
            out, self._h, self._c = self._sess.run(
                None, {"input": x[None, i:i + CHUNK], "h": self._h,
                       "c": self._c, "sr": self._sr})
            ps.append(float(out[0][0]))
        return float(np.mean(ps)) if ps else 0.0


def new_turn() -> Silero | None:
    """A scorer for one turn, or None if the model is unavailable."""
    sess = _get_session()
    return Silero(sess) if sess is not None else None
