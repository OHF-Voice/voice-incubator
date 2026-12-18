"""The intercom's relay: what each satellite's microphone sends the other.

Each satellite plays the other through a speaker a few inches from its own
microphones. The XMOS cancels its own echo, but not all of it, and its gain
stage -- which holds still while the speaker plays, so through all of the
intercom -- has the room's noise about as loud as the relay once took a voice
to be. Both ways open, the two make a loop, and a loop with gain squeals. So
the intercom is a speakerphone, one way at a time:

* the band a voice needs and no more (LOW_HZ to HIGH_HZ): the rumble below is
  half of a quiet room's noise, and above is where the echo is cancelled least;
* someone speaking is told from the room by the room: louder (SPEECH) than
  the quietest its microphone has been lately (NOISE_WINDOW) -- not by a fixed
  loudness, which the noise alone met, so that whoever was heard first kept
  the floor without a word and the other was turned down while they spoke;
* whoever speaks has the floor, and the other is turned down (DUCK) until
  the other speaks up over them (BARGE_IN: over how loud they were, which
  falls away once they stop, RELEASE). With nobody speaking for a moment
  (HANG) both are turned down (IDLE): the rooms are heard faintly, and
  neither state leaves the loop the gain to ring;
* a satellite's own speaker is not someone speaking: what a microphone hears
  counts only when it is louder (OVER_ECHO) than what was just played there
  (FAR_HOLD) comes back, as measured while the other spoke (coupling);
* and should it ring all the same (one steady pitch in both microphones,
  HOWL_SECONDS long): both ways are cut until it has died away (SQUELCH), and
  everything not spoken is turned down further (HOWL_STEP) for the rest of
  the intercom.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .protocol import SAMPLE_RATE

LOW_HZ = 250.0
HIGH_HZ = 4000.0
TAPS = 255
"""8 ms late; narrow enough at the low edge to take the rumble out."""

IDLE = 0.18
"""Both sides' gain with nobody speaking: -15 dB each, -30 dB around."""
DUCK = 0.03
"""The gain of the side without the floor: -30 dB."""
ATTACK = 0.005
DECAY = 0.08
"""Seconds for a gain to go all the way up, and down: no click, no lost onset."""

MIN_ACTIVE = 150.0
"""Never someone speaking below this loudness (RMS of 16-bit samples)."""
SPEECH = 2.5
"""How much louder than its room's noise someone speaking is (8 dB)."""
NOISE_WINDOW = 3.0
"""A room's noise: the quietest its microphone was in this many seconds."""
NOISE_SMOOTH = 0.1
NOISE_MEAN = 2.0
"""A room's noise is this much more power, about, than its quietest."""
HANG = 0.8
"""Seconds of nothing said before the floor is free."""
BARGE_IN = 2.0
"""How much louder (6 dB) the other must be to take it sooner."""
RELEASE = 0.3
"""Seconds for the loudness that is measured against to fall by e."""

FAR_HOLD = 0.8
"""How long after a speaker played something its microphone may still hear it:
the way there and back, and the room."""
OVER_ECHO = 2.0
"""How much louder (6 dB) than its speaker's echo a microphone must be."""
COUPLING = 0.5
"""A microphone's loudness for its speaker's, at most: where it starts, ..."""
COUPLING_RANGE = (0.02, 8.0)
COUPLING_RISE = 0.15
COUPLING_FALL = 3.0
"""... and the seconds it takes to follow what is measured: up fast -- an echo
taken for someone speaking takes the floor from whoever is -- and down slowly."""

TONE_FRAME = 512
TONE_MIN_HZ = 700.0
"""A squeal is above the pitch of a voice."""
TONE_SHARE = 0.6
"""A steady pitch: this much of the band's power in one place, ..."""
TONE_DRIFT = 3
"""... which moves no further than this from one look to the next (94 Hz)."""
HOWL_SECONDS = 0.3
"""A squeal: a steady pitch for this long, more than it wasn't."""
SQUELCH = 0.7
"""Seconds both ways stay cut after a squeal: longer than once around."""
HOWL_STEP = 0.25
HOWL_FLOOR = 1 / 64
"""Each squeal leaves a quarter of IDLE and DUCK (-12 dB), down to this much
of them."""


def _kernel() -> np.ndarray:
    n = np.arange(TAPS) - (TAPS - 1) / 2
    low, high = LOW_HZ / SAMPLE_RATE, HIGH_HZ / SAMPLE_RATE
    kernel = (2 * high * np.sinc(2 * high * n) - 2 * low * np.sinc(2 * low * n)) * np.hamming(TAPS)
    # Unity at 1 kHz, the middle of a voice.
    at = np.abs(np.sum(kernel * np.exp(-2j * np.pi * 1000.0 / SAMPLE_RATE * np.arange(TAPS))))
    return (kernel / at).astype(np.float32)


KERNEL = _kernel()
_WINDOW = np.hanning(TONE_FRAME).astype(np.float32)
_BIN_HZ = SAMPLE_RATE / TONE_FRAME
_BAND = slice(int(LOW_HZ / _BIN_HZ), int(HIGH_HZ / _BIN_HZ) + 1)
_TONE_FIRST = int(math.ceil(TONE_MIN_HZ / _BIN_HZ))


@dataclass
class _Side:
    tail: np.ndarray = field(default_factory=lambda: np.zeros(TAPS - 1, dtype=np.float32))
    """The last samples, for the filter to carry on from."""
    gain: float = IDLE
    clock: float = 0.0
    """Seconds of its microphone relayed."""
    power: float | None = None
    """Its loudness squared, smoothed (NOISE_SMOOTH): what the noise is the
    least of."""
    quiet: deque[tuple[float, float]] = field(default_factory=deque)
    """(when, power), rising: the first is the least in NOISE_WINDOW."""
    spoke: float = -math.inf
    """When it last spoke, having the floor."""
    level: float = 0.0
    """How loud it has been: at once up, slowly down (RELEASE)."""
    played: deque[tuple[float, float]] = field(default_factory=deque)
    """(when, loudness) of what its speaker was sent, falling: the first is
    the loudest in FAR_HOLD."""
    coupling: float = COUPLING
    frame: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    """What of its microphone has not been looked at for a steady pitch yet."""
    tone_bin: int = -1
    tone_seconds: float = 0.0
    """The pitch its microphone has held, and for how long."""
    tonal: bool = False
    """Whether it held one when last looked at."""

    @property
    def noise(self) -> float:
        return math.sqrt(self.quiet[0][1]) if self.quiet else 0.0

    def hear(self, rms: float, seconds: float) -> None:
        """Follow its room's noise."""
        power = rms * rms
        if self.power is None:
            self.power = power
        else:
            self.power += (power - self.power) * min(1.0, seconds / NOISE_SMOOTH)
        while self.quiet and self.quiet[-1][1] >= self.power:
            self.quiet.pop()
        self.quiet.append((self.clock, self.power))
        while self.quiet[0][0] < self.clock - NOISE_WINDOW:
            self.quiet.popleft()

    def play(self, when: float, rms: float) -> None:
        while self.played and self.played[-1][1] <= rms:
            self.played.pop()
        self.played.append((when, rms))

    def far(self, now: float) -> float:
        """The loudest its speaker was sent lately."""
        while self.played and self.played[0][0] < now - FAR_HOLD:
            self.played.popleft()
        return self.played[0][1] if self.played else 0.0

    def howls(self, y: np.ndarray) -> bool:
        """Whether its microphone has held one pitch for HOWL_SECONDS."""
        self.frame = np.concatenate([self.frame, y])
        howl = False
        while len(self.frame) >= TONE_FRAME:
            frame, self.frame = self.frame[:TONE_FRAME], self.frame[TONE_FRAME:]
            spectrum = np.abs(np.fft.rfft(frame * _WINDOW)) ** 2
            band = float(spectrum[_BAND].sum())
            peak = _TONE_FIRST + int(np.argmax(spectrum[_TONE_FIRST : _BAND.stop]))
            share = float(spectrum[peak - 1 : peak + 2].sum()) / band if band > 0 else 0.0
            loud = band > 0 and math.sqrt(float(np.mean(frame * frame))) > max(MIN_ACTIVE, 1.5 * self.noise)
            self.tonal = loud and share >= TONE_SHARE
            if self.tonal and self.tone_seconds > 0.0 and abs(peak - self.tone_bin) > TONE_DRIFT:
                self.tone_seconds = 0.0  # another pitch: a voice, a tune
            if self.tonal:
                self.tone_bin = peak
                self.tone_seconds += TONE_FRAME / SAMPLE_RATE
                howl = howl or self.tone_seconds >= HOWL_SECONDS
            else:
                self.tone_seconds = max(0.0, self.tone_seconds - TONE_FRAME / SAMPLE_RATE)
        return howl

    def no_tone(self) -> None:
        self.tone_seconds = 0.0
        self.tonal = False
        self.frame = self.frame[:0]


@dataclass
class Duplex:
    sides: dict[str, _Side] = field(default_factory=dict)
    floor: str | None = None
    """Who is speaking, the other turned down; None: nobody."""
    trim: float = 1.0
    """What squeals have left of IDLE and DUCK."""
    squelched: float = -math.inf
    """Until when both ways are cut, after a squeal."""
    howls: int = 0

    def relay(self, side: str, other: str, pcm: bytes) -> bytes:
        """``side``'s microphone (16-bit PCM), as ``other`` should play it."""
        own, theirs = self.sides.setdefault(side, _Side()), self.sides.setdefault(other, _Side())
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if not len(x):
            return pcm
        joined = np.concatenate([own.tail, x])
        y = np.convolve(joined, KERNEL, mode="valid")
        own.tail = joined[-(TAPS - 1) :]

        seconds = len(y) / SAMPLE_RATE
        own.clock += seconds
        now = own.clock
        rms = float(np.sqrt(np.mean(y * y)))
        own.hear(rms, seconds)
        own.level = max(rms, own.level * math.exp(-seconds / RELEASE))

        # Its own speaker in its microphone: how much, over the room's noise,
        # while it is not the one speaking.
        far = own.far(now)
        if self.floor != side and far >= MIN_ACTIVE:
            echo = math.sqrt(max(0.0, rms * rms - NOISE_MEAN * own.noise * own.noise))
            ratio = min(max(echo / far, COUPLING_RANGE[0]), COUPLING_RANGE[1])
            pace = COUPLING_RISE if ratio > own.coupling else COUPLING_FALL
            own.coupling += (ratio - own.coupling) * min(1.0, seconds / pace)

        if (
            own.howls(y)
            and now >= self.squelched
            # Around the loop, not a whistle in one room.
            and theirs.tone_seconds >= HOWL_SECONDS / 2
            and abs(theirs.tone_bin - own.tone_bin) <= TONE_DRIFT
        ):
            self.howls += 1
            self.trim = max(HOWL_FLOOR, self.trim * HOWL_STEP)
            self.squelched = now + SQUELCH
            self.floor = None
            own.no_tone()
            theirs.no_tone()
        if now < self.squelched:
            target = 0.0
        else:
            if self.floor is not None and now - self.sides[self.floor].spoke > HANG:
                self.floor = None
            speaking = (
                not own.tonal
                and rms > max(MIN_ACTIVE, SPEECH * own.noise)
                and (self.floor == side or rms > OVER_ECHO * own.coupling * far)
            )
            if speaking and (self.floor != other or rms > BARGE_IN * theirs.level):
                self.floor = side
                own.spoke = now
            target = 1.0 if self.floor == side else (DUCK if self.floor == other else IDLE) * self.trim

        # To the new gain at its own pace, from wherever the last chunk left it.
        pace = ATTACK if target > own.gain else DECAY
        steps = np.arange(1, len(y) + 1, dtype=np.float32) / (pace * SAMPLE_RATE)
        gains = own.gain + np.sign(target - own.gain) * steps
        gains = np.minimum(gains, target) if target > own.gain else np.maximum(gains, target)
        y *= gains
        own.gain = float(gains[-1])

        theirs.play(now, float(np.sqrt(np.mean(y * y))))
        return np.clip(np.round(y), -32768, 32767).astype("<i2").tobytes()
