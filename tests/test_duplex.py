"""The intercom's relay: one way at a time, and no squeal between two
satellites -- with rooms as loud as the Voice PE's microphones have them."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from voice_incubator.duplex import DUCK, HANG, IDLE, KERNEL, TAPS, Duplex

RATE = 16000
CHUNK = 512
NOISE = 600.0
"""A quiet room on the Voice PE's first capture (RMS): its gain stage has it
louder than the 400 the relay once took for someone speaking."""


def room(seconds: float, seed: int, level: float = NOISE) -> np.ndarray:
    """A room's noise: half of it rumble, as measured."""
    n = int(RATE * seconds)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    x = np.fft.irfft(spectrum * (1 / np.sqrt(1 + (hz / 150) ** 2) + 0.25 / np.sqrt(1 + (hz / 2000) ** 2)), n)
    return x / np.sqrt(np.mean(x * x)) * level


def voice(seconds: float, level: float, pitch: float = 130.0) -> np.ndarray:
    """Something like speech: a pitch and its overtones, in syllables."""
    t = np.arange(int(RATE * seconds)) / RATE
    x = sum(np.sin(2 * np.pi * pitch * k * t + k) / (1 + abs(k * pitch - 700) / 400) for k in range(1, 24))
    x = x * (0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t - 1.0)) ** 2
    return x / np.sqrt(np.mean(x * x)) * level


def at(x: np.ndarray, start: float, total: float) -> np.ndarray:
    """``x`` from ``start`` seconds on, in ``total`` seconds of nothing."""
    out = np.zeros(int(RATE * total))
    out[int(RATE * start) : int(RATE * start) + len(x)] = x
    return out


def loudness(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def intercom(near: dict[str, np.ndarray], coupling: float = 0.0, resonant: bool = False):
    """Two rooms through the relay: each microphone hears its room and, 180 ms
    late, ``coupling`` times what its speaker plays -- ``resonant``: most of
    it at one pitch, as what an echo canceller leaves is. Returns the relay,
    and for each chunk who had the floor, each side's gain and each
    microphone's loudness."""
    duplex = Duplex()
    noise = {"a": room(len(near["a"]) / RATE, 1), "b": room(len(near["b"]) / RATE, 2, 0.85 * NOISE)}
    late = {side: np.zeros(int(0.18 * RATE)) for side in "ab"}
    playing = {side: np.zeros(CHUNK) for side in "ab"}
    # A resonance at 2.9 kHz, unity at its peak.
    w, alpha = 2 * np.pi * 2900.0 / RATE, np.sin(2 * np.pi * 2900.0 / RATE) / 24
    b, a = np.array([alpha, 0, -alpha]) / (1 + alpha), np.array([1 + alpha, -2 * np.cos(w), 1 - alpha]) / (1 + alpha)
    state = {side: np.zeros(2) for side in "ab"}
    floor, gains, heard = [], {"a": [], "b": []}, {"a": [], "b": []}
    for i in range(0, len(near["a"]) - CHUNK + 1, CHUNK):
        played = {}
        for side, other in (("a", "b"), ("b", "a")):
            late[side] = np.concatenate([late[side], playing[side]])
            echo, late[side] = late[side][:CHUNK], late[side][CHUNK:]
            if resonant:
                peak, state[side] = lfilter(b, a, echo, zi=state[side])
                echo = peak + 0.3 * echo
            mic = np.clip(near[side][i : i + CHUNK] + noise[side][i : i + CHUNK] + coupling * echo, -23000, 23000)
            out = duplex.relay(side, other, np.round(mic).astype("<i2").tobytes())
            played[other] = np.frombuffer(out, dtype="<i2").astype(np.float64)
            heard[side].append(loudness(mic))
            gains[side].append(duplex.sides[side].gain)
        playing = played
        floor.append(duplex.floor)
    return duplex, floor, {s: np.array(g) for s, g in gains.items()}, {s: np.array(h) for s, h in heard.items()}


def chunks(start: float, end: float) -> slice:
    return slice(int(start * RATE / CHUNK), int(end * RATE / CHUNK))


def test_the_voice_band_and_nothing_outside():
    def gain(hz: float) -> float:
        return float(np.abs(np.sum(KERNEL * np.exp(-2j * np.pi * hz / RATE * np.arange(TAPS)))))

    assert 0.9 < gain(500) < 1.1 and 0.9 < gain(1000) < 1.1 and 0.9 < gain(3000) < 1.1
    assert gain(6000) < 0.01  # where the echo is cancelled least
    assert gain(60) < 0.05  # the rumble


def test_a_rooms_noise_is_not_someone_speaking():
    silence = np.zeros(RATE * 8)
    duplex, floor, gains, _ = intercom({"a": silence, "b": silence})
    # Nobody has the floor for being heard first: both rooms are faint.
    assert set(floor) == {None}
    assert np.allclose(gains["a"], IDLE) and np.allclose(gains["b"], IDLE)
    assert duplex.howls == 0


def test_whoever_speaks_is_heard_and_the_other_turned_down():
    near = {"a": at(voice(4.0, 4000), 2.0, 14.0), "b": at(voice(4.0, 3000, pitch=210.0), 8.0, 14.0)}
    _, floor, gains, _ = intercom(near)
    speaking_a, speaking_b = chunks(2.2, 6.0), chunks(8.2, 12.0)
    assert floor[speaking_a] == ["a"] * len(floor[speaking_a])
    assert gains["a"][speaking_a].min() == 1.0
    assert np.allclose(gains["b"][speaking_a], DUCK)
    # Nothing said for a moment: the floor is free, both rooms faint again.
    free = chunks(6.0 + HANG + 0.3, 7.9)
    assert set(floor[free]) == {None}
    assert np.allclose(gains["a"][free], IDLE) and np.allclose(gains["b"][free], IDLE)
    # And the other's turn.
    assert floor[speaking_b] == ["b"] * len(floor[speaking_b])
    assert gains["b"][speaking_b].min() == 1.0
    assert np.allclose(gains["a"][speaking_b], DUCK)


def test_a_voice_across_the_room_is_heard():
    # Not much over the noise -- and never over twice what the other room's
    # noise came to, which is what the floor once took.
    near = {"a": at(voice(4.0, 1500), 2.0, 8.0), "b": np.zeros(RATE * 8)}
    _, floor, gains, _ = intercom(near)
    speaking = chunks(2.3, 6.0)
    assert floor[speaking].count("a") > 0.95 * len(floor[speaking])
    assert np.median(gains["a"][speaking]) == 1.0


def test_a_speakers_echo_is_not_someone_speaking():
    # The bedroom's microphone hears the kitchen from its own speaker, twice
    # as loud as it was sent: the kitchen keeps the floor.
    near = {"a": at(voice(6.0, 4000), 2.0, 10.0), "b": np.zeros(RATE * 10)}
    duplex, floor, gains, _ = intercom(near, coupling=2.0)
    speaking = chunks(2.5, 8.0)
    assert floor[speaking].count("a") > 0.95 * len(floor[speaking])
    assert np.median(gains["b"][speaking]) <= DUCK
    assert duplex.howls == 0


def test_speaking_up_over_them():
    near = {"a": at(voice(6.0, 2500), 2.0, 10.0), "b": at(voice(3.0, 12000, pitch=210.0), 4.0, 10.0)}
    _, floor, gains, _ = intercom(near)
    assert floor[chunks(2.3, 3.9)].count("a") > 0.95 * len(floor[chunks(2.3, 3.9)])
    over = chunks(4.3, 6.9)
    assert floor[over].count("b") > 0.9 * len(floor[over])
    assert np.median(gains["a"][over]) <= DUCK


def test_a_squeal_is_cut_and_stays_away():
    # Echo enough that the faint rooms alone ring: twice around is more.
    silence = np.zeros(RATE * 20)
    near = {"a": silence + at(voice(4.0, 4000), 12.0, 20.0), "b": silence}
    duplex, floor, gains, heard = intercom(near, coupling=6.0, resonant=True)
    assert duplex.howls >= 1 and duplex.trim < 1.0
    # Both ways were cut, ...
    assert (gains["a"] == 0.0).any() and (gains["b"] == 0.0).any()
    # ... it is gone -- the rooms are as quiet as they are -- ...
    after = chunks(8.0, 11.5)
    assert heard["a"][after].max() < 1.5 * NOISE and heard["b"][after].max() < 1.5 * NOISE
    # ... and someone speaking is heard as before, without bringing it back.
    speaking = chunks(12.3, 16.0)
    assert floor[speaking].count("a") > 0.95 * len(floor[speaking])
    assert np.median(gains["a"][speaking]) == 1.0
    quiet = chunks(16.0 + HANG + 1.0, 20.0)  # its echo in the other room over
    assert heard["a"][quiet].max() < 1.5 * NOISE and heard["b"][quiet].max() < 1.5 * NOISE


def test_a_whistle_in_one_room_is_not_a_squeal():
    t = np.arange(RATE * 2) / RATE
    near = {"a": at(3000 * np.sin(2 * np.pi * 1800.0 * t), 2.0, 6.0), "b": np.zeros(RATE * 6)}
    duplex, _, gains, _ = intercom(near)
    assert duplex.howls == 0 and duplex.trim == 1.0
    assert gains["a"].min() > 0.0 and gains["b"].min() > 0.0
