"""Where the command starts: after the wake word, as Kaldi aligned it --
unless Kaldi refused it and the ratio overturned that, when its alignment
can end inside the wake word. And where an STT entity starts hearing it:
where the CTC head ends the wake phrase, as Voice Support places it."""

from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace

import pytest

from voice_incubator.protocol import BYTE_RATE
from voice_incubator.server import Call, VoiceIncubatorApp, WakeVerdict
from voice_incubator.wake import VerifyResult

PREROLL = int(1.5 * BYTE_RATE)


def placed(split: float, accepted: bool, overturned: bool = False, offset: int = 0) -> float:
    call = Call(preroll_bytes=PREROLL, wake_word="okay_nabu")
    result = VerifyResult("okay_nabu", accepted=accepted, rejected_by=None if accepted else "prefix", split=split)
    verdict = WakeVerdict(accepted or overturned, result, offset, overturned=overturned)
    VoiceIncubatorApp._place_split(call, verdict)  # pylint: disable=protected-access
    return call.split_bytes / BYTE_RATE


def test_after_the_wake_word():
    assert placed(1.44, accepted=True) == 1.44
    assert placed(1.2, accepted=True) == 1.2  # as Kaldi aligned it
    assert placed(0.3, accepted=True, offset=PREROLL // 2) == 1.05  # the retry's window, later


def test_an_overturned_rejection_starts_at_the_detection():
    # "okay nabu, turn on overhead light", fired early: Kaldi put the wake
    # word's end at 1.17 s and refused it; overturned, the command began with
    # "bu" ("Able to turn on overhead light?").
    assert placed(1.17, accepted=False, overturned=True) == 1.5
    assert placed(1.6, accepted=False, overturned=True) == 1.6  # its end, when later


class Placer:
    """The engine's place_stt, as told: the CTC head's end ``ctc``, never
    before 20 ms after Kaldi's end (Engine.place_stt)."""

    def __init__(self, ctc: float) -> None:
        self.ctc = ctc
        self.asked: list[tuple[float, float, float]] = []

    def place_stt(self, audio, detection, kaldi_end, phrases=None):
        self.asked.append((len(audio) / 16000, detection, kaldi_end))
        return max(self.ctc, kaldi_end + 0.02), "okay nabu"


def stt_start(
    split: float, ctc: float, accepted: bool = True, overturned: bool = False, aec_preroll: int = 0,
) -> tuple[float, Placer]:
    call = Call(preroll_bytes=PREROLL, wake_word="okay_nabu")
    call.audio = bytearray(PREROLL + BYTE_RATE)  # a second past the detection
    if aec_preroll:
        call.aec_preroll_bytes = aec_preroll
        call.aec = bytearray(aec_preroll + BYTE_RATE)
    result = VerifyResult("okay_nabu", accepted=accepted, rejected_by=None if accepted else "prefix", split=split)
    verdict = WakeVerdict(accepted or overturned, result, overturned=overturned)
    placer = Placer(ctc)
    app = SimpleNamespace(
        engine=placer,
        wake_words=SimpleNamespace(phrases=lambda word: ("okay nabu",)),
        _kaldi_end=VoiceIncubatorApp._kaldi_end,  # pylint: disable=protected-access
    )
    app._audio_through = MethodType(VoiceIncubatorApp._audio_through, app)  # pylint: disable=protected-access
    start = asyncio.run(VoiceIncubatorApp._place_stt(app, call, verdict, aec_preroll > 0))  # pylint: disable=protected-access
    return start / BYTE_RATE, placer


def test_speech_to_text_starts_where_the_wake_phrase_ends():
    # Where the CTC head ends the wake phrase, reading from 1.5 s before the
    # detection to 0.3 s past it.
    start, placer = stt_start(1.44, ctc=1.52)
    assert start == 1.52 and placer.asked == [(1.8, 1.5, 1.44)]
    # Never before Kaldi's end: the end of "Nabu" was heard as a word.
    assert stt_start(1.44, ctc=1.3)[0] == 1.46
    # The AEC capture, when that is what the entity hears: placed in it, and
    # its start given on the AGC capture's timeline. Its pre-roll is 0.1 s
    # longer, and it runs 905 samples ahead.
    start, placer = stt_start(1.44, ctc=1.65, aec_preroll=PREROLL + BYTE_RATE // 10)
    shift = 0.1 - 905 / 16000
    assert placer.asked == [(1.9, 1.6, pytest.approx(1.44 + shift))]
    assert start == pytest.approx(1.65 - shift, abs=1 / 16000)


def test_after_an_overturned_rejection_no_more_than_300_ms_before_the_detection():
    # Kaldi's end is from the alignment it refused, inside the wake word: the
    # split waits for the detection, speech-to-text starts 0.3 s before it.
    assert placed(1.17, accepted=False, overturned=True) == 1.5
    start, placer = stt_start(1.17, ctc=1.0, accepted=False, overturned=True)
    assert start == 1.2 and placer.asked[0][2] == 1.17  # Kaldi's own end, not the split
    # Placed later than that: as placed.
    assert stt_start(1.17, ctc=1.48, accepted=False, overturned=True)[0] == 1.48
    # A wake word Kaldi accepted has no such floor.
    assert stt_start(1.0, ctc=0.9)[0] == 1.02
