"""Wake words people reported, replayed through the app's verifier.

The clips are Voice Support's (OHF-Voice/app-voice, ``tests/test_wake_audio.py``
there): wake words its users sent from its debug page, most because it got
them wrong. None of the audio is in git: it is people's voices. Point
``WAKE_AUDIO_DIR`` at that app's ``var/wake-audio`` (default: this one's),
laid out by wake word and by what it really is::

    wake-audio/
      okay-nabu/           any spelling of a wake word the verifier has
        positives/*.wav    the wake word: must be accepted
        negatives/*.wav    not the wake word: must be rejected

The WAVs are 16 kHz, 16-bit, mono, with the satellite's detection 1500 ms in
(Home Assistant hands that app 1.5 s of audio before it) unless a
``<name>.json`` beside one says otherwise: ``{"detection_ms": 2300}``, or
that page's own record of the clip, whose answer then shows beside this one.

Each clip is a call whose pre-roll ends at the detection and whose AGC
capture is the clip (Home Assistant's audio is the stream the satellite
sends; there is no AEC capture), put through ``_verify_wake`` as a call's
is: Kaldi, the retry with a tail, the second opinion and the veto, at the
sensitivity ``WAKE_AUDIO_SENSITIVITY`` names (default balanced). A table of
every clip's verdict is printed at the end (``conftest.py``). These are off
unless asked for, since a clip the verifier still gets wrong fails::

    OPENBLAS_NUM_THREADS=1 WAKE_AUDIO_DIR=<app-voice>/voice_support/var/wake-audio \\
        .venv/bin/python -m pytest -m audio tests/test_wake_audio.py

The verifier's graphs are built the first time in ``var/wake-audio-app``
(``WAKE_AUDIO_DATA`` to keep them elsewhere).
"""

from __future__ import annotations

import asyncio
import json
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.audio

CLIPS_DIR = Path(os.environ.get("WAKE_AUDIO_DIR") or ROOT / "var" / "wake-audio")
DATA_DIR = Path(os.environ.get("WAKE_AUDIO_DATA") or ROOT / "var" / "wake-audio-app")
SENSITIVITY = os.environ.get("WAKE_AUDIO_SENSITIVITY") or "balanced"

POSITIVES = "positives"
NEGATIVES = "negatives"
DETECTION_MS = 1500
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Clip:
    id: str
    """``<wake word>/<positives|negatives>/<name>``, as the test is named."""

    wav: Path
    wake_word: str = ""
    positive: bool = False
    detection_ms: int = DETECTION_MS
    was: str | None = None
    """What Voice Support made of it when it was recorded."""

    problem: str | None = None


def _clip(root: Path, wav: Path) -> Clip:
    parts = wav.relative_to(root).parts
    clip_id = "/".join((*parts[:-1], wav.stem))
    if len(parts) != 3 or parts[1] not in (POSITIVES, NEGATIVES):
        return Clip(clip_id, wav, problem=f"put it in <wake word>/{POSITIVES}/ or <wake word>/{NEGATIVES}/")
    detection_ms, was = DETECTION_MS, None
    sidecar = wav.with_suffix(".json")
    if sidecar.is_file():
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
            start_ms = (record.get("audio") or {}).get("start_ms") or 0
            detection_ms = int(record["detection_ms"]) - int(start_ms)
            was = record.get("outcome")
            if was and record.get("reason"):
                was += f" ({record['reason']})"
        except (OSError, KeyError, TypeError, ValueError) as err:
            return Clip(clip_id, wav, problem=f"{sidecar.name}: {type(err).__name__}: {err}")
    return Clip(clip_id, wav, parts[0].replace("-", "_"), parts[1] == POSITIVES, detection_ms, was)


def _clips(root: Path) -> list[Clip]:
    return [_clip(root, wav) for wav in sorted(root.rglob("*.wav"))] if root.is_dir() else []


def _pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        shape = (wav.getframerate(), wav.getsampwidth(), wav.getnchannels())
        pcm = wav.readframes(wav.getnframes())
    assert shape == (SAMPLE_RATE, 2, 1), f"{path} is {shape}; the verifier takes 16 kHz, 16-bit mono"
    return pcm


def _describe(verdict: Any) -> str:
    said = "accepted" if verdict.accepted else "rejected"
    result = verdict.result
    if verdict.vetoed:
        reason = "vetoed"
    elif verdict.overturned:
        reason = f"overturned_{result.rejected_by}"
    else:
        reason = result.rejected_by
    if reason == "confusable" and result.confusable_words:
        reason += f": '{result.confusable_words}'"
    if verdict.rival is not None:
        reason = f"{reason}, sounds like '{verdict.rival}'"
    return said if reason is None else f"{said} ({reason})"


def _scores(verdict: Any) -> str:
    result = verdict.result
    parts = [
        f"{name} {value:.2f}"
        for name, value in (("prefix", result.lr_prefix), ("last", result.lr_last))
        if isinstance(value, (int, float))
    ]
    if isinstance(result.confusable_margin, (int, float)):
        parts.append(f"rival {result.confusable_margin:.3f}")
    if verdict.ratio is not None:
        parts.append(f"ratio {verdict.ratio:.2f}")
    return ", ".join(parts)


CLIPS = _clips(CLIPS_DIR)
if not CLIPS:
    pytest.skip(f"no wake word audio in {CLIPS_DIR}", allow_module_level=True)


@pytest.fixture(scope="module")
def judge():
    """The app's verifier and second opinion, set up as it sets them up at
    start, once for every clip."""
    from adapt_ctc import CtcModel

    from voice_incubator.server import Call, Options, VoiceIncubatorApp

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    app = VoiceIncubatorApp(Options(data_dir=DATA_DIR, speaker_id=False, threads=2))
    if not app._ctc_dir.is_dir():
        pytest.skip(f"no CTC model in {app._ctc_dir}")
    if hasattr(app, "set_wake_sensitivity"):
        app.set_wake_sensitivity(SENSITIVITY)
    elif SENSITIVITY != "balanced":
        pytest.skip("this version has no wake word sensitivity")
    words = sorted({clip.wake_word for clip in CLIPS if clip.wake_word and app.wake.knows(clip.wake_word)})

    async def replay(clip: Clip, pcm: bytes):
        detection = min(clip.detection_ms * SAMPLE_RATE * 2 // 1000, len(pcm)) & ~1
        call = Call(preroll_bytes=detection, wake_word=clip.wake_word, audio=bytearray(pcm))
        return await app._verify_wake(clip.id, call)

    with asyncio.Runner() as runner:
        app.wake.config = app._verifier_config()
        runner.run(app.wake.start(tuple(words)))
        try:
            app.engine = SimpleNamespace(model=CtcModel(app._ctc_dir, num_threads=2))
            runner.run(app._ensure_ratios())
            yield app, lambda clip, pcm: runner.run(replay(clip, pcm))
        finally:
            runner.run(app.wake.stop())


@pytest.mark.parametrize("clip", CLIPS, ids=[clip.id for clip in CLIPS])
def test_verdict(clip: Clip, judge, record_property) -> None:
    if clip.problem is not None:
        pytest.fail(clip.problem)
    app, run = judge
    if not app.wake.knows(clip.wake_word):
        pytest.fail(f"no verifier for {clip.wake_word!r}")
    verdict = run(clip, _pcm(clip.wav))
    verdict.vetoed = getattr(verdict, "vetoed", False)
    right = verdict.accepted == clip.positive
    record_property(
        "wake_audio",
        {
            "result": "ok" if right else "MISSED" if clip.positive else "FALSE WAKE",
            "clip": clip.id,
            "now": _describe(verdict),
            "scores": _scores(verdict),
            "was": clip.was or "",
        },
    )
    assert right, f"{_describe(verdict)} [{_scores(verdict)}]" + (f"; was {clip.was}" if clip.was else "")
