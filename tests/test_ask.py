"""Home Assistant's questions (the integration's ask_question): every way a
question ends gives Home Assistant one result, and only one. Without the
models: the app's request handling on its own (the whole of it on recorded
calls is in test_app.py's follow-up turns)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from voice_incubator.follow_up import FollowUp
from voice_incubator.server import VoiceIncubatorApp


class Results:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str | None, str | None]] = []

    async def request_result(self, request_id, text=None, error=None):
        self.sent.append((request_id, text, error))


def _app(sessions=None) -> VoiceIncubatorApp:
    app = VoiceIncubatorApp.__new__(VoiceIncubatorApp)
    app._asks = {}
    app._tasks = set()
    app.integration = Results()
    app.sessions = sessions or {}
    return app


def _asked(request_id: str = "r1") -> FollowUp:
    return FollowUp("ask", "Close it?", None, None, request_id=request_id)


def test_resolved_once():
    async def run():
        app = _app()
        app._asks["r1"] = "sat"
        asked = _asked()
        app._resolve_ask(asked, text="yes")
        app._resolve_ask(asked, error="failed")  # the call's end, after the answer
        await asyncio.sleep(0)
        assert app.integration.sent == [("r1", "yes", None)] and not app._asks

    asyncio.run(run())


def test_only_home_assistants_questions():
    async def run():
        app = _app()
        app._resolve_ask(FollowUp("agent", "Anything else?", None, None))
        app._resolve_ask(None)
        app._resolve_ask(_asked("unknown"))
        await asyncio.sleep(0)
        assert app.integration.sent == []

    asyncio.run(run())


def test_cancel_stops_listening():
    async def run():
        asked = _asked()
        session = SimpleNamespace(follow_up=asked)
        app = _app({"sat": session})
        app._asks["r1"] = "sat"
        app._on_request({"request_id": "r1", "kind": "cancel"})
        assert session.follow_up is None and not app._asks
        app._resolve_ask(asked, text="yes")  # too late: Home Assistant has stopped waiting
        await asyncio.sleep(0)
        assert app.integration.sent == []

    asyncio.run(run())


def test_satellite_not_connected_or_unable():
    async def run():
        unable = SimpleNamespace(writer=object(), device=SimpleNamespace(listen=False))
        app = _app({"old": unable})
        await app.ask("missing", "r1", "Close it?")
        await app.ask("old", "r2", "Close it?")
        app._on_request({"request_id": "r3", "kind": "dance"})
        await asyncio.sleep(0)
        assert [(r, e) for r, _t, e in app.integration.sent] == [
            ("r1", "satellite not connected"),
            ("r2", "satellite firmware cannot listen for an answer"),
            ("r3", "unknown request: dance"),
        ]
        assert not app._asks

    asyncio.run(run())


def test_a_second_question_waits_for_the_first_answer():
    session = SimpleNamespace(follow_up=_asked())
    assert VoiceIncubatorApp._awaiting(session)
    session.follow_up.told -= 60  # never started listening: no longer waited for
    assert not VoiceIncubatorApp._awaiting(session)
    session.follow_up = None
    assert not VoiceIncubatorApp._awaiting(session)



def _asking(monkeypatch, said: list[str], hung_up: list[str], on_cue=None):
    """An app whose satellite says questions (into ``said``), plays the
    listening sound (``on_cue`` meanwhile) and hangs up (into ``hung_up``)."""
    import voice_incubator.server as server  # pylint: disable=import-outside-toplevel

    session = SimpleNamespace(
        writer=object(), device=SimpleNamespace(listen=True), announcements=asyncio.Lock(), follow_up=None,
        call=None, ringing=None, intercom=None, announcing_now=None, satellite="sat",
    )

    class Cues:  # the listening sound takes a moment to play
        def __init__(self, *args) -> None:
            pass

        async def sound(self, name) -> None:
            if on_cue is not None:
                on_cue(session)
            await asyncio.sleep(0.05)

        async def stop(self, close=False) -> None:
            pass

    monkeypatch.setattr(server, "Cues", Cues)
    app = _app({"sat": session})
    app.calls = SimpleNamespace(
        begin=lambda kind, satellite: SimpleNamespace(id=kind, stage=lambda *a, **k: None),
        finish=lambda *a, **k: None,
    )
    app.satellite = lambda key: SimpleNamespace(
        as_dict=dict, settings={"sounds": True, "instrument": None, "pitch": 0}, night=False
    )
    app.speaking = lambda: None

    async def event(s, name, **details):
        pass

    async def say(s, text, record, paced=False):
        said.append(text)
        await asyncio.sleep(0.05)

    async def hang_up(s, reason, listen=None):
        hung_up.append(reason)
        await asyncio.sleep(0)  # the HANGUP is written
        if listen is not None:
            s.follow_up = listen

    app._event, app._play, app._say, app._hang_up = event, event, say, hang_up
    return app, session


def test_two_questions_asked_one_after_the_other(monkeypatch):
    """A second question waits until the first has been answered, not only
    said: said while the satellite listens for the first, it would end that
    answer, and Home Assistant would hear back only at its timeout."""
    said: list[str] = []

    async def run():
        app, session = _asking(monkeypatch, said, [])
        first = asyncio.create_task(app.ask("sat", "r1", "Is the window shut?", preannounce=False))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(app.ask("sat", "r2", "Is the back door shut?", preannounce=False))
        await asyncio.wait_for(first, 1)
        await asyncio.sleep(0.5)
        assert said == ["Is the window shut?"] and session.follow_up.request_id == "r1"
        # Answered: the second is asked now.
        app._resolve_ask(session.follow_up, text="yes")
        session.follow_up = None
        await asyncio.wait_for(second, 2)
        assert said == ["Is the window shut?", "Is the back door shut?"] and session.follow_up.request_id == "r2"

    asyncio.run(run())


def test_a_call_started_before_it_listens_is_left_alone(monkeypatch):
    """A wake word (or the button) during the listening sound: that call is
    not hung up for the answer, and Home Assistant hears "interrupted"."""
    hung_up: list[str] = []

    async def run():
        app, session = _asking(monkeypatch, [], hung_up, on_cue=lambda s: setattr(s, "call", object()))
        await app.ask("sat", "r1", "Is the window shut?", preannounce=False)
        await asyncio.sleep(0)
        assert hung_up == [] and session.follow_up is None
        assert app.integration.sent == [("r1", None, "interrupted")] and not app._asks

    asyncio.run(run())
