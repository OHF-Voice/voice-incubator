"""A conversation agent can prepare while the satellite is listening."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from voice_incubator.agent import Agent
from voice_incubator.calls import CallRecord
from voice_incubator.follow_up import FollowUp
from voice_incubator.hass import HassError
from voice_incubator.server import Call, VoiceIncubatorApp


def test_prepare_while_listening():
    async def run():
        app = object.__new__(VoiceIncubatorApp)
        hass = SimpleNamespace(call=AsyncMock())
        app.agent = Agent(hass, "conversation.house")
        app.language = SimpleNamespace(code="en")
        app._tasks = set()
        call = Call(0, "manual", record=CallRecord("one", "call", {}))
        ready = asyncio.Event()

        async def blocked(*args, **kwargs):
            await ready.wait()

        hass.call.side_effect = blocked
        app._prepare_agent(call)
        await asyncio.sleep(0)
        assert any(not task.done() for task in app._tasks)
        assert hass.call.call_args.args[0] == {
            "type": "conversation/prepare", "language": "en", "agent_id": "conversation.house"
        }
        ready.set()
        await asyncio.gather(*app._tasks)

        hass.call.side_effect = HassError("unknown_command")
        call.follow_up = FollowUp("agent", "Which one?", "one", None, agent="conversation.personal")
        app._start_kaldi = Mock()
        app._start_stt = AsyncMock()
        app.end_of_speech = Mock()
        app._event = AsyncMock()
        with patch("voice_incubator.server.Endpointer") as endpoint:
            endpoint.return_value.process.return_value = False
            await app._listen(SimpleNamespace(satellite="room_b"), call)
        app._event.assert_awaited_once()
        await asyncio.gather(*app._tasks)
        assert hass.call.call_args.args[0]["agent_id"] == "conversation.personal"
        assert not app.agent.conversations

        call.follow_up = FollowUp("confirm", "Are you sure?", "one", None)
        app._prepare_agent(call)
        call.follow_up = None
        call.record.dry_run = True
        app._prepare_agent(call)
        call.record.dry_run = False
        app.agent.agent_id = None
        app._prepare_agent(call)
        await asyncio.sleep(0)
        assert hass.call.call_count == 2

    asyncio.run(run())
