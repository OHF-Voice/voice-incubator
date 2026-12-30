"""Optional playback of HA speech over the open satellite connection."""

import asyncio
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from voice_incubator import call_audio
from voice_incubator.call_audio import convert
from voice_incubator.calls import CallRecord
from voice_incubator.engine import Satellite
from voice_incubator.server import Options, Session, VoiceIncubatorApp
from voice_incubator.voices import VoiceChoice, choose
from voice_incubator.web import Api, ConfigError


@pytest.fixture
def app(tmp_path):
    with patch("voice_incubator.server.WakeVerifier"):
        instance = VoiceIncubatorApp(Options(data_dir=tmp_path, speaker_id=False))
    instance._call_http = Mock()
    return instance


async def chunks(*parts):
    for part in parts:
        yield part


def wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm)
    return buf.getvalue()


def test_audio_boundaries():
    async def run():
        pcm = b"".join(
            [block async for block in convert(chunks(bytes(1), bytes(123), bytes(476)), 24000, 48000)]
        )
        assert len(pcm) == 1200
        with pytest.raises(ValueError):
            await anext(convert(chunks(b"x"), 16000, 24000))

    asyncio.run(run())


def test_call_setting_and_satellite_override(app):
    async def run():
        api = Api(app)

        def request(**data):
            return SimpleNamespace(match_info={"key": "test"}, json=AsyncMock(return_value=data))

        assert not choose({"tts": "tts.example"}, {}).tts_over_call
        for method in (api.put_settings, api.put_satellite):
            with pytest.raises(ConfigError):
                await method(request(tts_over_call="false"))

        await api.put_settings(request(tts="tts.example", tts_over_call=True))
        settings = app.store.settings
        assert choose(settings, {}).tts_over_call
        await api.put_satellite(request(tts_over_call=False))
        local = app.store.satellites["test"]
        assert not choose(settings, local).tts_over_call
        assert choose(settings, local).tts == "tts.example"
        await api.put_satellite(request(tts_over_call=None))
        assert "tts_over_call" not in local and choose(settings, local).tts_over_call
        await api.put_settings(request(tts_over_call=False))
        await api.put_satellite(request(tts_over_call=True))
        assert "tts_over_call" not in settings and choose(settings, local).tts_over_call
        assert not choose(settings, {}).tts_over_call
        sat = Satellite("test", "Room A", voice=choose(settings, local))
        other = app.voice_for(sat, SimpleNamespace(own={"tts": "tts.second"}))
        assert other.voice.tts == "tts.second" and other.voice.tts_over_call
        assert sat.voice.tts == "tts.example"

    asyncio.run(run())


def test_call_picker_and_routing(app):

    async def run():
        actual = "tts.example"
        app.hass.stt_engines = AsyncMock(return_value=[])
        app.hass.tts_engines = AsyncMock(return_value=[{"engine_id": actual, "supported_languages": ["en"]}])
        app.hass.tts_voices = AsyncMock(return_value=[])
        assert {v["entity_id"] for v in (await app.voices.engines())["tts"]} == {actual}
        await app.voices.voices(actual, "en")
        app.hass.tts_voices.assert_awaited_once_with(actual, "en")
        peer = Session("one", "localhost", 6055, satellite="one")
        sat = Satellite(
            "one", "Room A", device_media_player="media_player.self",
            voice=VoiceChoice(tts=actual, tts_voice="voice", tts_over_call=True),
        )
        played = []

        async def play(session, pieces, paced):
            async for block, rate in pieces:
                played.append(block)

        app._play_stream = play
        app._quiet = AsyncMock()
        record = CallRecord("test", "call", {})
        with patch.object(call_audio, "speech", return_value=chunks(b"first", b"second")) as render:
            await app._say(peer, "Hello.", record, satellite=sat)
            assert render.call_args.args[2:6] == (actual, "Hello.", "en", "voice")
        assert played == [b"first", b"second"]
        assert record.stages[-1]["tts_over_call"] is True
        assert record.stages[-1]["tts"] == actual and record.stages[-1]["first"] is not None
        app._speak = AsyncMock()
        sat.voice.speak_on = "media_player.other"
        await app._say(peer, "Hello.", satellite=sat)
        assert app._speak.await_args.args[1].voice.tts == actual
        assert app._speak.await_args.args[2] == "media_player.other"
        sat.voice.speak_on = None
        sat.voice.tts_over_call = False
        await app._say(peer, "Hello.", satellite=sat)
        assert app._speak.await_args.args[2] == "media_player.self"
        assert sat.voice.tts == actual

    asyncio.run(run())


def test_call_audio_real_stream_and_proxy_fallback():
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def run():
        backend = web.Application()
        path = "/api/tts_proxy/xyz-01.wav"
        release = asyncio.Event()
        seen = []

        async def create(request):
            assert request.headers["Authorization"] == "Bearer test-key"
            assert (await request.json())["options"] == {"preferred_format": "wav"}
            return web.json_response({"path": path, "url": "https://unrelated.invalid/"})

        async def get(request):
            assert "Authorization" not in request.headers
            seen.append("stream")
            response = web.StreamResponse()
            await response.prepare(request)
            data = wav(bytes(16000))
            await response.write(data[:18])
            await response.write(data[18:8044])
            await asyncio.wait_for(release.wait(), 2)
            await response.write(data[8044:])
            return response

        async def fallback(request):
            assert request.headers["Authorization"] == "Bearer test-key"
            seen.append("fallback")
            return web.Response(body=wav(bytes(16000)))

        backend.router.add_post("/core/api/tts_get_url", create)
        backend.router.add_get(path, get)
        backend.router.add_get("/core" + path, fallback)
        async with TestServer(backend) as server, aiohttp.ClientSession() as http:
            root = str(server.make_url("/")).rstrip("/")
            hass = SimpleNamespace(url=root + "/core", token="test-key")
            with patch.object(call_audio, "SUPERVISOR", hass.url):
                for local in [root, root + "/missing"]:
                    with patch.object(call_audio, "CORE", local):
                        stream = call_audio.speech(http, hass, "tts.some", "Hi.", "en", None, 48000)
                        first = await asyncio.wait_for(anext(stream), 1)
                        assert first
                        release.set()
                        assert len(first) + sum([len(b) async for b in stream]) == 48000
                path = "/api/tts_proxy/../../config.wav"
                with pytest.raises(ValueError):
                    await anext(call_audio.speech(http, hass, "tts.some", "Hi.", "en", None, 48000))
            assert seen == ["stream", "fallback"]

    asyncio.run(run())


def test_call_audio_corrupt_wav():
    from voice_incubator.call_audio import samples, wav_header

    async def run():
        reader = asyncio.StreamReader()
        reader.feed_data(b"Not a RIFF file")
        reader.feed_eof()
        with pytest.raises(ValueError):
            await wav_header(reader)
        reader = asyncio.StreamReader()
        reader.feed_data(wav(b"abc")[:-1])
        reader.feed_eof()
        rate, length = await wav_header(reader)
        assert rate == 16000
        with pytest.raises(ValueError):
            _ = [chunk async for chunk in samples(reader, length)]

    asyncio.run(run())


def test_streamed_tts_before_agent_finishes(app):
    from voice_incubator.agent import Streamed

    async def run():
        answer = Streamed()
        sat = Satellite("one", "Room A", voice=VoiceChoice(tts="tts.example", tts_over_call=True))
        peer = Session("one", "localhost", 6055, satellite="one")
        spoken = []
        first = asyncio.Event()

        async def play(session, pieces, paced):
            async for block, rate in pieces:
                spoken.append(block)
                first.set()

        async def render(http, hass, entity, text, *args):
            assert entity == "tts.example"
            yield text.encode()

        app.voices.tts_language = AsyncMock(return_value="en")
        app._play_stream = play
        app._quiet = AsyncMock()
        with patch.object(call_audio, "speech", render):
            task = asyncio.create_task(app._say(peer, answer, satellite=sat))
            answer.put("It is raining outside. The second sentence is still coming")
            try:
                await asyncio.wait_for(first.wait(), 1)
                assert not task.done()
            finally:
                answer.end()
                await task
            assert len(spoken) == 2

    asyncio.run(run())
