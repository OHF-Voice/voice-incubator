"""Integration setup and how its linked devices appear in the app."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp

from voice_incubator.hass import Area, HassError
from voice_incubator.integration import NOT_INSTALLED, Integration, SatelliteLink
from voice_incubator.server import Options, Session, VoiceIncubatorApp
from voice_incubator.wake import WakeVerifier
from voice_incubator.web import start_web


class Hass:
    """Home Assistant with ``installed`` integrations, ``configured`` ones
    already set up."""

    def __init__(self, installed: tuple[str, ...], configured: tuple[str, ...] = ()) -> None:
        self.installed, self.configured = installed, list(configured)
        self.integration_domain = "voice_incubator"
        self.flows: list[str] = []

    async def config_entries(self, domain: str) -> list[dict]:
        return [{"state": "loaded"}] if domain in self.configured else []

    async def start_config_flow(self, domain: str) -> dict:
        if domain not in self.installed:
            raise HassError("Invalid handler specified")
        self.flows.append(domain)
        self.configured.append(domain)
        return {"type": "create_entry"}


def _ensure(hass: Hass) -> Integration:
    integration = Integration.__new__(Integration)
    integration.hass, integration.status = hass, "connecting"
    asyncio.run(integration.ensure())
    return integration


def test_the_integration_as_it_is_now():
    hass = Hass(("voice_incubator",))
    assert _ensure(hass).status == "ready" and hass.flows == ["voice_incubator"]
    assert hass.integration_domain == "voice_incubator"
    # Set up already: nothing more.
    hass.flows.clear()
    assert _ensure(hass).status == "ready" and hass.flows == []


def test_the_integration_from_before_the_rename():
    # Set up then, and not updated: talked to as it is.
    hass = Hass(("voice_labs",), configured=("voice_labs",))
    assert _ensure(hass).status == "ready" and hass.flows == []
    assert hass.integration_domain == "voice_labs"
    # Installed, not set up: set up.
    hass = Hass(("voice_labs",))
    assert _ensure(hass).status == "ready" and hass.flows == ["voice_labs"]
    assert hass.integration_domain == "voice_labs"
    # Updated, the old one's entry still there: the new one is set up and used.
    hass = Hass(("voice_incubator", "voice_labs"), configured=("voice_labs",))
    assert _ensure(hass).status == "ready" and hass.flows == ["voice_incubator"]
    assert hass.integration_domain == "voice_incubator"


def test_no_integration():
    assert _ensure(Hass(())).status == NOT_INSTALLED


def test_an_entry_not_loaded_is_said_plainly():
    class NotLoaded(Hass):
        async def config_entries(self, domain: str) -> list[dict]:
            return [{"state": "not_loaded"}]

    status = _ensure(NotLoaded(("voice_incubator",))).status
    assert status == "The Voice Incubator integration is not loaded in Home Assistant."


def test_linked_satellites_use_the_current_home_assistant_name(tmp_path, monkeypatch):
    monkeypatch.setattr(WakeVerifier, "build", lambda *_: SimpleNamespace(wake_words={}))

    async def scenario():
        app = VoiceIncubatorApp(Options(data_dir=tmp_path, http_port=0, speaker_id=False))
        app.store.satellites.update(linked={"name": "factory-name"}, local={"name": "Local speaker"})
        app.integration.links["linked"] = SatelliteLink("linked", device_id="ha-device", name="Before rename")
        app.hass.catalog.areas["kitchen"] = Area("kitchen", "Kitchen")
        app.hass.catalog.device_areas["ha-device"] = "kitchen"
        app.sessions["linked"] = Session("linked", "test", 0, writer=object(), satellite="linked")

        runner = await start_web(app)
        try:
            port = runner.addresses[0][1]
            async with aiohttp.ClientSession(f"http://127.0.0.1:{port}", raise_for_status=True) as http:
                async def names(path):
                    async with http.get(f"/api/{path}") as response:
                        return {s["key"]: (s["name"], s["area_name"]) for s in (await response.json())["satellites"]}

                assert (await names("satellites"))["linked"] == ("Before rename", "Kitchen")
                app.hass.catalog.device_names["ha-device"] = "Speaker"
                assert await names("satellites") == {"linked": ("Speaker", "Kitchen"), "local": ("Local speaker", None)}
                assert await names("speakers") == {"linked": ("Speaker", "Kitchen")}
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
