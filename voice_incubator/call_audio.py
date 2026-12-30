"""Play HA TTS through Incubator's open call instead of a separate media player."""

import re
import struct
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import aclosing

import aiohttp
import numpy as np
import soxr

# HA OS runs this app and Core on the host network. The Supervisor proxy
# buffers binary responses, so try Core's temporary media path locally first.
SUPERVISOR = "http://supervisor/core"
CORE = "http://127.0.0.1:8123"


async def convert(source: AsyncIterable[bytes], rate: int, target: int) -> AsyncIterator[bytes]:
    """Keep filter state and incomplete samples across arbitrary network boundaries."""
    resampler = soxr.ResampleStream(rate, target, 1, dtype="int16", quality="LQ")
    tail = b""
    async for chunk in source:
        chunk = tail + chunk
        split = len(chunk) & ~1
        tail = chunk[split:]
        if split:
            block = resampler.resample_chunk(np.frombuffer(chunk[:split], dtype="<i2"))
            if block.size:
                yield block.tobytes()
    if tail:
        raise ValueError("Incomplete PCM sample")
    last = resampler.resample_chunk(np.empty(0, dtype="<i2"), last=True)
    if last.size:
        yield last.tobytes()


async def wav_header(reader):
    """Accept streamed 16-bit mono PCM, including ffmpeg LIST and unknown lengths."""
    header = await reader.readexactly(12)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("Expected WAV audio")
    rate = None
    remaining = 65536
    while remaining >= 8:
        tag, size = struct.unpack("<4sI", await reader.readexactly(8))
        if tag == b"data" and rate:
            return rate, size
        remaining -= 8 + size + size % 2
        if remaining < 0:
            break
        payload = await reader.readexactly(size + size % 2)
        if tag == b"fmt " and size >= 16:
            encoding, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", payload)
            if (encoding, channels, align, bits) != (1, 1, 2, 16) or not 8000 <= rate <= 96000:
                raise ValueError("Expected mono 16-bit PCM")
    raise ValueError("Missing WAV audio")


async def samples(reader, size):
    unknown = size in (0, 0xFFFFFFFF)
    while unknown or size:
        block = await reader.read(3840 if unknown else min(size, 3840))
        if not block:
            if unknown:
                return
            raise ValueError("Truncated WAV audio")
        yield block
        size -= len(block)


async def speech(http, hass, entity, text, language, voice, rate):
    """Use only the HA-returned relative media path. Never forward the API token."""
    options = {"preferred_format": "wav"}
    if voice:
        options["voice"] = voice
    body = {"engine_id": entity, "message": text, "cache": False, "options": options}
    if language:
        body["language"] = language
    headers = {"Authorization": f"Bearer {hass.token}"}
    async with http.post(
        hass.url + "/api/tts_get_url", headers=headers, json=body, timeout=10, allow_redirects=False
    ) as response:
        if response.status != 200:
            raise ValueError(f"HA TTS request returned {response.status}")
        result = await response.json()
    path = result.get("path") if isinstance(result, dict) else None
    if not isinstance(path, str) or not re.fullmatch(r"/api/tts_proxy/[A-Za-z0-9_-]+[.]wav", path):
        raise ValueError("Invalid HA WAV path")
    local = hass.url == SUPERVISOR
    origins = (CORE, hass.url) if local else (hass.url,)
    for origin in origins:
        try:
            timeout = aiohttp.ClientTimeout(total=45, sock_connect=1, sock_read=10)
            async with http.get(
                origin + path,
                headers=headers if origin == SUPERVISOR else {},
                allow_redirects=False,
                timeout=timeout,
            ) as response:
                if response.status != 200:
                    if local and origin == CORE:
                        continue
                    raise ValueError(f"HA audio returned {response.status}")
                source_rate, size = await wav_header(response.content)
                async with aclosing(convert(samples(response.content, size), source_rate, rate)) as blocks:
                    async for block in blocks:
                        yield block
                return
        except aiohttp.ClientConnectorError:
            if not local or origin != CORE:
                raise
