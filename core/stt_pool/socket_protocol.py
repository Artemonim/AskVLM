"""Bounded frames for one synchronous transcription call on a Unix stream."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING

from core.stt_options import DiarizeOptions, MediaWindow, WhisperDecodeOptions
from core.stt_pool.client import ClientRequest
from core.stt_pool.keys import (
    DEFAULT_WHISPER_MODEL,
    normalize_device_request,
    normalize_language,
    normalize_priority,
)
from core.stt_pool.queue import MAX_PARALLEL_LIMIT, MAX_RESULT_BYTES
from core.stt_providers import STT_PROVIDER_CHOICES, is_gigaam_provider

if TYPE_CHECKING:
    import socket

ENV_SOCKET = "ASKVLM_EXTERNAL_SOCKET"
MAX_INPUTS = 8
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_CALL_BYTES = 128 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024
MAX_RESPONSE_BYTES = 3 * MAX_RESULT_BYTES
CHUNK = 64 * 1024
MAX_CALL_SECONDS = 6 * 3600
UPLOAD_SECONDS = 60
WRITE_SECONDS = 15
# * READY and BUSY are one-byte preludes so a 4-byte FIRST length is never
# * consumed as the handshake. Request frames keep ``v: 1``.
READY = b"\x01"
BUSY = b"\x02"
_LENGTH = struct.Struct("!I")
_WHISPER_MODELS = frozenset(
    [
        "auto",
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large",
        "large-v1",
        "large-v2",
        "large-v3",
        "turbo",
        "large-v3-turbo",
        "distil-small.en",
        "distil-medium.en",
        "distil-large-v2",
        "distil-large-v3",
        "distil-large-v3.5",
    ]
)
_COMPUTE_TYPES = frozenset(
    [
        "auto",
        "default",
        "int8",
        "int8_float16",
        "int8_float32",
        "int8_bfloat16",
        "int16",
        "float16",
        "float32",
        "bfloat16",
    ]
)
_REQUEST_KEYS = frozenset(
    [
        "v",
        "sizes",
        "seconds",
        "mode",
        "provider",
        "model",
        "compute",
        "device",
        "language",
        "priority",
        "parallel",
        "segments",
        "decode",
        "window",
        "diarization",
    ]
)


class ProtocolError(ValueError):
    """A frame does not satisfy the socket contract."""


def remaining(deadline: float) -> float:
    """Return time left on an absolute monotonic deadline."""
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def read_exact(peer: socket.socket, size: int, deadline: float) -> bytes:
    """Read exactly the bounded byte count before the absolute deadline."""
    data = bytearray()
    while len(data) < size:
        peer.settimeout(remaining(deadline))
        block = peer.recv(min(CHUNK, size - len(data)))
        if not block:
            raise ConnectionError
        data.extend(block)
    return bytes(data)


def write_bytes(peer: socket.socket, data: bytes, deadline: float) -> None:
    """Send bytes with the remaining budget shared by every send."""
    peer.settimeout(remaining(deadline))
    peer.sendall(data)


def read_prelude(peer: socket.socket, deadline: float) -> bytes:
    """Read one READY or BUSY byte; any other first byte is not a prelude."""
    token = read_exact(peer, len(READY), deadline)
    if token in (READY, BUSY):
        return token
    raise ConnectionError


def write_busy(peer: socket.socket) -> None:
    """Best-effort BUSY prelude without blocking the accept loop or reading."""
    try:
        peer.settimeout(0.0)
        peer.send(BUSY)
    except OSError:
        return


def read_frame(peer: socket.socket, limit: int, deadline: float) -> dict[str, object]:
    """Read a length-prefixed JSON object within the byte and time limits."""
    size = int.from_bytes(read_exact(peer, _LENGTH.size, deadline), "big")
    if not 0 < size <= limit:
        raise ProtocolError
    try:
        value = json.loads(read_exact(peer, size, deadline).decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ProtocolError from exc
    if not isinstance(value, dict):
        raise ProtocolError
    return value


def write_frame(
    peer: socket.socket, value: dict[str, object], limit: int, deadline: float
) -> None:
    """Write a bounded frame with a finite write budget."""
    data = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if len(data) > limit:
        raise ProtocolError
    write_bytes(peer, _LENGTH.pack(len(data)), deadline)
    write_bytes(peer, data, deadline)


def socket_path(raw: str) -> Path:
    """Require an absolute filesystem endpoint."""
    path = Path(raw)
    if not path.is_absolute() or not path.name or ".." in path.parts or "\x00" in raw:
        msg = f"{ENV_SOCKET} requires an absolute filesystem socket path"
        raise ValueError(msg)
    return path


def request_frame(request: ClientRequest, sizes: list[int]) -> dict[str, object]:
    """Encode only media lengths and transcription options known to the service."""
    whisper = request.mode == "transcribe" and not is_gigaam_provider(request.provider)
    model = request.whisper_model.strip() if whisper else DEFAULT_WHISPER_MODEL
    compute = request.compute_type.strip().lower() if whisper else "auto"
    return {
        "v": 1,
        "sizes": sizes,
        "seconds": min(request.client_timeout_s, MAX_CALL_SECONDS),
        "mode": request.mode,
        "provider": request.provider,
        "model": "auto" if model.lower() == "auto" else model or DEFAULT_WHISPER_MODEL,
        "compute": compute or "auto",
        "device": request.device,
        "language": request.language,
        "priority": request.priority,
        "parallel": request.max_parallel,
        "segments": request.want_segments,
        "decode": request.decode.to_wire(),
        "window": request.window.to_wire(),
        "diarization": request.diarization.to_wire()
        if request.diarization is not None
        else None,
    }


def upload_sizes(value: object) -> tuple[int, ...]:
    """Validate the number and total size of uploaded files before receiving any."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_INPUTS:
        msg = f"socket calls accept 1 to {MAX_INPUTS} inputs"
        raise ProtocolError(msg)
    if (
        any(type(size) is not int or not 0 <= size <= MAX_FILE_BYTES for size in value)
        or sum(value) > MAX_CALL_BYTES
    ):
        msg = "socket upload exceeds the input or total byte limit"
        raise ProtocolError(msg)
    return tuple(value)


def decode_request(header: dict[str, object]) -> tuple[ClientRequest, tuple[int, ...]]:
    """Validate a remote request without accepting paths, identities, or model locations."""
    if (
        header.keys() != _REQUEST_KEYS
        or type(header["v"]) is not int
        or header["v"] != 1
    ):
        raise ProtocolError
    sizes = upload_sizes(header["sizes"])
    seconds = header["seconds"]
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (float, int))
        or not 0 < seconds <= MAX_CALL_SECONDS
    ):
        msg = "invalid socket call timeout"
        raise ProtocolError(msg)
    mode = header["mode"]
    provider, model, compute = header["provider"], header["model"], header["compute"]
    device, lang = header["device"], header["language"]
    if (
        mode not in ("transcribe", "diarize")
        or not isinstance(provider, str)
        or provider not in STT_PROVIDER_CHOICES
        or not isinstance(model, str)
        or model not in _WHISPER_MODELS
        or not isinstance(compute, str)
        or compute not in _COMPUTE_TYPES
        or not isinstance(device, str)
        or device not in ("auto", "cpu", "cuda")
        or (lang is not None and not isinstance(lang, str))
    ):
        msg = "unsupported socket mode, provider, Whisper model name, compute type, device or language"
        raise ProtocolError(msg)
    parallel = header["parallel"]
    if parallel is not None and (
        type(parallel) is not int or not 1 <= parallel <= MAX_PARALLEL_LIMIT
    ):
        msg = "invalid socket parallel limit"
        raise ProtocolError(msg)
    segments = header["segments"]
    if not isinstance(segments, bool) or header["priority"] not in (
        "high",
        "normal",
        "low",
    ):
        raise ProtocolError
    decode = WhisperDecodeOptions.from_wire(header["decode"])
    diarization = header["diarization"]
    language = normalize_language(lang)
    if (
        mode == "diarize" and (language is not None or segments or device == "cuda")
    ) or (
        (mode == "diarize" or is_gigaam_provider(provider)) and not decode.is_default
    ):
        msg = (
            "transcription options are incompatible with the selected mode or provider"
        )
        raise ProtocolError(msg)
    # * Only the handler creates private input names after authenticating the peer.
    return ClientRequest(
        inputs=(),
        provider=provider,
        whisper_model=model,
        compute_type=compute,
        device=normalize_device_request(provider, device),
        language=language,
        priority=normalize_priority(header["priority"]),
        max_parallel=parallel,
        client_timeout_s=float(seconds),
        mode="diarize" if mode == "diarize" else "transcribe",
        want_segments=segments,
        decode=decode,
        window=MediaWindow.from_wire(header["window"]),
        diarization=None
        if diarization is None
        else DiarizeOptions.from_wire(diarization),
    ), sizes
