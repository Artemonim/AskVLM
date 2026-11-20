"""ML-free synchronous client for the opt-in shared Linux supervisor."""

from __future__ import annotations

import errno
import os
import socket
import stat
import time
from contextlib import ExitStack
from typing import TYPE_CHECKING, get_args

from core.stt_pool.client import ClientOutcome, InputOutcome, InputStatus
from core.stt_pool.socket_protocol import (
    CHUNK,
    MAX_CALL_SECONDS,
    MAX_HEADER_BYTES,
    MAX_RESPONSE_BYTES,
    READY,
    UPLOAD_SECONDS,
    ProtocolError,
    decode_request,
    read_frame,
    read_prelude,
    remaining,
    request_frame,
    socket_path,
    upload_sizes,
    write_bytes,
    write_frame,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO, TypeGuard

    from core.stt_pool.client import ClientRequest, OutcomeFn

# * First BUSY wait matches one supervisor tick; later waits grow to 2 s.
_BUSY_INITIAL_S = 0.2
_BUSY_CAP_S = 2.0


def _upload(peer: socket.socket, source: BinaryIO, size: int, deadline: float) -> None:
    """Upload the declared number of bytes from one already open file."""
    while size:
        chunk = source.read(min(size, CHUNK))
        if not chunk:
            msg = "input changed while uploading"
            raise OSError(msg)
        write_bytes(peer, chunk, deadline)
        size -= len(chunk)


def _is_input_status(value: object) -> TypeGuard[InputStatus]:
    """Accept exactly the string statuses defined by the client contract."""
    return isinstance(value, str) and value in get_args(InputStatus)


def _outcome(reply: dict[str, object], inputs: tuple[Path, ...]) -> InputOutcome:
    """Pair a result ordinal with the caller's original local path."""
    index, status = reply.get("index"), reply.get("status")
    if type(index) is not int or not 0 <= index < len(inputs):
        raise ProtocolError
    if not _is_input_status(status):
        raise ProtocolError
    text, detail, data = reply.get("text"), reply.get("detail"), reply.get("data")
    backend, warnings = reply.get("backend"), reply.get("warnings")
    if (
        not isinstance(text, str)
        or (detail is not None and not isinstance(detail, str))
        or (data is not None and not isinstance(data, dict))
        or (backend is not None and not isinstance(backend, str))
        or not isinstance(warnings, list)
        or not all(isinstance(w, str) for w in warnings)
    ):
        raise ProtocolError
    return InputOutcome(
        index,
        inputs[index],
        status,
        text,
        detail,
        tuple(warnings),
        backend,
        data,
    )


def _open_input(path: Path, files: ExitStack) -> tuple[BinaryIO, int]:
    """Open a regular input without blocking on a named pipe or device."""
    fd = os.open(
        path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    source = files.enter_context(os.fdopen(fd, "rb"))
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        msg = "socket input must be a regular file"
        raise ValueError(msg)
    return source, info.st_size


def _wait_busy(deadline: float, attempt: int) -> None:
    """Pause before the next connect, capped by the remaining call deadline."""
    left = remaining(deadline)
    delay = min(_BUSY_CAP_S, _BUSY_INITIAL_S * (2 ** min(attempt, 8)))
    # * Vary the wait between half and all of the delay to stagger reconnects.
    pause = delay * (0.5 + os.urandom(1)[0] / 510.0)
    time.sleep(min(pause, left))


def _connect(endpoint: Path, deadline: float) -> socket.socket:
    """Return a READY socket, retrying a full listen queue or a BUSY prelude."""
    family: int | None = getattr(socket, "AF_UNIX", None)
    if family is None:
        raise ConnectionError
    attempt = 0
    while True:
        remaining(deadline)
        peer = socket.socket(family, socket.SOCK_STREAM)
        close = True
        try:
            peer.settimeout(min(remaining(deadline), UPLOAD_SECONDS))
            try:
                peer.connect(str(endpoint))
            except OSError as exc:
                # * Linux AF_UNIX reports a full listen queue before connecting.
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
            else:
                token = read_prelude(
                    peer, min(deadline, time.monotonic() + UPLOAD_SECONDS)
                )
                if token == READY:
                    close = False
                    return peer
        finally:
            if close:
                peer.close()
        _wait_busy(deadline, attempt)
        attempt += 1


def _exchange(
    peer: socket.socket,
    request: ClientRequest,
    deadline: float,
    record: OutcomeFn,
) -> None:
    """Upload local files and consume exactly one final result per input."""
    upload_end = min(deadline, time.monotonic() + UPLOAD_SECONDS)
    with ExitStack() as files:
        try:
            sources = [_open_input(path, files) for path in request.inputs]
            sizes = list(upload_sizes([size for _, size in sources]))
        except (OSError, ProtocolError) as exc:
            msg = f"could not upload local inputs: {exc}"
            raise ValueError(msg) from exc
        write_frame(peer, request_frame(request, sizes), MAX_HEADER_BYTES, upload_end)
        for source, size in sources:
            _upload(peer, source, size, upload_end)
    for _ in request.inputs:
        reply = read_frame(peer, MAX_RESPONSE_BYTES, deadline)
        record(_outcome(reply, request.inputs))


def run_socket_client(
    request: ClientRequest, raw_path: str, *, on_outcome: OutcomeFn | None = None
) -> ClientOutcome:
    """Transcribe through the configured endpoint within one monotonic call budget."""
    endpoint = socket_path(raw_path)
    deadline = time.monotonic() + min(request.client_timeout_s, MAX_CALL_SECONDS)
    # * Invalid CLI options are usage errors even when the service is unavailable.
    decode_request(request_frame(request, [0] * len(request.inputs)))
    received: dict[int, InputOutcome] = {}

    def record(outcome: InputOutcome) -> None:
        if outcome.index in received:
            raise ProtocolError
        received[outcome.index] = outcome
        if on_outcome is not None:
            on_outcome(outcome)

    try:
        # * One monotonic deadline for connect, BUSY waits and the call. Retry
        # * only before READY; a later disconnect must not duplicate work.
        with _connect(endpoint, deadline) as peer:
            _exchange(peer, request, deadline, record)
    except TimeoutError:
        status: InputStatus = "timeout"
        detail = "client timeout waiting for the shared transcription service"
    except (OSError, ProtocolError):
        status = "unavailable"
        detail = "shared transcription socket unavailable or access denied"
    else:
        return ClientOutcome(tuple(received[i] for i in range(len(request.inputs))))
    for index, path in enumerate(request.inputs):
        if index not in received:
            record(InputOutcome(index, path, status, "", detail, (), None))
    return ClientOutcome(tuple(received[i] for i in range(len(request.inputs))))
