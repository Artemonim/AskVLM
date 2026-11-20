"""Exercise live stream sessions and a real pool with synthetic Linux boundaries."""

from __future__ import annotations

import io
import json
import os
import socket
import struct
import subprocess
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, overload

import pytest

from core.stt_pool import (
    socket_access,
    socket_media,
    socket_protocol,
    socket_server,
    socket_session,
)
from core.stt_pool.client import ClientRequest
from core.stt_pool.linux_cgroup import WorkerCgroup
from core.stt_pool.socket_access import SocketAccess
from core.stt_pool.socket_media import MediaDecoder
from core.stt_pool.socket_protocol import (
    MAX_HEADER_BYTES,
    request_frame,
    write_frame,
)
from core.stt_pool.socket_server import SocketServer
from tests.stt_pool_client_support import PolicyClock
from tests.stt_pool_supervisor_support import LinuxPoolBoundary, SupervisorHarness

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.stt_pool_supervisor_support import ScriptedPoolProcess

pytestmark = pytest.mark.integration

_FIRST_UID = 12001
_OTHER_UID = 12002
_OUTSIDE_UID = 12003
_GROUP = 13000
_WAIT = 8.0


class _Peer(socket.socket):
    """A real stream with the kernel's Linux ucred response substituted."""

    def __init__(self, stream: socket.socket, uid: int) -> None:
        super().__init__(
            stream.family, stream.type, stream.proto, fileno=stream.detach()
        )
        self.uid = uid

    @overload
    def getsockopt(self, level: int, option: int, /) -> int: ...
    @overload
    def getsockopt(self, level: int, option: int, size: int, /) -> bytes: ...
    def getsockopt(
        self, level: int, option: int, size: int | None = None, /
    ) -> int | bytes:
        """Return Linux struct ucred for this connected stream."""
        if size is None:
            return super().getsockopt(level, option)
        assert (level, option, size) == (1, 17, 12)
        return struct.pack("=iII", os.getpid(), self.uid, _GROUP)


class _Listener:
    """Provide FIFO accept on connected local streams with distinct peer identities."""

    def __init__(self, stack: ExitStack) -> None:
        self.stack = stack
        self.waiting: deque[_Peer] = deque()

    def queue(self, uid: int) -> socket.socket:
        """Place one client in the pending connection queue."""
        client, server = socket.socketpair()
        self.stack.enter_context(client)
        client.settimeout(_WAIT)
        peer = self.stack.enter_context(_Peer(server, uid))
        self.waiting.append(peer)
        return client

    def accept(self) -> tuple[socket.socket, str]:
        """Return one accepted stream or a nonblocking empty-queue result."""
        if not self.waiting:
            raise BlockingIOError
        return self.waiting.popleft(), ""


def _clip(sample: int) -> bytes:
    """Generate short mono 16 kHz PCM with an independently chosen sample."""
    target = io.BytesIO()
    with wave.open(target, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", sample) * 4000)
    return target.getvalue()


class _DecodeProcess:
    """Fake FFmpeg's descriptor I/O and exit code for canonical WAV fixtures."""

    def __init__(self, pid: int, input_fd: int, output: Path) -> None:
        self.pid = pid
        self.input_fd = input_fd
        self.output = output
        self.stdin = io.BytesIO()
        self.returncode: int | None = None

    def poll(self) -> int:
        """Copy valid PCM and reject corrupt bytes like the decoder process."""
        if self.returncode is None:
            assert self.stdin.closed
            with os.fdopen(os.dup(self.input_fd), "rb") as upload:
                content = upload.read()
            try:
                with wave.open(io.BytesIO(content), "rb") as wav:
                    assert (
                        wav.getnchannels(),
                        wav.getsampwidth(),
                        wav.getframerate(),
                    ) == (1, 2, 16000)
            except (EOFError, wave.Error):
                self.returncode = 1
            else:
                self.output.write_bytes(content)
                self.returncode = 0
        return self.returncode


@dataclass
class _Service:
    """Bring an admitted socket to the same real supervisor and private queue."""

    listener: _Listener
    server: SocketServer
    supervisor: SupervisorHarness
    boundary: LinuxPoolBoundary
    staging: Path

    def upload(self, peer: socket.socket, *clips: bytes) -> None:
        """Send an ordinary media request and its bytes over an admitted stream."""
        request = ClientRequest(
            inputs=(),
            provider="gigaam-e2e-ctc",
            whisper_model="small",
            compute_type="auto",
            device="cpu",
            language="ru",
            priority="normal",
            max_parallel=None,
            client_timeout_s=30,
        )
        header = request_frame(request, [len(clip) for clip in clips])
        write_frame(peer, header, MAX_HEADER_BYTES, time.monotonic() + _WAIT)
        peer.sendall(b"".join(clips))

    def next_work(self, sample: int) -> tuple[ScriptedPoolProcess, dict[str, Any]]:
        """Check the dispatched media content and location at the worker's IPC."""
        process, message = self.boundary.jobs.get(timeout=_WAIT)
        path = Path(message["input_path"])
        assert path.is_relative_to(self.staging)
        with wave.open(str(path), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (
                1,
                2,
                16000,
            )
            assert wav.readframes(wav.getnframes()) == struct.pack("<h", sample) * 4000
        return process, message

    def recognize(self, sample: int) -> int:
        """Return the model result for the canonical media the shared pool dispatched."""
        process, message = self.next_work(sample)
        process.emit(
            {
                "type": "result",
                "job_id": message["job_id"],
                "attempt_id": message["attempt_id"],
                "status": "ok",
                "text": f"sample-{sample}",
                "backend": "cpu",
                "run_s": 0.01,
                "audio_s": 0.25,
            }
        )
        return process.pid

    def reply(self, peer: socket.socket, sample: int, *, index: int = 0) -> int:
        """Check that the model result reaches exactly the admitted stream."""
        pid = self.recognize(sample)
        result = _read_result(peer)
        assert (result["index"], result["status"], result["text"]) == (
            index,
            "ok",
            f"sample-{sample}",
        )
        assert peer.recv(1) == b""
        return pid

    def cancel(self, peer: socket.socket, sample: int) -> None:
        """Close an active client and acknowledge cancellation of its own attempt."""
        process, message = self.next_work(sample)
        peer.close()
        worker, cancelled = self.boundary.cancels.get(timeout=_WAIT)
        assert worker is process
        assert cancelled["job_id"] == message["job_id"]
        assert cancelled["attempt_id"] == message["attempt_id"]
        process.emit(
            {
                "type": "result",
                "job_id": cancelled["job_id"],
                "attempt_id": cancelled["attempt_id"],
                "status": "cancelled",
                "text": "",
                "error_kind": "cancelled",
                "backend": "cpu",
                "run_s": 0.01,
            }
        )


def _read_bytes(peer: socket.socket, size: int) -> bytes:
    """Read a frame component without consuming data from the next frame."""
    received = bytearray()
    while len(received) < size:
        chunk = peer.recv(size - len(received))
        assert chunk, "socket closed inside a result frame"
        received.extend(chunk)
    return bytes(received)


def _read_result(peer: socket.socket) -> dict[str, object]:
    """Decode a length-prefixed result at the external stream boundary."""
    size = int.from_bytes(_read_bytes(peer, 4), "big")
    return cast("dict[str, object]", json.loads(_read_bytes(peer, size)))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Service]:
    """Run a real queue/supervisor and substitute Linux OS and model boundaries."""
    monkeypatch.delenv("ASKVLM_EXTERNAL_SOCKET", raising=False)
    monkeypatch.setattr(socket_access, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        socket_access, "socket", SimpleNamespace(SOL_SOCKET=1, SO_PEERCRED=17)
    )

    boundary = LinuxPoolBoundary(monkeypatch, tmp_path)
    pool = SupervisorHarness(tmp_path)
    staging = pool.paths.root / "socket-staging"
    staging.mkdir()
    pids = count(2_000_000)

    @contextmanager
    def launch_decoder(
        argv: list[str], *, pass_fds: tuple[int, ...], **_stdio: object
    ) -> Iterator[_DecodeProcess]:
        """Keep the simulated external decoder inside the test's private storage."""
        target = Path(argv[-1])
        assert target.is_relative_to(staging)
        (input_fd,) = pass_fds
        process = _DecodeProcess(next(pids), input_fd, target)
        try:
            yield process
        finally:
            boundary.kernel.departed(process.pid)

    monkeypatch.setattr(
        socket_media,
        "subprocess",
        SimpleNamespace(
            Popen=launch_decoder, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL
        ),
    )

    pool.start()
    try:
        pool.heartbeat(lambda heartbeat: heartbeat.get("state") == "running")
        with ExitStack() as stack:
            listener = _Listener(stack)
            group = stack.enter_context(
                closing(WorkerCgroup.create("test-decode", 512 * 1024**2))
            )
            threads = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            access = SocketAccess(
                tmp_path / "unused.sock", frozenset({_FIRST_UID, _OTHER_UID}), _GROUP
            )
            server = SocketServer(
                cast("socket.socket", listener),
                threads,
                access,
                pool.paths,
                staging,
                MediaDecoder("test-ffmpeg", group),
            )
            stack.callback(server.close)
            yield _Service(listener, server, pool, boundary, staging)
        pool.finish()
    finally:
        pool.cleanup()


def test_shared_sessions_preserve_other_profile_and_cancel_abandoned_work(
    service: _Service,
) -> None:
    """Catch unregistered admission, cross-profile blocking or leakage, and orphaned work."""
    abandoned = service.listener.queue(_FIRST_UID)
    first = service.listener.queue(_FIRST_UID)
    excess = service.listener.queue(_FIRST_UID)
    denied = service.listener.queue(_OUTSIDE_UID)
    other = service.listener.queue(_OTHER_UID)
    service.server.accept()

    assert abandoned.recv(1) == first.recv(1) == other.recv(1) == b"\x01"
    assert excess.recv(2) == b"\x02"
    assert excess.recv(1) == denied.recv(1) == b""

    service.upload(other, b"unrecognized audio", _clip(220))
    bad_input = _read_result(other)
    assert (bad_input["index"], bad_input["status"]) == (0, "error")
    worker = service.reply(other, 220, index=1)

    service.upload(abandoned, _clip(110))
    service.cancel(abandoned, 110)

    service.upload(first, _clip(111))
    assert service.reply(first, 111) == worker
    service.supervisor.until(lambda: not any(service.staging.iterdir()), bool)

    repeated = service.listener.queue(_FIRST_UID)
    service.server.accept()
    assert repeated.recv(1) == b"\x01"
    service.upload(repeated, _clip(111))
    assert service.reply(repeated, 111) == worker
    service.supervisor.until(lambda: not any(service.staging.iterdir()), bool)


def test_shared_session_expires_only_results_it_has_not_published(
    service: _Service,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch an expired server call that closes or sends an earlier result twice."""
    clock = PolicyClock(time.monotonic())
    monotonic = SimpleNamespace(monotonic=clock)
    for module in (socket_protocol, socket_server, socket_session):
        monkeypatch.setattr(module, "time", monotonic)

    peer = service.listener.queue(_FIRST_UID)
    service.server.accept()
    assert peer.recv(1) == b"\x01"
    service.upload(peer, _clip(310), _clip(320))
    service.recognize(310)
    first = _read_result(peer)
    assert (first["index"], first["status"], first["text"]) == (0, "ok", "sample-310")
    service.next_work(320)

    clock.sleep(31)
    expired = _read_result(peer)
    assert (expired["index"], expired["status"]) == (1, "timeout")
    assert peer.recv(1) == b""
    service.supervisor.until(lambda: not any(service.staging.iterdir()), bool)
