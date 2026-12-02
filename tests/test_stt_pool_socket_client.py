"""Exercise the external CLI across a scripted Unix stream boundary."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

import cli
from core.stt_pool import protocol_probe, socket_client, socket_protocol
from tests.cli_structured_support import LocalModels
from tests.stt_pool_client_support import PolicyClock

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Self

pytestmark = pytest.mark.integration

_RUNNER = CliRunner()
_CLI = Path(__file__).resolve().parents[1] / "cli.py"
_READY = b"\x01"
_BUSY = b"\x02"


def _frame(**payload: object) -> bytes:
    """Encode one independent response frame at the service boundary."""
    body = json.dumps(payload).encode("utf-8")
    return len(body).to_bytes(4, "big") + body


def _result_frame(
    index: int,
    status: str,
    *,
    text: str = "",
    data: Mapping[str, object] | None = None,
) -> bytes:
    """Send one terminal result in the service's wire shape."""
    return _frame(
        index=index,
        status=status,
        text=text,
        data=data,
        detail=None,
        warnings=[],
        backend="cpu" if status == "ok" else None,
    )


@dataclass
class _Stream:
    """Model kernel connect errors, peer bytes and EOF without opening a service."""

    incoming: bytes = b""
    connect_errno: int | None = None
    connect_seconds: float = 0.0
    sent: bytearray = field(default_factory=bytearray, init=False)
    closed: bool = field(default=False, init=False)
    connected: bool = field(default=False, init=False)
    script: _SocketScript = field(init=False, repr=False, compare=False)

    def connect(self, address: str) -> None:
        """Use this endpoint and model Linux connect errors before admission."""
        assert address == str(self.script.endpoint)
        self.script.clock.sleep(self.connect_seconds)
        if self.connect_errno is not None:
            raise OSError(self.connect_errno, "Сокет недоступен")
        self.connected = True

    def settimeout(self, _seconds: float) -> None:
        """Accept timeout programming for synchronous scripted I/O."""

    def recv(self, size: int) -> bytes:
        """Return at most the requested size or EOF."""
        assert self.connected
        assert not self.closed
        data = self.incoming[:size]
        self.incoming = self.incoming[len(data) :]
        return data

    def sendall(self, data: bytes) -> None:
        """Record actual client bytes at the service boundary."""
        assert self.connected
        assert not self.closed
        self.sent.extend(data)

    def close(self) -> None:
        """Record closure even for a rejected or unconnected socket."""
        self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass
class _SocketScript:
    """Provide one socket per attempt and expose escaped side effects."""

    endpoint: Path
    queue: Path
    clock: PolicyClock = field(default_factory=PolicyClock)
    upcoming: deque[_Stream] = field(default_factory=deque)
    opened: list[_Stream] = field(default_factory=list)

    def socket(self, _family: int, _kind: int) -> _Stream:
        """Fail immediately if the CLI opens an unexpected extra connection."""
        assert self.upcoming, "unexpected socket connect or retry"
        stream = self.upcoming.popleft()
        self.opened.append(stream)
        stream.script = self
        return stream

    def assert_no_upload(self) -> None:
        """Check the pre-admission connections and the legacy queue destination."""
        assert all(stream.closed and not stream.sent for stream in self.opened)
        assert not self.queue.exists()


@pytest.fixture
def transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _SocketScript:
    """Replace only kernel I/O, randomness and time at the client boundary."""
    script = _SocketScript(tmp_path / "service.sock", tmp_path / "client-queue")
    monkeypatch.setenv("ASKVLM_EXTERNAL_SOCKET", str(script.endpoint))
    monkeypatch.setenv("ASKVLM_EXTERNAL_QUEUE_DIR", str(script.queue))
    monkeypatch.delenv("ASKVLM_EXTERNAL_SUPERVISOR_MANAGED", raising=False)
    kernel = SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=script.socket)
    clock = SimpleNamespace(monotonic=script.clock, sleep=script.clock.sleep)
    for module in (socket_client, protocol_probe):
        monkeypatch.setattr(module, "socket", kernel)
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(socket_protocol, "time", clock)
    monkeypatch.setattr(os, "urandom", lambda n: bytes(n))

    def refuse_process(*_args: object, **_kwargs: object) -> None:
        """Keep faulty fallback paths away from external program launches."""
        msg = "the socket client attempted to launch a local process"
        raise KeyboardInterrupt(msg)

    monkeypatch.setattr(subprocess.Popen, "__init__", refuse_process)
    return script


def _assert_probe_json(stdout: str, status: str) -> None:
    """Validate the probe's machine-readable response."""
    assert stdout.isascii()
    record = json.loads(stdout)
    assert record["status"] == status
    assert record["protocol_version"] == 1
    assert isinstance(record["detail"], str)
    assert record["detail"]


@pytest.mark.parametrize(
    ("prelude", "status", "explicit"),
    [
        pytest.param(_READY, "ready", False, id="ready-from-environment"),
        pytest.param(_BUSY, "busy", True, id="busy-from-explicit-endpoint"),
    ],
)
def test_probe_reports_admission_without_submitting(
    transport: _SocketScript,
    monkeypatch: pytest.MonkeyPatch,
    prelude: bytes,
    status: str,
    *,
    explicit: bool,
) -> None:
    """Catch BUSY treated as an outage, a lost endpoint override, or an upload."""
    transport.upcoming.append(_Stream(prelude))
    options = ["external-probe"]
    if explicit:
        other = transport.endpoint.with_name("other.sock")
        monkeypatch.setenv("ASKVLM_EXTERNAL_SOCKET", str(other))
        options.extend(["--endpoint", str(transport.endpoint)])

    result = _RUNNER.invoke(cli.app, options)

    assert result.exit_code == 0, result.output
    _assert_probe_json(result.stdout, status)
    assert len(transport.opened) == 1
    transport.assert_no_upload()


@pytest.mark.parametrize(
    "code",
    [errno.ENOENT, errno.ECONNREFUSED, None],
    ids=["missing-socket", "refused", "closed-before-admission"],
)
def test_probe_reports_unavailable_without_starting_a_daemon(
    transport: _SocketScript, code: int | None
) -> None:
    """Catch false readiness, local fallback, or non-ASCII error responses."""
    transport.upcoming.append(_Stream(connect_errno=code))

    result = _RUNNER.invoke(cli.app, ["external-probe"])

    assert result.exit_code == 11, result.output
    _assert_probe_json(result.stdout, "unavailable")
    assert len(transport.opened) == 1
    transport.assert_no_upload()


def test_probe_without_endpoint_exits_two_in_a_thin_process(tmp_path: Path) -> None:
    """Catch missing configuration reported as an outage or eager ML/Qt imports."""
    environment = os.environ.copy()
    environment.pop("ASKVLM_EXTERNAL_SOCKET", None)
    queue = tmp_path / "queue"
    cache = tmp_path / "model-cache"
    environment["ASKVLM_EXTERNAL_QUEUE_DIR"] = str(queue)
    environment["ASKVLM_CACHE_DIR"] = str(cache)
    result = subprocess.run(  # noqa: S603 - trusted interpreter and fixed CLI arguments
        [sys.executable, "-B", "-X", "importtime", str(_CLI), "external-probe"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        check=False,
        timeout=15,
    )

    assert result.returncode == 2, (result.stdout, result.stderr[-2048:])
    _assert_probe_json(result.stdout.decode("ascii"), "unavailable")
    imports = {
        line.rsplit(b"|", 1)[-1].strip().split(b".", 1)[0]
        for line in result.stderr.splitlines()[1:]
        if line.startswith(b"import time:")
    }
    assert imports
    assert imports.isdisjoint({b"torch", b"PySide6"})
    assert not queue.exists()
    assert not cache.exists()


@pytest.fixture
def media(tmp_path: Path) -> Path:
    """Create opaque bytes for the CLI's upload; the scripted service owns decoding."""
    path = tmp_path / "client voice.clip"
    path.write_bytes(b"\x00ordinary synthetic audio bytes\xff")
    return path


@pytest.mark.parametrize("command", ["external-transcribe", "external-diarize"])
def test_socket_cli_waits_before_upload_and_uses_local_media(
    transport: _SocketScript, media: Path, tmp_path: Path, command: str
) -> None:
    """Catch early retry as unavailable, duplicate upload, or a misrouted CLI result."""
    mode = command.removeprefix("external-")
    if mode == "transcribe":
        args = ["--format", "json", "--stt-provider", "gigaam-e2e-ctc"]
        data = {"segments": [{"start": 0.0, "end": 0.5, "text": "Кедр"}]}
    else:
        args = ["--num-speakers", "2"]
        data = {"turns": [{"start": 0.0, "end": 0.5, "speaker": "speaker_00"}]}
    full = _Stream(connect_errno=errno.EAGAIN)
    busy = _Stream(_BUSY)
    ready = _Stream(_READY + _result_frame(0, "ok", text="Кедр", data=data))
    transport.upcoming.extend((full, busy, ready))
    output = tmp_path / "answer.json"

    result = _RUNNER.invoke(
        cli.app,
        [command, str(media), "--device", "cpu", "--output-file", str(output), *args],
    )

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["media"] == str(media)
    for key, items in data.items():
        assert len(document[key]) == 1
        assert all(document[key][0][name] == value for name, value in items[0].items())
    assert json.loads(output.read_text(encoding="utf-8")) == document
    assert transport.opened == [full, busy, ready]
    assert all(stream.closed and not stream.sent for stream in (full, busy))
    header_end = 4 + int.from_bytes(ready.sent[:4], "big")
    header = json.loads(ready.sent[4:header_end])
    assert media.name not in ready.sent[:header_end].decode("utf-8", errors="ignore")
    assert header["mode"] == mode
    assert header["device"] == "cpu"
    assert header["sizes"] == [media.stat().st_size]
    if mode == "transcribe":
        assert header["provider"] == "gigaam-e2e-ctc"
    else:
        assert header["diarization"]["num_speakers"] == 2
    assert ready.sent[header_end:] == media.read_bytes()
    assert not transport.queue.exists()


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ECONNREFUSED, errno.EACCES])
def test_socket_cli_endpoint_failure_is_unavailable_without_fallback(
    transport: _SocketScript, media: Path, code: int
) -> None:
    """Catch waits or daemon startup on a missing, stopped or inaccessible endpoint."""
    transport.upcoming.append(_Stream(connect_errno=code))
    result = _RUNNER.invoke(cli.app, ["external-transcribe", str(media)])
    assert result.exit_code == 11, result.output
    assert not result.stdout
    assert len(transport.opened) == 1
    transport.assert_no_upload()


def test_socket_cli_busy_wait_uses_the_original_timeout(
    transport: _SocketScript, media: Path
) -> None:
    """Catch a restarted deadline or an unavailable result on healthy admission pressure."""
    start = transport.clock()
    transport.upcoming.append(_Stream(connect_errno=errno.EAGAIN, connect_seconds=0.6))
    transport.upcoming.extend(_Stream(_BUSY) for _ in range(12))
    result = _RUNNER.invoke(
        cli.app, ["external-transcribe", str(media), "--client-timeout", "1"]
    )
    assert result.exit_code == 10, result.output
    assert not result.stdout
    assert len(transport.opened) > 1
    assert transport.clock() == pytest.approx(start + 1)
    transport.assert_no_upload()


@pytest.mark.parametrize(
    ("terminal", "status", "code"),
    [(b"", "unavailable", 11), (_result_frame(1, "timeout"), "timeout", 10)],
    ids=["disconnect", "server-timeout"],
)
def test_socket_cli_keeps_partial_results_without_resubmission(
    transport: _SocketScript,
    media: Path,
    tmp_path: Path,
    terminal: bytes,
    status: str,
    code: int,
) -> None:
    """Catch an admitted replay or loss of already-received batch results."""
    second = tmp_path / "second.clip"
    second.write_bytes(b"second audio")
    transport.upcoming.append(
        _Stream(_READY + _result_frame(0, "ok", text="Отдельный результат") + terminal)
    )

    result = _RUNNER.invoke(cli.app, ["external-transcribe", str(media), str(second)])

    assert result.exit_code == code, result.output
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(row["input"], row["status"]) for row in rows] == [
        (str(media), "ok"),
        (str(second), status),
    ]
    assert rows[0]["text"] == "Отдельный результат"
    assert not rows[1]["text"]
    assert len(transport.opened) == 1
    assert not transport.queue.exists()


@pytest.mark.parametrize("command", ["external-transcribe", "external-diarize"])
def test_socket_cli_rejects_local_models_when_socket_is_configured(
    transport: _SocketScript,
    media: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    """Catch a configured socket being overridden by local one-shot model execution."""
    LocalModels().install(monkeypatch, tmp_path)
    result = _RUNNER.invoke(
        cli.app, [command, str(media), "--device", "cpu", "--no-daemon"]
    )
    assert result.exit_code == 2, result.output
    assert not result.stdout
    assert not transport.opened
    assert not transport.queue.exists()


def test_socket_cli_rejects_too_many_inputs_before_opening_socket(
    transport: _SocketScript, media: Path
) -> None:
    """Catch batches over the documented eight-file limit reaching the service."""
    result = _RUNNER.invoke(cli.app, ["external-transcribe", *([str(media)] * 9)])
    assert result.exit_code == 2, result.output
    assert not result.stdout
    assert not transport.opened
    assert not transport.queue.exists()


def test_socket_cli_rejects_oversized_local_input_without_sending_bytes(
    transport: _SocketScript, media: Path
) -> None:
    """Catch an upload above the documented per-input byte limit."""
    with media.open("r+b") as source:
        source.truncate(64 * 1024**2 + 1)
    transport.upcoming.append(_Stream(_READY))

    result = _RUNNER.invoke(cli.app, ["external-transcribe", str(media)])

    assert result.exit_code == 2, result.output
    assert not result.stdout
    transport.assert_no_upload()
