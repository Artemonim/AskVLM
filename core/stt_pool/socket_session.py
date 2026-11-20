"""One authenticated connection owns its upload, queued jobs, results and cancellation."""

from __future__ import annotations

import logging
import selectors
import shutil
import time
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from core.stt_pool.client import run_client
from core.stt_pool.socket_media import (
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    UnsupportedMediaError,
)
from core.stt_pool.socket_protocol import (
    CHUNK,
    MAX_HEADER_BYTES,
    MAX_RESPONSE_BYTES,
    READY,
    UPLOAD_SECONDS,
    WRITE_SECONDS,
    ProtocolError,
    decode_request,
    read_exact,
    read_frame,
    remaining,
    write_bytes,
    write_frame,
)

if TYPE_CHECKING:
    import socket
    from pathlib import Path

    from core.stt_pool.client import ClientRequest, InputOutcome, InputStatus
    from core.stt_pool.queue import QueuePaths
    from core.stt_pool.socket_media import MediaDecoder

logger = logging.getLogger(__name__)

_FAILURE_DETAILS = {
    "error": "could not process this audio",
    "timeout": "transcription deadline expired",
    "unavailable": "shared transcription service unavailable",
}


def _failure(status: InputStatus, detail: str) -> dict[str, object]:
    """Build a public failure without private queue or model diagnostics."""
    return {
        "status": status,
        "text": "",
        "detail": detail,
        "warnings": [],
        "backend": None,
        "data": None,
    }


def _result(outcome: InputOutcome) -> dict[str, object]:
    """Expose only output belonging to this request; detailed diagnostics stay private."""
    detail = _FAILURE_DETAILS.get(outcome.status)
    if detail and outcome.detail and outcome.detail.startswith("speaker diarization:"):
        detail = f"speaker diarization: {detail}"
    warnings = (
        ["ASKVLM_CUDA_UNAVAILABLE: running on CPU"]
        if any(w.startswith("ASKVLM_CUDA_UNAVAILABLE:") for w in outcome.warnings)
        else []
    )
    return {
        "status": outcome.status,
        "text": outcome.text,
        "data": outcome.data,
        "detail": detail,
        "backend": outcome.backend,
        "warnings": warnings,
    }


class _Session:
    """Private state of a parsed and authenticated call."""

    def __init__(
        self,
        peer: socket.socket,
        folder: Path,
        deadline: float,
        readable: selectors.BaseSelector,
    ) -> None:
        self.peer = peer
        self.folder = folder
        self.deadline = deadline
        self.readable = readable
        self.sent: set[int] = set()

    def receive(self, sizes: tuple[int, ...], upload_end: float) -> None:
        """Store exactly the declared bytes in server-selected files."""
        for index, length in enumerate(sizes):
            size = length
            with (self.folder / f"{index}.upload").open("xb") as target:
                while size:
                    chunk = read_exact(self.peer, min(CHUNK, size), upload_end)
                    target.write(chunk)
                    size -= len(chunk)

    def check_active(self) -> None:
        """Cancel on deadline, closed peer or trailing data after the upload."""
        remaining(self.deadline)
        if self.readable.select(0):
            raise ConnectionError

    def send(
        self,
        index: int,
        result: dict[str, object],
        *,
        write_end: float | None = None,
    ) -> None:
        """Limit time spent writing even when the client stops reading."""
        budget = time.monotonic() + WRITE_SECONDS
        if write_end is not None:
            end = write_end
        elif result.get("status") == "timeout":
            # * A terminal timeout must still go out after the call deadline.
            end = budget
        else:
            end = min(self.deadline, budget)
        result["index"] = index
        try:
            write_frame(self.peer, result, MAX_RESPONSE_BYTES, end)
        except ProtocolError:
            fallback = _failure("error", "result exceeds the socket limit")
            fallback["index"] = index
            write_frame(self.peer, fallback, MAX_RESPONSE_BYTES, end)
        self.sent.add(index)

    def publish_expiry(self, count: int) -> None:
        """Write timeout frames for unpublished inputs after the call deadline."""
        write_end = time.monotonic() + WRITE_SECONDS
        failure = _failure("timeout", _FAILURE_DETAILS["timeout"])
        for index in range(count):
            if index in self.sent:
                continue
            try:
                self.send(index, failure, write_end=write_end)
            except (TimeoutError, OSError, ProtocolError):
                return

    def prepare(
        self, count: int, decoder: MediaDecoder
    ) -> tuple[list[int], dict[Path, float]]:
        """Canonicalize supported inputs, reporting media failures separately."""
        indices: list[int] = []
        durations: dict[Path, float] = {}
        left = MAX_AUDIO_SECONDS * SAMPLE_RATE
        for index in range(count):
            source = self.folder / f"{index}.upload"
            output = self.folder / f"{index}.wav"
            try:
                frames = decoder.canonicalize(source, output, left, self.check_active)
            except UnsupportedMediaError:
                output.unlink(missing_ok=True)
                self.send(
                    index, _failure("error", "unsupported, empty or over-limit audio")
                )
            else:
                indices.append(index)
                durations[output] = frames / SAMPLE_RATE
                left -= frames
            finally:
                source.unlink(missing_ok=True)
        return indices, durations

    def transcribe(
        self,
        request: ClientRequest,
        paths: QueuePaths,
        count: int,
        decoder: MediaDecoder,
    ) -> None:
        """Reuse the pool's batch grouping, cancellation and diarization merge."""
        indices, durations = self.prepare(count, decoder)
        if not indices:
            return

        def report(outcome: InputOutcome) -> None:
            self.send(indices[outcome.index], _result(outcome))

        run_client(
            replace(
                request,
                inputs=tuple(durations),
                client_timeout_s=remaining(self.deadline),
            ),
            queue_root=paths.root,
            managed=True,
            check_active=self.check_active,
            probe_duration=lambda path, _timeout: durations[path],
            on_outcome=report,
        )


def handle_connection(
    peer: socket.socket,
    root: Path,
    paths: QueuePaths,
    decoder: MediaDecoder,
    accepted: float,
) -> None:
    """Serve a single call and clear its private staging after cancellation unwinds."""
    upload_end = accepted + UPLOAD_SECONDS
    session: _Session | None = None
    count = 0
    with peer:
        try:
            write_bytes(peer, READY, min(upload_end, time.monotonic() + WRITE_SECONDS))
            header = read_frame(peer, MAX_HEADER_BYTES, upload_end)
            request, sizes = decode_request(header)
            count = len(sizes)
            deadline = accepted + request.client_timeout_s
            folder = root / f"call-{uuid.uuid4().hex}"
            folder.mkdir(mode=0o700)
            try:
                with selectors.DefaultSelector() as readable:
                    readable.register(peer, selectors.EVENT_READ)
                    session = _Session(peer, folder, deadline, readable)
                    session.receive(sizes, min(upload_end, deadline))
                    session.transcribe(request, paths, len(sizes), decoder)
            finally:
                shutil.rmtree(folder)
        except TimeoutError:
            if session is not None:
                session.publish_expiry(count)
            logger.debug("shared transcription call expired")
        except ConnectionError:
            logger.debug("shared transcription peer disconnected")
        except (ValueError, OverflowError, RecursionError):
            logger.warning("shared transcription request rejected")
