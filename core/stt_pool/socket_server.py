"""Admit a bounded number of authenticated sessions from the supervisor's main loop."""

from __future__ import annotations

import logging
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.stt_pool.socket_access import listening_socket, peer_uid, staging_root
from core.stt_pool.socket_media import shared_decoder
from core.stt_pool.socket_protocol import write_busy
from core.stt_pool.socket_session import handle_connection

if TYPE_CHECKING:
    from collections.abc import Iterator
    from concurrent.futures import Future
    from pathlib import Path

    from core.stt_pool.queue import QueuePaths
    from core.stt_pool.socket_access import SocketAccess
    from core.stt_pool.socket_media import MediaDecoder

logger = logging.getLogger(__name__)
# * Hold simultaneous connects from two profiles of up to 32 callers each.
_LISTEN_BACKLOG = 64
MAX_SESSIONS = 8
MAX_SESSIONS_PER_UID = 2


@dataclass(frozen=True, slots=True)
class _Active:
    uid: int
    peer: socket.socket
    work: Future[None]


class SocketServer:
    """Listener serviced by the owner of the supervisor lock."""

    def __init__(
        self,
        listener: socket.socket,
        pool: ThreadPoolExecutor,
        access: SocketAccess,
        paths: QueuePaths,
        root: Path,
        decoder: MediaDecoder,
    ) -> None:
        self.listener = listener
        self.pool = pool
        self.access = access
        self.paths = paths
        self.root = root
        self.decoder = decoder
        self.active: list[_Active] = []

    def _reap(self) -> None:
        """Observe handler failures without taking down unrelated sessions."""
        pending = []
        for session in self.active:
            if not session.work.done():
                pending.append(session)
                continue
            try:
                session.work.result()
            except Exception:
                logger.exception("shared transcription session failed")
        self.active = pending

    def accept(self) -> None:
        """Authenticate, then admit or send BUSY, before reading or staging."""
        self._reap()
        for _ in range(MAX_SESSIONS):
            try:
                peer, _address = self.listener.accept()
            except BlockingIOError:
                return
            try:
                # * Identify the peer first. Unauthorized sockets get no BUSY;
                # * a full admission set does not take a handler or read bytes.
                uid = peer_uid(peer)
                allowed = uid in self.access.uids
                if (
                    allowed
                    and len(self.active) < MAX_SESSIONS
                    and sum(session.uid == uid for session in self.active)
                    < MAX_SESSIONS_PER_UID
                ):
                    work = self.pool.submit(
                        handle_connection,
                        peer,
                        self.root,
                        self.paths,
                        self.decoder,
                        time.monotonic(),
                    )
                    self.active.append(_Active(uid, peer, work))
                    continue
                if allowed:
                    write_busy(peer)
            except OSError:
                logger.warning("shared transcription peer authentication failed")
            peer.close()

    def close(self) -> None:
        """Wake all pending socket I/O and join handlers before releasing either lock."""
        for session in self.active:
            with suppress(OSError):
                session.peer.shutdown(socket.SHUT_RDWR)
        self.pool.shutdown(wait=True)
        self._reap()


@contextmanager
def serve_socket(
    access: SocketAccess | None, paths: QueuePaths
) -> Iterator[SocketServer | None]:
    """Bind only for an explicitly configured service, under its existing queue lock."""
    if access is None:
        yield None
        return
    with (
        listening_socket(access, _LISTEN_BACKLOG) as listener,
        shared_decoder() as decoder,
    ):
        root = staging_root(paths)
        with ThreadPoolExecutor(
            max_workers=MAX_SESSIONS, thread_name_prefix="stt-socket"
        ) as pool:
            server = SocketServer(listener, pool, access, paths, root, decoder)
            try:
                yield server
            finally:
                server.close()
