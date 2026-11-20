"""Linux endpoint ownership, peer credentials and private service storage."""

from __future__ import annotations

import os
import re
import shutil
import socket
import stat
import struct
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core.stt_pool.config import is_supervisor_managed
from core.stt_pool.queue import list_incoming_ids, read_job_payload, request_cancel
from core.stt_pool.socket_protocol import ENV_SOCKET, socket_path

if TYPE_CHECKING:
    from collections.abc import Iterator

    from core.stt_pool.queue import QueuePaths

if sys.platform == "linux":
    import fcntl
    import grp

_ENV_UIDS = "ASKVLM_EXTERNAL_SOCKET_UIDS"
_ENV_GROUP = "ASKVLM_EXTERNAL_SOCKET_GROUP"
_MAX_ID = (1 << 32) - 2
_CREDENTIALS = struct.Struct("=iII")
_CALL_DIR = re.compile(r"call-[a-f0-9]{32}")


def _identifier(raw: str) -> int:
    """Validate one explicitly configured decimal Linux ID."""
    if not raw.isascii() or not raw.isdecimal() or int(raw) > _MAX_ID:
        msg = "expected an unsigned numeric Linux account or group ID"
        raise ValueError(msg)
    return int(raw)


@dataclass(frozen=True, slots=True)
class SocketAccess:
    """Endpoint and identities selected by the service operator."""

    path: Path
    uids: frozenset[int]
    gid: int


def configured_access() -> SocketAccess | None:
    """Read the opt-in server environment and fail closed on incomplete settings."""
    if ENV_SOCKET in os.environ:
        return _linux_access()
    return None


if sys.platform == "linux":

    def _linux_access() -> SocketAccess:
        """Resolve the operator's allowed UID set and connection group."""
        if not hasattr(socket, "SO_PEERCRED") or not is_supervisor_managed():
            msg = "the shared socket requires SO_PEERCRED and the managed supervisor"
            raise ValueError(msg)
        path = socket_path(os.environ[ENV_SOCKET])
        uids = frozenset(
            _identifier(token.strip())
            for token in os.environ.get(_ENV_UIDS, "").split(",")
        )
        group = os.environ.get(_ENV_GROUP, "").strip()
        try:
            gid = (
                _identifier(group) if group.isdecimal() else grp.getgrnam(group).gr_gid
            )
        except KeyError as exc:
            msg = f"{_ENV_GROUP} requires the dedicated connection group"
            raise ValueError(msg) from exc
        if gid not in {*os.getgroups(), os.getegid()}:
            msg = f"the service account must belong to {_ENV_GROUP}"
            raise ValueError(msg)
        return SocketAccess(path, uids, gid)

else:

    def _linux_access() -> SocketAccess:
        msg = "the shared transcription service requires Linux"
        raise ValueError(msg)


def peer_uid(peer: socket.socket) -> int:
    """Get the UID from this accepted Linux connection."""
    if sys.platform == "linux":
        _, uid, _ = _CREDENTIALS.unpack(
            peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _CREDENTIALS.size)
        )
        return int(uid)
    raise OSError


def _trusted_dir(path: Path, *, private: bool, service_owned: bool = True) -> None:
    """Check directory ancestors and the service-owned final directory."""
    if sys.platform == "linux":
        owner = os.geteuid()
        for parent in (*reversed(path.parents), path):
            info = parent.lstat()
            trusted_sticky = (
                parent != path
                and info.st_uid == 0
                and bool(info.st_mode & stat.S_ISVTX)
            )
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid not in (0, owner)
                or (info.st_mode & 0o022 and not trusted_sticky)
            ):
                msg = f"unsafe shared-service directory: {parent}"
                raise PermissionError(msg)
        info = path.lstat()
        if (service_owned and info.st_uid != owner) or (
            private and info.st_mode & 0o077
        ):
            msg = f"expected a service-owned {'private ' if private else ''}directory: {path}"
            raise PermissionError(msg)
    else:
        raise OSError


def prepare_queue(paths: QueuePaths) -> None:
    """Require exclusive filesystem access to the private queue before touching it."""
    if not paths.root.exists():
        _trusted_dir(paths.root.parent, private=False, service_owned=False)
        paths.root.mkdir(mode=0o700, exist_ok=True)
    _trusted_dir(paths.root, private=True)
    for directory in (
        paths.v2,
        paths.incoming,
        paths.attempts,
        paths.results,
        paths.cancel,
        paths.control,
        paths.logs,
        paths.state,
    ):
        directory.mkdir(mode=0o700, exist_ok=True)
        _trusted_dir(directory, private=True)


def staging_root(paths: QueuePaths) -> Path:
    """Cancel abandoned socket jobs and remove only private call directories under the lock."""
    root = paths.root / "socket-staging"
    root.mkdir(mode=0o700, exist_ok=True)
    _trusted_dir(root, private=True)
    abandoned = {
        p
        for p in root.iterdir()
        if _CALL_DIR.fullmatch(p.name) and stat.S_ISDIR(p.lstat().st_mode)
    }
    if abandoned:
        for job_id in list_incoming_ids(paths):
            record = read_job_payload(paths, job_id)
            source = record.get("input_path") if record else None
            if isinstance(source, str) and Path(source).parent in abandoned:
                request_cancel(paths, job_id)
        for folder in abandoned:
            shutil.rmtree(folder)
    return root


def _remove_owned(path: Path, owned: os.stat_result) -> None:
    """Unlink only the socket inode previously identified by this service."""
    with suppress(FileNotFoundError):
        current = path.lstat()
        if os.path.samestat(current, owned):
            path.unlink()


def _clear_stale(path: Path) -> None:
    """Remove a refused, service-owned socket under the endpoint directory lock."""
    if sys.platform == "linux":
        try:
            info = path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            msg = f"refusing to replace the existing endpoint: {path}"
            raise FileExistsError(msg)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                _remove_owned(path, info)
                return
        msg = f"shared transcription socket already active: {path}"
        raise FileExistsError(msg)
    raise OSError


@contextmanager
def listening_socket(access: SocketAccess, backlog: int) -> Iterator[socket.socket]:
    """Hold the directory lock until the bound inode is removed."""
    if sys.platform == "linux":
        path = access.path
        _trusted_dir(path.parent, private=False)
        directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _clear_stale(path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(path))
                owned = path.lstat()
                try:
                    os.chown(path, -1, access.gid)
                    path.chmod(0o660)
                    listener.listen(backlog)
                    listener.settimeout(0)
                    yield listener
                finally:
                    _remove_owned(path, owned)
        finally:
            os.close(directory)
    else:
        raise OSError
