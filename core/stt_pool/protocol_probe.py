"""Read the admission prelude from an external transcription socket."""

from __future__ import annotations

import socket
import time
from typing import TYPE_CHECKING

from core.stt_pool.socket_protocol import READY, read_prelude, remaining, socket_path

if TYPE_CHECKING:
    from pathlib import Path


def probe_socket(endpoint: str | Path, timeout: float = 5.0) -> dict[str, object]:
    """Connect once and report the protocol v1 prelude.

    Args:
        endpoint: Absolute filesystem path to the Unix stream socket.
        timeout: Time budget in seconds for connecting and reading the prelude.

    Returns:
        The socket status, protocol version and a diagnostic string.

    """
    status = "unavailable"
    try:
        path = socket_path(str(endpoint))
        family: int | None = getattr(socket, "AF_UNIX", None)
        if family is None:
            detail = "Unix sockets are unavailable on this platform."
        else:
            deadline = time.monotonic() + timeout
            with socket.socket(family, socket.SOCK_STREAM) as peer:
                peer.settimeout(remaining(deadline))
                peer.connect(str(path))
                prelude = read_prelude(peer, deadline)
            status = "ready" if prelude == READY else "busy"
            detail = f"Received the {status.upper()} prelude."
    except TimeoutError:
        detail = "Timed out waiting for the socket prelude."
    except (OSError, ValueError, OverflowError) as exc:
        detail = str(exc) or "The peer closed the socket or sent an invalid prelude."
    return {"status": status, "protocol_version": 1, "detail": detail}
