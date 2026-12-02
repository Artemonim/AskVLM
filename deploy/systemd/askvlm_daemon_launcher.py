#!/usr/bin/python3
"""Start the AskVLM daemon selected by the systemd service's state record."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Never

DEFAULT_STATE = "/etc/askvlm/active-daemon.json"
INSTALL_BASE = Path("/opt/askvlm-daemon")
CONFIG_ERROR = 78


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        message = "duplicate JSON field"
        raise ValueError(message)
    return fields


def _reject_constant(_value: str) -> Never:
    message = "invalid JSON number"
    raise ValueError(message)


def _read_record(path: Path, *, state: bool = False) -> dict[str, object]:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if state:
        if sys.platform == "linux":
            flags |= os.O_NOFOLLOW
        elif path.is_symlink():
            message = "state file is a symlink"
            raise ValueError(message)

    with os.fdopen(os.open(path, flags), encoding="utf-8") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            message = "expected a regular JSON file"
            raise ValueError(message)
        other_writers = metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        if state and os.name == "posix" and (metadata.st_uid != 0 or other_writers):
            message = "state file must be owned by root and writable only by root"
            raise ValueError(message)
        record: object = json.load(
            stream, object_pairs_hook=_unique_fields, parse_constant=_reject_constant
        )
    if isinstance(record, dict):
        return record
    message = "expected a JSON object"
    raise ValueError(message)


def _selected_install(state_path: Path, install_base: Path) -> tuple[str, Path]:
    state = _read_record(state_path, state=True)
    if state.keys() != {"commit", "root"}:
        message = "state must contain exactly commit and root"
        raise ValueError(message)
    commit = state["commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        message = "state commit must be 40 lowercase hexadecimal digits"
        raise ValueError(message)
    root = install_base / commit
    if state["root"] != root.as_posix():
        message = "state root does not match the versioned install path"
        raise ValueError(message)
    if _read_record(root / "askvlm-install.json").get("commit") != commit:
        message = "install marker commit does not match state commit"
        raise ValueError(message)
    return commit, root


def main() -> int:
    """Execute the selected daemon or return exit code 78 on configuration errors."""
    try:
        state_path = Path(os.environ.get("ASKVLM_DAEMON_STATE", DEFAULT_STATE))
        commit, root = _selected_install(state_path, INSTALL_BASE)
        python = str(root / ".venv" / "bin" / "python")
        argv = [
            python,
            "-X",
            "utf8",
            str(root / "cli.py"),
            "external-transcribe-daemon",
        ]
        os.execve(python, argv, {**os.environ, "ASKVLM_DAEMON_COMMIT": commit})  # noqa: S606 (validated versioned venv interpreter from the root-owned state record)
    except (OSError, ValueError, RecursionError) as exc:
        sys.stderr.write(f"askvlm-daemon-launcher: {exc}\n")
        return CONFIG_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
