"""Decode a private upload once before any pool probe or engine sees it."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
import wave
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING

from core.stt_pool.linux_cgroup import START_GATE, WorkerCgroup

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 3600
_DECODE_SECONDS = 90
_POLL_SECONDS = 0.15
_DEMUXERS = "ogg,wav,mp3,mov,matroska,webm"
_MAX_SINGLE_ALLOCATION = 64 * 1024 * 1024
_GROUP_BYTES = 512 * 1024 * 1024
_MAX_DECODERS = 2
_CODECS = (
    "opus,vorbis,mp3,mp3float,aac,aac_fixed,alac,flac,pcm_u8,pcm_s16le,"
    "pcm_s24le,pcm_s32le,pcm_f32le,pcm_f64le,pcm_alaw,pcm_mulaw"
)


class UnsupportedMediaError(ValueError):
    """An input cannot be converted within the supported media limits."""


def _find_decoder() -> str:
    """Verify that FFmpeg supports the seekable descriptor input protocol."""
    decoder = shutil.which("ffmpeg")
    if decoder is not None:
        result = subprocess.run(  # noqa: S603 - fixed local capability query
            [decoder, "-hide_banner", "-protocols"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
        )
        inputs = result.stdout.partition(b"Output:")[0].split()
        if result.returncode == 0 and b"fd" in inputs:
            return decoder
    msg = "the shared transcription service requires FFmpeg with the fd input protocol"
    raise RuntimeError(msg)


class MediaDecoder:
    """Share one capped cgroup and bounded decode concurrency across sessions."""

    def __init__(self, program: str, group: WorkerCgroup) -> None:
        self.program = program
        self.group = group
        self.slots = threading.BoundedSemaphore(_MAX_DECODERS)

    def canonicalize(
        self,
        source: Path,
        output: Path,
        max_frames: int,
        check_active: Callable[[], None],
    ) -> int:
        """Acquire a decoder slot, releasing it on disconnect or failure."""
        while not self.slots.acquire(timeout=_POLL_SECONDS):
            check_active()
        try:
            check_active()
            return _decode(self, source, output, max_frames, check_active)
        finally:
            self.slots.release()


@contextmanager
def shared_decoder() -> Iterator[MediaDecoder]:
    """Prepare memory delegation before any uploaded media starts a process."""
    program = _find_decoder()
    with closing(WorkerCgroup.create("socket-decoder", _GROUP_BYTES)) as group:
        yield MediaDecoder(program, group)


def _decode(
    decoder: MediaDecoder,
    source: Path,
    output: Path,
    max_frames: int,
    check_active: Callable[[], None],
) -> int:
    """Decode the first audio stream to a fresh mono 16 kHz PCM WAV and return its frame count."""
    if max_frames <= 0:
        raise UnsupportedMediaError
    with source.open("rb") as upload:
        # * Only the seekable descriptor of this upload is available to input
        # * demuxers. Nested file and network protocols cannot open a source.
        argv = [
            sys.executable,
            "-m",
            "core.stt_pool.linux_cgroup",
            "--",
            decoder.program,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-max_alloc",
            str(_MAX_SINGLE_ALLOCATION),
            "-threads",
            "1",
            "-protocol_whitelist",
            "fd",
            "-format_whitelist",
            _DEMUXERS,
            "-codec_whitelist",
            _CODECS,
            "-fd",
            str(upload.fileno()),
            "-i",
            "fd:",
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-filter_threads",
            "1",
            "-t",
            str(max_frames / SAMPLE_RATE + 1),
            "-fs",
            str((max_frames + SAMPLE_RATE) * 2 + 65536),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-threads",
            "1",
            "-f",
            "wav",
            "-n",
            str(output),
        ]
        with subprocess.Popen(  # noqa: S603 - fixed arguments, trusted private output
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(upload.fileno(),),
        ) as process:
            deadline = time.monotonic() + _DECODE_SECONDS
            try:
                if process.stdin is None:
                    msg = "missing decoder enrollment pipe"
                    raise RuntimeError(msg)
                decoder.group.assign(process.pid)
                with process.stdin as gate:
                    gate.write(START_GATE)
                while process.poll() is None:
                    check_active()
                    if time.monotonic() >= deadline:
                        raise UnsupportedMediaError
                    try:
                        process.wait(timeout=_POLL_SECONDS)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                raise UnsupportedMediaError
    try:
        with wave.open(str(output), "rb") as wav:
            frames = wav.getnframes()
    except (wave.Error, EOFError) as exc:
        raise UnsupportedMediaError from exc
    if not 0 < frames <= max_frames:
        raise UnsupportedMediaError
    return frames
