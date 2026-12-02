"""Exercise daemon activation in isolated Python subprocesses."""

import json
import os
import subprocess
import sys
from pathlib import Path
from string import Template

import pytest

pytestmark = pytest.mark.integration

_LAUNCHER = (
    Path(__file__).resolve().parents[1] / "deploy/systemd/askvlm_daemon_launcher.py"
)
_COMMIT = "abcdef0123" * 4
_STATE_RECORD = '{"commit": $commit, "root": $root}'
_CHILD_LAUNCH = """
import importlib.util
import json
import os
import runpy
import stat
import sys
from pathlib import Path

loaded_before = set(sys.modules)
launcher_file, install_base, owner, exec_record = sys.argv[1:]

def capture_exec(executable, argv, env):
    loaded = {name.partition('.')[0] for name in sys.modules.keys() - loaded_before}
    event = {
        'executable': executable,
        'argv': argv,
        'env': env,
        'non_stdlib_imports': sorted(loaded - sys.stdlib_module_names),
    }
    Path(exec_record).write_text(json.dumps(event), encoding='utf-8')
    raise SystemExit(0)

os.execve = capture_exec
if not install_base:
    runpy.run_path(launcher_file, run_name='__main__')
    raise SystemExit(0)

# * Supply UID metadata without needing root to prepare the test files.
if os.name == 'posix':
    original_fstat = os.fstat
    owner_uid = int(owner)

    def fstat_with_owner(fd):
        metadata = list(original_fstat(fd))
        metadata[stat.ST_UID] = owner_uid
        return os.stat_result(metadata)

    os.fstat = fstat_with_owner

spec = importlib.util.spec_from_file_location('daemon_launcher', launcher_file)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.INSTALL_BASE = Path(install_base)
raise SystemExit(launcher.main())
"""


@pytest.fixture
def state_path(tmp_path: Path) -> Path:
    """Provide a state path with no pre-existing record."""
    return tmp_path / "active-daemon.json"


@pytest.fixture
def install_base(tmp_path: Path) -> Path:
    """Provide the base for test releases, with spaces in its path."""
    return tmp_path / "daemon releases"


def _environment(state_path: Path) -> dict[str, str]:
    environment = {
        "ASKVLM_DAEMON_STATE": str(state_path),
        "ASKVLM_DAEMON_COMMIT": "previous-release",
        "ASKVLM_EXTERNAL_QUEUE_DIR": str(state_path.parent / "test queue"),
        "LC_ALL": "C",
    }
    if os.name == "nt":
        environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return environment


def _launch(
    state_path: Path, install_base: Path | None, *, owner: int = 0
) -> tuple[subprocess.CompletedProcess[str], Path]:
    exec_record = state_path.with_name("execve.json")
    result = subprocess.run(  # noqa: S603 - repo interpreter, isolated environment and fixed runner
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-X",
            "utf8",
            "-c",
            _CHILD_LAUNCH,
            str(_LAUNCHER),
            str(install_base) if install_base is not None else "",
            str(owner),
            str(exec_record),
        ],
        cwd=state_path.parent,
        env=_environment(state_path),
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=15,
    )
    return result, exec_record


def _write_state(state_path: Path, root: str) -> None:
    state_path.write_text(
        json.dumps({"commit": _COMMIT, "root": root}), encoding="utf-8"
    )
    state_path.chmod(0o644)


def _write_marker(root: Path, commit: str) -> None:
    root.mkdir(parents=True)
    marker = root / "askvlm-install.json"
    marker.write_text(json.dumps({"commit": commit}), encoding="utf-8")


def _assert_refused(attempt: tuple[subprocess.CompletedProcess[str], Path]) -> None:
    result, exec_record = attempt
    assert result.returncode == 78, (result.stdout, result.stderr)
    assert not exec_record.exists()


def test_launcher_script_refuses_missing_state(state_path: Path) -> None:
    """Catch a script entry point that mishandles an absent state file."""
    _assert_refused(_launch(state_path, None))


@pytest.mark.parametrize(
    ("record", "commit"),
    [
        pytest.param(f"{_STATE_RECORD}{{", _COMMIT, id="malformed-json"),
        pytest.param(f"[{_STATE_RECORD}]", _COMMIT, id="non-object"),
        pytest.param(
            '{"commit": $commit, "root": $root, "commit": $commit}',
            _COMMIT,
            id="duplicate-key",
        ),
        pytest.param(
            '{"commit": $commit, "root": $root, "extra": true}',
            _COMMIT,
            id="extra-field",
        ),
        pytest.param('{"commit": $commit}', _COMMIT, id="missing-field"),
        pytest.param(_STATE_RECORD, _COMMIT.upper(), id="uppercase-commit"),
        pytest.param(_STATE_RECORD, _COMMIT[:-1], id="short-commit"),
    ],
)
def test_launcher_refuses_invalid_state_record(
    state_path: Path, install_base: Path, record: str, commit: str
) -> None:
    """Catch a permissive parser or commit validator admitting a launchable record."""
    root = install_base / commit
    _write_marker(root, commit)
    contents = Template(record).substitute(
        commit=json.dumps(commit), root=json.dumps(root.as_posix())
    )
    state_path.write_text(contents, encoding="utf-8")
    state_path.chmod(0o644)

    _assert_refused(_launch(state_path, install_base))


@pytest.mark.parametrize(
    "unselected",
    [pytest.param("other", id="mismatch"), pytest.param("../other", id="traversal")],
)
def test_launcher_refuses_root_from_state(
    state_path: Path, install_base: Path, unselected: str
) -> None:
    """Catch trust in a supplied path even when that tree has a matching marker."""
    _write_marker(install_base / _COMMIT, _COMMIT)
    other = install_base / unselected
    _write_marker(other.resolve(), _COMMIT)
    _write_state(state_path, other.as_posix())

    _assert_refused(_launch(state_path, install_base))


@pytest.mark.parametrize(
    "marker_commit",
    [pytest.param(None, id="missing"), pytest.param("0" * 40, id="wrong-commit")],
)
def test_launcher_refuses_unverified_install(
    state_path: Path, install_base: Path, marker_commit: str | None
) -> None:
    """Catch launch from a release whose install marker is absent or mismatched."""
    root = install_base / _COMMIT
    if marker_commit is None:
        root.mkdir(parents=True)
    else:
        _write_marker(root, marker_commit)
    _write_state(state_path, root.as_posix())

    _assert_refused(_launch(state_path, install_base))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux state ownership and modes")
@pytest.mark.parametrize(
    ("mode", "owner"),
    [
        pytest.param(0o644, 1000, id="non-root-owner"),
        pytest.param(0o664, 0, id="group-writable"),
        pytest.param(0o646, 0, id="world-writable"),
    ],
)
def test_launcher_refuses_untrusted_linux_state_permissions(
    state_path: Path, install_base: Path, mode: int, owner: int
) -> None:
    """Catch acceptance of state writable or owned by an identity other than root."""
    root = install_base / _COMMIT
    _write_marker(root, _COMMIT)
    _write_state(state_path, root.as_posix())
    state_path.chmod(mode)

    _assert_refused(_launch(state_path, install_base, owner=owner))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux no-follow state open")
def test_launcher_refuses_linux_state_symlink(
    state_path: Path, install_base: Path
) -> None:
    """Catch following a symlink even when its target would otherwise be accepted."""
    root = install_base / _COMMIT
    _write_marker(root, _COMMIT)
    target = state_path.with_name("trusted-target.json")
    _write_state(target, root.as_posix())
    state_path.symlink_to(target)

    _assert_refused(_launch(state_path, install_base))


def test_launcher_hands_selected_daemon_to_execve(
    state_path: Path, install_base: Path
) -> None:
    """Catch the wrong exec target or environment, and app imports before exec."""
    root = install_base / _COMMIT
    _write_marker(root, _COMMIT)
    _write_state(state_path, root.as_posix())

    result, exec_record = _launch(state_path, install_base)

    assert result.returncode == 0, (result.stdout, result.stderr)
    launch = json.loads(exec_record.read_text(encoding="utf-8"))
    executable = str(root / ".venv/bin/python")
    assert launch["executable"] == executable
    assert launch["argv"] == [
        executable,
        "-X",
        "utf8",
        str(root / "cli.py"),
        "external-transcribe-daemon",
    ]
    assert launch["env"] == {
        **_environment(state_path),
        "ASKVLM_DAEMON_COMMIT": _COMMIT,
    }
    assert not launch["non_stdlib_imports"]
