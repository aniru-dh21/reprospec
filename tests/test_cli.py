import subprocess
import sys

import pytest

from reprospec import __version__
from reprospec.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help_and_exits_2(capsys):
    assert main([]) == 2
    assert "usage: reprospec" in capsys.readouterr().err


def test_python_dash_m_works():
    """The package runs as a module, which is how it will run in other envs."""
    result = subprocess.run(
        [sys.executable, "-m", "reprospec", "--version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout
