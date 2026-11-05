"""A fake System for testing probes without the real machine."""

from __future__ import annotations


class FakeSystem:
    """Replays recorded command output and file contents.

    commands: maps an argument tuple, e.g. ("sysctl", "-n", "hw.logicalcpu"),
              to its stdout. Anything not listed behaves like a failed command.
    files:    maps a path to its contents. Directories are derived from paths.
    """

    def __init__(
        self,
        platform: str,
        *,
        machine: str = "",
        release: str = "",
        mac_ver: str = "",
        cpu_count: int = 0,
        commands: dict[tuple[str, ...], str] | None = None,
        files: dict[str, str] | None = None,
        confstr: dict[str, str] | None = None,
    ) -> None:
        self.platform = platform
        self._machine = machine
        self._release = release
        self._mac_ver = mac_ver
        self._cpu_count = cpu_count
        self._commands = commands or {}
        self._files = files or {}
        self._confstr = confstr or {}
        self.calls: list[tuple[str, ...]] = []

    def run(self, *args: str, timeout: float = 5.0) -> str | None:
        self.calls.append(args)
        return self._commands.get(args)

    def read_text(self, path: str) -> str | None:
        return self._files.get(path)

    def listdir(self, path: str) -> list[str]:
        prefix = path.rstrip("/") + "/"
        names = {p[len(prefix) :].split("/")[0] for p in self._files if p.startswith(prefix)}
        return sorted(names)

    def machine(self) -> str:
        return self._machine

    def release(self) -> str:
        return self._release

    def mac_ver(self) -> str:
        return self._mac_ver

    def cpu_count(self) -> int:
        return self._cpu_count

    def confstr(self, name: str) -> str | None:
        return self._confstr.get(name)
