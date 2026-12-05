"""Tests for plainnn.plotting (see DOCS.md 11, 12)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from plainnn import plotting

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeProcess:
    """Minimal stand-in for multiprocessing.Process."""

    def __init__(self, alive: bool = False) -> None:
        """Check that init."""
        self.alive = alive
        self.terminated = False
        self.joined = False

    def is_alive(self) -> bool:
        """Check that is alive."""
        return self.alive

    def terminate(self) -> None:
        """Check that terminate."""
        self.terminated = True
        self.alive = False

    def join(self, timeout=None) -> None:
        """Check that join."""
        self.joined = True


def test_matplotlib_available_returns_bool() -> None:
    """Check that matplotlib available returns bool."""
    assert isinstance(plotting.matplotlib_available(), bool)


def test_require_matplotlib_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that require matplotlib raises when missing."""
    monkeypatch.setattr(plotting, "matplotlib_available", lambda: False)
    with pytest.raises(RuntimeError) as info:
        plotting.require_matplotlib()
    assert "matplotlib" in str(info.value)
    assert "pip install matplotlib" in str(info.value)
    assert isinstance(info.value, plotting.MatplotlibMissingError)


def test_require_matplotlib_passes_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that require matplotlib passes when available."""
    monkeypatch.setattr(plotting, "matplotlib_available", lambda: True)
    plotting.require_matplotlib()


def test_save_plot_creates_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that save plot creates png."""
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    target = tmp_path / "loss.png"
    plotting.save_plot([1.0, 0.5, 0.25], str(target), title="test")
    assert target.exists()
    assert target.stat().st_size > 0
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_show_plot_uses_stubbed_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that show plot uses stubbed launcher."""
    pytest.importorskip("matplotlib")
    started = {}

    def fake_start(target, args):
        """Check that fake start."""
        started["target"] = target
        started["args"] = list(args)
        return FakeProcess()

    monkeypatch.setattr(plotting, "_start_process", fake_start)
    process = plotting.show_plot([1.0, 0.5], title="hello")
    assert isinstance(process, FakeProcess)
    assert started["target"] is plotting._plot_worker
    assert started["args"][0] == [1.0, 0.5]
    assert started["args"][1] == "hello"


def test_show_plot_history_is_a_plain_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that show plot history is a plain list."""
    pytest.importorskip("matplotlib")
    captured = {}

    def fake_start(target, args):
        """Check that fake start."""
        captured["args"] = list(args)
        return FakeProcess()

    monkeypatch.setattr(plotting, "_start_process", fake_start)
    plotting.show_plot((value for value in [2.0, 1.0]))
    assert captured["args"][0] == [2.0, 1.0]
    assert isinstance(captured["args"][0], list)


def test_wait_for_windows_joins_all() -> None:
    """Check that wait for windows joins all."""
    first = FakeProcess()
    second = FakeProcess()
    plotting.wait_for_windows([first, second])
    assert first.joined and second.joined


def test_close_windows_terminates_and_joins() -> None:
    """Check that close windows terminates and joins."""
    alive = FakeProcess(alive=True)
    finished = FakeProcess(alive=False)
    plotting.close_windows([alive, finished])
    assert alive.terminated
    assert alive.joined
    assert not finished.terminated
    assert finished.joined


def test_import_does_not_import_matplotlib() -> None:
    """Check that import does not import matplotlib."""
    code = (
        "import sys; import plainnn.plotting; "
        "print('matplotlib' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
