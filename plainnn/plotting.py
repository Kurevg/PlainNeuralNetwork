"""Plot windows and image export (see DOCS.md 11).

The parent process never imports matplotlib: it only checks that the package
is installed and starts separate ``spawn`` processes that draw the loss
curve in their own GUI event loop.  All matplotlib imports are lazy and
happen inside functions.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
from typing import Any, Iterable, List, Optional, Sequence

__all__ = [
    "MatplotlibMissingError",
    "matplotlib_available",
    "require_matplotlib",
    "save_plot",
    "show_plot",
    "wait_for_windows",
    "close_windows",
]

INSTALL_COMMAND = "pip install matplotlib"


class MatplotlibMissingError(RuntimeError):
    """Raised when matplotlib is required but is not installed."""


def matplotlib_available() -> bool:
    """Return True when the matplotlib package can be imported."""
    try:
        return importlib.util.find_spec("matplotlib") is not None
    except (ImportError, ValueError):
        return False


def require_matplotlib() -> None:
    """Raise :class:`MatplotlibMissingError` when matplotlib is not installed."""
    if not matplotlib_available():
        raise MatplotlibMissingError(
            "matplotlib is not installed. Install it with: " + INSTALL_COMMAND
        )


def _history_values(history: Iterable[float]) -> List[float]:
    """Convert a history into a plain list of floats."""
    return [float(value) for value in history]


def _draw_curve(
    values: Sequence[float],
    title: Optional[str] = None,
) -> Any:
    """Create a matplotlib figure with the loss curve and return the axes."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    axes.plot(range(1, len(values) + 1), list(values))
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Loss")
    if title:
        axes.set_title(title)
    else:
        axes.set_title("Loss curve")
    axes.grid(True)
    return axes


def save_plot(
    history: Iterable[float],
    path: str,
    title: Optional[str] = None,
) -> None:
    """Write the loss curve to ``path`` as an image using the Agg backend."""
    require_matplotlib()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    values = _history_values(history)
    axes = _draw_curve(values, title)
    figure = axes.get_figure()
    try:
        figure.savefig(path)
    finally:
        plt.close(figure)


def _plot_worker(
    values: Sequence[float],
    title: Optional[str] = None,
) -> None:
    """Child process entry point: draw the curve and show a blocking window."""
    import matplotlib

    backend = matplotlib.get_backend()
    if backend.lower() in ("agg", "pdf", "ps", "svg", "template", "cairo"):
        print(
            "Warning: no interactive graphical backend is available "
            "(matplotlib backend: {0}). Use --plot-out to save the plot "
            "as an image file instead.".format(backend)
        )
        return
    import matplotlib.pyplot as plt

    axes = _draw_curve(values, title)
    figure = axes.get_figure()
    plt.show()
    plt.close(figure)


def _start_process(
    target: Any,
    args: Sequence[Any],
) -> Any:
    """Start a spawn-context process; replaced by a stub in tests."""
    context = multiprocessing.get_context("spawn")
    return context.Process(target=target, args=list(args))


def show_plot(
    history: Iterable[float],
    title: Optional[str] = None,
) -> Any:
    """Open a loss-curve window in a separate process and return it."""
    require_matplotlib()
    values = _history_values(history)
    return _start_process(_plot_worker, (values, title))


def wait_for_windows(processes: Iterable[Any]) -> None:
    """Wait until every given process has finished."""
    for process in processes:
        process.join()


def close_windows(processes: Iterable[Any]) -> None:
    """Terminate the processes that are still running and join all of them."""
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join()
