import csv
from collections.abc import Sequence
from pathlib import Path

REAL, FAKE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
DIVERGING = ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647"]
MINUS, TIMES, PLUSMINUS, DELTA = "−", "×", "±", "Δ"  # noqa: RUF001


def style_axes(ax) -> None:
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def save_figure(fig, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, facecolor="white")
