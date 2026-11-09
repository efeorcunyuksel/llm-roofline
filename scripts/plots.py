"""Figures: measured vs predicted tokens/s per -ngl, and residuals.

  python scripts/plots.py [--predictions data/processed/predictions_committed.json]
                          [--residuals data/processed/residuals_<stamp>.csv]

Without --residuals only the committed predictions are drawn (useful before the
test runs). Writes figures/sweep_<model>.png and .pdf.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

# Categorical slots 1-4 (blue, orange, aqua, yellow); line style is a second cue besides colour.
STYLE = {
    "M1": {"color": "#2a78d6", "ls": "-", "label": "M1 (two bandwidths, sequential)"},
    "M2": {"color": "#eb6834", "ls": "--", "label": "M2 (M1 + split penalty d)"},
    "LIN_pred": {"color": "#1baf7a", "ls": ":", "label": "linear-speedup baseline"},
    "M3": {"color": "#eda100", "ls": "-.", "label": "M3 (overlap, max of devices)"},
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def read_residuals(path: Path | None) -> dict:
    if not path:
        return {}
    out: dict = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["model"], []).append(r)
    return out


def plot_model(mk: str, rows: list[dict], res: list[dict], pset: str, out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_meas = bool(res)
    fig, axes = plt.subplots(2 if has_meas else 1, 1, figsize=(6.4, 6.2 if has_meas else 3.8),
                             sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.4]} if has_meas else None)
    ax = axes[0][0]
    ngl = [r["ngl"] for r in rows]
    exceeds = [r["ngl"] for r in rows if r["vram_label"] == "exceeds"]
    if exceeds:
        ax.axvspan(min(exceeds) - 0.5, max(exceeds) + 0.5, color=GRID, zorder=0,
                   label="predicted not to fit in VRAM")
    for key in ("M1", "M2", "M3"):
        ax.plot(ngl, [r[f"ts_{key}_{pset}"] for r in rows], color=STYLE[key]["color"],
                ls=STYLE[key]["ls"], lw=2, label=STYLE[key]["label"])
    ax.plot(ngl, [r["ts_LIN_pred"] for r in rows], color=STYLE["LIN_pred"]["color"],
            ls=STYLE["LIN_pred"]["ls"], lw=2, label=STYLE["LIN_pred"]["label"])
    if has_meas:
        ok = [r for r in res if r["t_meas"] not in ("", None)]
        ax.plot([int(r["ngl"]) for r in ok], [1 / float(r["t_meas"]) for r in ok], "o",
                color=INK, ms=5, label="measured (median of runs)", zorder=5)
        oom = [int(r["ngl"]) for r in res if r["oom"] == "True"]
        if oom:
            ymin = ax.get_ylim()[0]
            ax.plot(oom, [ymin] * len(oom), "x", color=INK, ms=7, mew=2, clip_on=False,
                    label="out of memory", zorder=5)
    ax.set_ylabel("tokens / s")
    ax.set_title(mk, loc="left", fontsize=10, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    if has_meas:
        ax2 = axes[1][0]
        ax2.axhline(0, color=MUTED, lw=1)
        for key, col in (("M1", f"err_pct_M1_{pset}"), ("M2", f"err_pct_M2_{pset}"),
                         ("M3", f"err_pct_M3_{pset}"), ("LIN_pred", "err_pct_LIN_pred")):
            pts = [(int(r["ngl"]), float(r[col])) for r in res if r.get(col) not in ("", None)]
            if pts:
                ax2.plot(*zip(*pts), marker="o", ms=4, color=STYLE[key]["color"],
                         ls=STYLE[key]["ls"], lw=1.5)
        ax2.set_ylabel("error, % of t")
        ax2.set_xlabel("-ngl (offloaded units: output layer first)")
    else:
        ax.set_xlabel("-ngl (offloaded units: output layer first)")
    for a_ in fig.axes:
        a_.grid(True, color=GRID, lw=0.8)
        a_.set_axisbelow(True)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
        a_.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"sweep_{mk}.png"
    fig.savefig(png, dpi=200)
    fig.savefig(out_dir / f"sweep_{mk}.pdf")
    plt.close(fig)
    return png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=common.DATA_PROCESSED / "predictions_committed.json")
    ap.add_argument("--residuals", type=Path, default=None)
    ap.add_argument("--set", default=None, help="parameter set to draw (default: the primary)")
    ap.add_argument("--out", type=Path, default=common.FIGURES_DIR)
    a = ap.parse_args(argv)
    pred = common.read_json(a.predictions)
    pset = a.set or pred["primary"]["parameter_set"]
    res = read_residuals(a.residuals)
    for mk, rows in pred["predictions"].items():
        print(plot_model(mk, rows, res.get(mk, []), pset, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
