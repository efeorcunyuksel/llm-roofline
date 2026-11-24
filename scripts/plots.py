"""Figures: measured vs predicted tokens/s per -ngl, and residuals.

  python scripts/plots.py [--predictions data/processed/predictions_committed.json]
                          [--residuals data/processed/residuals_<stamp>.csv]

Without --residuals only the committed predictions are drawn (useful before the
test runs). Writes figures/sweep_<model>.png and .pdf.

  python scripts/plots.py --paper

Final figures fig1_sweep ... fig5_p8idle (PNG 300 dpi and PDF) in paper/figures/, from
residuals_final.csv, final_analysis.json and the raw test batches (IQR from samples_ns).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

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


# --------------------------------------------------------------------------- paper figures
PAPER_DIR = common.REPO_ROOT / "paper" / "figures"
MODEL_ORDER = ["qwen2.5-7b-instruct-q8_0", "qwen2.5-14b-instruct-q4_k_m", "qwen2.5-7b-instruct-q4_k_m"]
MODEL_MARK = {"qwen2.5-7b-instruct-q8_0": ("o", "-"), "qwen2.5-14b-instruct-q4_k_m": ("s", "--"),
              "qwen2.5-7b-instruct-q4_k_m": ("^", ":")}
REGION_STYLE = {  # light greys plus hatching, so the regions survive grayscale printing
    "a_output_unit_only": ("#d9d8d2", "////", "(a) ngl 1"),
    "b_near_vram_limit": ("#ecebe6", "xxx", "(b) within 256 MiB of free VRAM"),
    "c_final_step": ("#d9d8d2", "....", "(c) final step"),
    "d_low_gpu_duty": ("#ecebe6", None, "(d) GPU share 0 < s <= 0.25"),
}


def _style(fig):
    for a_ in fig.axes:
        a_.grid(True, color=GRID, lw=0.6)
        a_.set_axisbelow(True)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
        a_.tick_params(colors=MUTED, labelsize=7.5)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    return png


def _short(mk: str) -> str:
    import analysis
    return analysis.SHORT[mk]


def _merged_legend(fig, axes, ncol, y):
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=ncol, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, y))


def fig_sweep(pred: dict, res: list[dict], used: dict, out_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    import analysis
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, mk in zip(axes, MODEL_ORDER):
        rows = pred["predictions"][mk]
        ngl = [r["ngl"] for r in rows]
        exceeds = [r["ngl"] for r in res if r["model"] == mk and r["vram_label_at_load"] == "exceeds"]
        if exceeds:
            ax.axvspan(min(exceeds) - 0.5, ngl[-1] + 0.5, color=GRID, zorder=0, label="labelled 'exceeds' at load")
        for key, lw in (("M1", 1.8), ("M2", 1.0), ("M3", 1.4)):
            ax.plot(ngl, [r[f"ts_{key}_fixed"] for r in rows], color=STYLE[key]["color"], ls=STYLE[key]["ls"],
                    lw=lw, label=STYLE[key]["label"])
        ax.plot(ngl, [r["ts_LIN_pred"] for r in rows], color=STYLE["LIN_pred"]["color"], ls=STYLE["LIN_pred"]["ls"],
                lw=1.8, label=STYLE["LIN_pred"]["label"])
        mres = [r for r in res if r["model"] == mk and r["t_meas"]]
        for flagged in (False, True):
            pts = [r for r in mres if bool(r["suspect_sysmem_fallback"]) == flagged]
            if not pts:
                continue
            x, y, lo, hi = [], [], [], []
            for r in pts:
                s = [t for run in used.get((mk, r["ngl"]), {}).values() for t in analysis.token_samples(run)]
                q1, q3 = np.percentile([1 / t for t in s], [25, 75])
                v = 1 / r["t_meas"]
                x.append(r["ngl"])
                y.append(v)
                lo.append(max(0.0, v - q1))
                hi.append(max(0.0, q3 - v))
            ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=3.6, mfc="white" if flagged else INK, mec=INK, ecolor=INK,
                        elinewidth=0.8, capsize=1.5, zorder=5,
                        label=("measured, fallback-flagged (not in H1-H3)" if flagged
                               else "measured (mean of sessions; bars: IQR of 10 reps)"))
        oom = [r["ngl"] for r in res if r["model"] == mk and r["oom"]]
        if oom:
            ax.plot(oom, [0] * len(oom), "x", color=INK, ms=5, mew=1.5, clip_on=False, zorder=6, label="out of memory")
        ax.set_ylim(bottom=0)
        ax.set_xlim(-1, ngl[-1] + 1)
        ax.set_title(_short(mk), loc="left", fontsize=9, color=INK)
        ax.set_xlabel("-ngl (offloaded units, output unit first)", fontsize=7)
    axes[0].set_ylabel("tokens / s", fontsize=8)
    _merged_legend(fig, axes, 3, -0.2)
    _style(fig)
    fig.tight_layout()
    p = _save(fig, out_dir, "fig1_sweep")
    plt.close(fig)
    return p


def fig_residuals(res: list[dict], out_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    for ax, mk in zip(axes, MODEL_ORDER):
        mres = sorted([r for r in res if r["model"] == mk and r["statuses"]], key=lambda r: r["ngl"])
        ngls = [r["ngl"] for r in mres]
        for i, r in enumerate(mres):
            st = REGION_STYLE.get(r["break_point"])
            if not st:
                continue
            lo = (ngls[i - 1] + r["ngl"]) / 2 if i else r["ngl"] - 0.5
            hi = (ngls[i + 1] + r["ngl"]) / 2 if i + 1 < len(ngls) else r["ngl"] + 0.5
            ax.axvspan(lo, hi, facecolor=st[0], hatch=st[1], edgecolor="#b5b4ad", lw=0, zorder=0)
        for yv in (-10, 10):
            ax.axhline(yv, color=MUTED, ls="--", lw=0.9)
        ax.axhline(0, color=MUTED, lw=0.6)
        ok = [r for r in mres if r["err_pct_M1_fixed"] is not None]
        good = [r for r in ok if not r["suspect_sysmem_fallback"]]
        ax.plot([r["ngl"] for r in good], [r["err_pct_M1_fixed"] for r in good], "o-", ms=4, lw=0.8,
                color=STYLE["M1"]["color"], zorder=5)
        fl = [r for r in ok if r["suspect_sysmem_fallback"]]
        if fl:
            ax.plot([r["ngl"] for r in fl], [r["err_pct_M1_fixed"] for r in fl], "o", ms=4, mfc="white", mec=INK, zorder=5)
        oom = [r["ngl"] for r in mres if r["oom"]]
        if oom:
            ax.plot(oom, [-12.5] * len(oom), "x", color=INK, ms=5, mew=1.5, zorder=6)
        ax.set_ylim(-13.5, 13.5)
        ax.set_title(_short(mk), loc="left", fontsize=9, color=INK)
        ax.set_xlabel("-ngl (offloaded units, output unit first)", fontsize=7)
    axes[0].set_ylabel("M1 error, % of measured token time", fontsize=7.5)
    handles = [Patch(facecolor=v[0], hatch=v[1], edgecolor="#b5b4ad", label=v[2]) for v in REGION_STYLE.values()]
    handles += [Line2D([], [], color=MUTED, ls="--", label="H3 band +-10 %"),
                Line2D([], [], marker="o", color=STYLE["M1"]["color"], lw=0.8, label="M1 error (primary)"),
                Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="fallback-flagged (not in H3)"),
                Line2D([], [], marker="x", ls="", color=INK, label="out of memory")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.17))
    _style(fig)
    fig.tight_layout()
    p = _save(fig, out_dir, "fig2_residuals")
    plt.close(fig)
    return p


def fig_sessions(res: list[dict], fa: dict, out_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    ax = axes[0]
    for mk in MODEL_ORDER:
        pts = sorted([r for r in res if r["model"] == mk and r["session_diff_pct"] is not None
                      and not r["suspect_sysmem_fallback"]], key=lambda r: r["ngl"])
        mk_, ls = MODEL_MARK[mk]
        ax.plot([r["ngl"] for r in pts], [r["session_diff_pct"] for r in pts], marker=mk_, ls=ls, lw=0.9, ms=4,
                color=INK, mfc="white", label=_short(mk))
    ax.set_title("(a) test day2 vs day1 (confirmatory)", loc="left", fontsize=8.5, color=INK)
    ax.set_ylabel("difference in token time, %", fontsize=8)
    ax = axes[1]
    styles = {"exploratory_state2_1120": ("replica state2_1120", "#2a78d6", True),
              "default_profile_1120": ("default-profile batch ('maxperf' label)", "#eb6834", False)}
    for key, (lab, col, filled) in styles.items():
        for mk in MODEL_ORDER:
            pts = [r for r in fa["replicates"][key]["rows"] if r["model"] == mk]
            if pts:
                ax.plot([r["ngl"] for r in pts], [r["diff_pct"] for r in pts], marker=MODEL_MARK[mk][0], ls="none",
                        ms=4, color=col, mfc=col if filled else "white", label=f"{lab}, {_short(mk)}")
    ax.set_title("(b) other batches vs confirmatory mean (outside H1-H3)", loc="left", fontsize=8.5, color=INK)
    for a_ in axes:
        a_.axhline(0, color=MUTED, lw=0.6)
        a_.set_xlabel("-ngl", fontsize=7.5)
        a_.legend(fontsize=5.8, frameon=False, loc="upper left")
    _style(fig)
    fig.tight_layout()
    p = _save(fig, out_dir, "fig3_sessions")
    plt.close(fig)
    return p


def fig_clocks(res: list[dict], out_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 5.6), sharex="col")
    for j, mk in enumerate(MODEL_ORDER):
        pts = sorted([r for r in res if r["model"] == mk and r["t_meas"]], key=lambda r: r["ngl"])
        x = [r["ngl"] for r in pts]
        axes[0][j].plot(x, [r["mem_clock_mhz"] for r in pts], "o-", color=INK, ms=3.5, lw=0.9)
        axes[1][j].plot(x, [r["sm_clock_mhz"] for r in pts], "s-", color=INK, ms=3.5, lw=0.9, mfc="white")
        resid = [1e3 * (r["t_meas"] - r["t_M1_fixed"]) for r in pts]
        dti = [1e3 * r["pstate_dt_s"] if r["pstate_dt_s"] is not None else 0.0 for r in pts]
        axes[2][j].bar(x, resid, width=0.8, color="#b5b4ad", label="M1 residual (measured - M1)")
        axes[2][j].plot(x, dti, "o", color=STYLE["M1"]["color"], ms=3.5, label="Delta t_i, mechanism (i)")
        axes[2][j].axhline(0, color=MUTED, lw=0.6)
        axes[0][j].set_title(_short(mk), loc="left", fontsize=9, color=INK)
        axes[0][j].set_ylim(6500, 8500)
        axes[1][j].set_ylim(2000, 2700)
        axes[2][j].set_xlabel("-ngl", fontsize=7.5)
    axes[0][0].set_ylabel("memory clock, MHz", fontsize=7.5)
    axes[1][0].set_ylabel("SM clock, MHz", fontsize=7.5)
    axes[2][0].set_ylabel("ms per token", fontsize=7.5)
    axes[2][0].legend(fontsize=6.3, frameon=False, loc="upper right")
    _style(fig)
    fig.tight_layout()
    p = _save(fig, out_dir, "fig4_clocks")
    plt.close(fig)
    return p


def fig_p8idle(pred: dict, res: list[dict], fa: dict, out_dir: Path) -> Path:
    import matplotlib.pyplot as plt
    e8 = fa["exploratory_p8idle"]["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    for ax, mk in zip(axes, MODEL_ORDER):
        rows = [r for r in e8 if r["model"] == mk]
        xmax = max(r["ngl"] for r in rows)
        pr = pred["predictions"][mk][: xmax + 1]
        ax.axhline(1, color=MUTED, lw=0.7)
        ax.plot([p["ngl"] for p in pr], [pr[0]["t_M1_fixed"] / p["t_M1_fixed"] for p in pr], color=STYLE["M1"]["color"],
                ls="-", lw=1.4, label="M1 (P0 clocks), committed")
        tst = sorted([r for r in res if r["model"] == mk and r["t_meas"] and r["ngl"] <= xmax], key=lambda r: r["ngl"])
        t0 = next(r["t_meas"] for r in tst if r["ngl"] == 0)
        ax.plot([r["ngl"] for r in tst], [t0 / r["t_meas"] for r in tst], "o--", color=INK, ms=3.8, lw=0.9,
                label="measured, P0-idle test sessions (mean)")
        ax.plot([r["ngl"] for r in rows], [r["ratio_to_ngl0"] for r in rows], "s-", color=INK, mfc="white", ms=4.2,
                lw=1.2, label="measured, p8idle session")
        ax.plot([r["ngl"] for r in rows], [r["ratio_m1_i"] for r in rows], "^:", color=STYLE["M3"]["color"], ms=4.2,
                lw=1.2, label="M1 + Delta t_i at the measured clocks")
        for r in rows:
            if r["ngl"]:
                ax.annotate(r["pstate_gen"] + ("*" if r["cv_above_3"] else ""), (r["ngl"], r["ratio_to_ngl0"]),
                            textcoords="offset points", xytext=(0, -10), ha="center", fontsize=5.8, color=MUTED)
        ax.set_title(_short(mk), loc="left", fontsize=9, color=INK)
        ax.set_xlabel("-ngl", fontsize=7.5)
    axes[0].set_ylabel("tokens/s relative to ngl 0 of the session", fontsize=7.2)
    _merged_legend(fig, axes[:1], 2, -0.17)
    fig.suptitle("EXPLORATORY, outside H1-H3. Labels: P-state during generation in the p8idle session; * CV > 3 %",
                 fontsize=7.5, color=MUTED, x=0.01, ha="left")
    _style(fig)
    fig.tight_layout()
    p = _save(fig, out_dir, "fig5_p8idle")
    plt.close(fig)
    return p


def paper_figures(out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import analysis
    pred = common.read_json(common.DATA_PROCESSED / "predictions_committed.json")
    res = analysis.read_residuals(common.DATA_PROCESSED / "residuals_final.csv")
    fa = common.read_json(common.DATA_PROCESSED / "final_analysis.json")
    test_rows = [r for b in analysis.TEST_BATCHES for r in analysis.batch_rows(b) if r.get("phase") == "test"]
    used = analysis.used_runs(test_rows)
    return [fig_sweep(pred, res, used, out_dir), fig_residuals(res, out_dir), fig_sessions(res, fa, out_dir),
            fig_clocks(res, out_dir), fig_p8idle(pred, res, fa, out_dir)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=common.DATA_PROCESSED / "predictions_committed.json")
    ap.add_argument("--residuals", type=Path, default=None)
    ap.add_argument("--set", default=None, help="parameter set to draw (default: the primary)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--paper", action="store_true",
                    help="final figures fig1-fig5 into paper/figures/ (needs residuals_final.csv and "
                         "final_analysis.json: predict.py evaluate --tag final, then analysis.py)")
    a = ap.parse_args(argv)
    if a.paper:
        for p in paper_figures(a.out or PAPER_DIR):
            print(p)
        return 0
    a.out = a.out or common.FIGURES_DIR
    pred = common.read_json(a.predictions)
    pset = a.set or pred["primary"]["parameter_set"]
    res = read_residuals(a.residuals)
    for mk, rows in pred["predictions"].items():
        print(plot_model(mk, rows, res.get(mk, []), pset, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
