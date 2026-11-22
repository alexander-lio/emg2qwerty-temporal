"""Figures for the report (report/paper/figures/*.pdf).

Run from the repo root:  python report/paper/make_figures.py

Every number comes from PLAN.md or report/tables/ (the frozen analysis); the
source of each block is named next to it. Nothing here is computed from the
data or the models.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "paper" / "figures"
TABLES = ROOT / "report" / "tables"

# Categorical colours in fixed order (blue, orange, aqua), validated palette.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# --------------------------------------------------------------------------
# Figure 1: architecture comparison, val and test CER per seed.
# Source: PLAN.md "Stage 1 results, all seeds" (val per seed in its first
# paragraph, test windowed per seed in the table; latest retest values).
# --------------------------------------------------------------------------
STAGE1 = {  # model: (val per seed s0, s1, s2), (test windowed per seed)
    "BiLSTM": ((17.59, 18.19, 17.61), (20.51, 20.25, 18.76)),
    "CNN+BiLSTM": ((18.56, 17.21, 18.25), (20.40, 19.88, 20.75)),
    "BiGRU": ((18.61, 19.03, 19.12), (19.65, 19.65, 20.62)),
    "TDS": ((18.92, 19.41, 18.83), (20.55, 21.79, 21.09)),
    "UniLSTM": ((20.98, 21.29, 21.49), (23.02, 22.82, 22.11)),
    "Transformer": ((23.81, 24.70, 24.57), (25.65, 25.33, 25.78)),
}


def fig_architectures():
    # Dot plot, not bars: the axis does not start at 0, so lengths would mislead.
    fig, ax = plt.subplots(figsize=(5.5, 1.8))
    names = list(STAGE1)
    x = np.arange(len(names))
    for k, (label, color) in enumerate((("val", C1), ("test (windowed)", C2))):
        means = [np.mean(STAGE1[n][k]) for n in names]
        sds = [np.std(STAGE1[n][k], ddof=1) for n in names]
        xs = x + (k - 0.5) * 0.3
        for xi, n in zip(xs, names):
            ax.scatter([xi - 0.07] * 3, STAGE1[n][k], s=8, color=color, alpha=0.55, linewidth=0)
        ax.errorbar(xs + 0.04, means, yerr=sds, fmt="o", ms=4.5, color=color, mec="white", mew=0.6,
                    elinewidth=1, capsize=2, label=f"{label}: mean $\\pm$ sd (small dots: seeds)")
    ax.set_xticks(x, names)
    ax.set_ylabel("CER (%)")
    ax.set_ylim(16, 27)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    fig.savefig(OUT / "architectures.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: sampling rate. Source: PLAN.md "Stage 2e" results table (seed 0)
# and, for the 2 kHz three-seed mean +- sd, the Stage 1 table.
# --------------------------------------------------------------------------
RATES = [250, 500, 1000, 2000]
SR = {  # model: val per rate, test windowed per rate (seed 0)
    "TDS": ((22.88, 18.90, 18.17, 18.92), (24.21, 21.87, 20.40, 20.55)),
    "BiLSTM": ((21.75, 17.90, 16.95, 17.59), (22.04, 19.04, 18.02, 20.51)),
}


# Figures 2 and 3 are placed side by side at (close to) natural size, so their
# text is set at 8.5-9 pt to stay readable in print.
FS_SMALL = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
            "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5}


def fig_sampling_rate(ax_val, ax_test):
    for ax, k, title in ((ax_val, 0, "val"), (ax_test, 1, "test (windowed)")):
        for name, color, dx in (("TDS", C1, -0.03), ("BiLSTM", C2, 0.03)):
            ax.plot(RATES, SR[name][k], marker="o", ms=3.5, lw=1.5, color=color, label=name)
            seeds = STAGE1[name][k]
            ax.errorbar([2000 * 2 ** dx], [np.mean(seeds)], yerr=[np.std(seeds, ddof=1)], fmt="s", ms=3,
                        mfc="white", mec=color, ecolor=color, elinewidth=0.8, capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(RATES, ["250", "500", "1k", "2k"])
        ax.minorticks_off()
        ax.set_title(title, color=INK)
        ax.set_ylim(15.5, 25)
    ax_val.set_ylabel("CER (%)")
    ax_val.figure.supxlabel("sampling rate (Hz)", fontsize=9, color=INK, y=0.03)
    ax_val.errorbar([], [], yerr=[], fmt="s", ms=3, mfc="white", mec=MUTED, ecolor=MUTED,
                    label="3 seeds")
    ax_val.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.1,
                  labelspacing=0.3, handletextpad=0.4)


# --------------------------------------------------------------------------
# Figure 3: full-session minus windowed test CER per checkpoint.
# Source: report/tables/gap.csv (runs with predictions) and, for the three
# seed-0 runs whose checkpoints were lost, PLAN.md "Stage 1 seed-0 results"
# (bigru +2.11, cnn-rnn -0.80, unilstm -0.59).
# --------------------------------------------------------------------------
GAPS = {
    "TDS": [0.00, 0.00, 0.00],
    "UniLSTM": [-0.59, -0.35, -0.30],
    "CNN+BiLSTM": [-0.80, -0.95, -1.34],
    "BiGRU": [2.11, 0.06, 0.69],
    "BiLSTM": [0.67, 9.38, -1.86],
    "BiLSTM <2k": [-0.09, 4.19, 7.39],  # 250, 500, 1000 Hz
}


def fig_full_gap(ax):
    names = list(GAPS)[::-1]
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, n in enumerate(names):
        color = C2 if n.startswith("BiLSTM") else C1
        jitter = np.linspace(-0.15, 0.15, len(GAPS[n]))
        ax.scatter(GAPS[n], i + jitter, s=14, color=color, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("full $-$ windowed (points)")


# --------------------------------------------------------------------------
# Figure 4: errors by position in the decoding window, split into S/D/I.
# Source: report/tables/window_position_sdi.csv (runs with symmetric
# predictions: TDS s0+s1, BiGRU s1+s2, BiLSTM s0-s2).
# --------------------------------------------------------------------------
def fig_window_sdi():
    rows = list(csv.DictReader(open(TABLES / "window_position_sdi.csv")))
    bins = [c for c in rows[0] if c.endswith(" s")]
    groups = (("tds-e80", "TDS"), ("bigru-e80", "BiGRU"), ("bilstm-e80", "BiLSTM"))
    modes = (("windowed", "windowed"), ("symmetric", "symmetric (+1 s future)"))
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 2.9), sharex=True, sharey=True)
    x = np.arange(len(bins))
    for j, (g, gname) in enumerate(groups):
        for i, (mode, mname) in enumerate(modes):
            ax = axes[i][j]
            bottom = np.zeros(len(bins))
            for kind, color, label in (("sub", C1, "substitution"), ("del", C2, "deletion"),
                                       ("ins", C3, "insertion")):
                r = next(r for r in rows if r["group"] == g and r["decoding"] == mode and r["type"] == kind)
                v = np.array([float(r[b]) for b in bins])
                ax.bar(x, v, 0.8, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=0.6)
                bottom += v
            if i == 0:
                ax.set_title(gname, color=INK)
            if j == 0:
                ax.set_ylabel(f"{mname}\nerrors / 100 chars", fontsize=7)
            if i == 1:
                ax.set_xticks([0, 4.5, 9], ["0", "2", "4"])
                ax.set_xlabel("position in window (s)")
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=6.5, ncol=1)
    axes[0][0].set_ylim(0, 40)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    fig.savefig(OUT / "window_sdi.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architectures()
    with plt.rc_context(FS_SMALL):
        fig, axes = plt.subplots(1, 2, figsize=(3.1, 2.3), sharey=True)
        fig_sampling_rate(axes[0], axes[1])
        fig.tight_layout(w_pad=0.4, rect=(0, 0.02, 1, 1))
        fig.savefig(OUT / "sampling_rate.pdf")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(2.25, 2.3))
        fig_full_gap(ax)
        fig.tight_layout()
        fig.savefig(OUT / "full_gap.pdf")
        plt.close(fig)
    fig_window_sdi()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
