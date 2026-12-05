"""Figures for the paper (PDF for LaTeX + PNG for quick viewing) -> paper/figures/."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from model import solve

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- palette (reference instance, light mode) ----
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"  # categorical slots 1-4
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.titlelocation": "left", "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
})

bc = pd.read_csv(RES / "by_count.csv")
states = pd.read_csv(RES / "states.csv")
curves = pd.read_csv(RES / "eq_curves.csv")
summary = json.loads((RES / "summary.json").read_text())
COUNTS = list(bc["count"])
IDENT = (bc.states_identified > 0).values  # counts with at least one identified state
X = np.arange(12)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def shade_no_usable_state(ax):
    for i in np.where(~IDENT)[0]:
        ax.axvspan(i - 0.45, i + 0.45, color="#f3f3f3", zorder=0, lw=0)


def count_axis(ax):
    ax.set_xticks(X, COUNTS)
    ax.set_xlim(-0.6, 11.6)
    ax.set_xlabel("Count (balls-strikes)")
    ax.grid(axis="x", visible=False)


def dot(ax, x, y, color, lo=None, hi=None, label=None, marker="o"):
    if lo is not None:
        ax.vlines(x, lo, hi, color=color, lw=1.4, zorder=2)
    ax.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=1.2, zorder=3,
               label=label, marker=marker)


# ---------------------------------------------------------------- 1. graphical solution
def fig_game():
    """Each row of the 4x2 game is a line in q; the batter takes the highest line and
    the pitcher picks the q where that highest line is lowest."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=False)
    qs = np.linspace(0, 1, 201)
    for ax, cnt in zip(axes, ["0-0", "0-2"]):
        r = states[(states["count"] == cnt) & (states.outs == 0) & (states.bases == 0)].iloc[0]
        p = float(bc.loc[bc["count"] == cnt, "p_edge"].iloc[0])  # the count's p_mix
        a, b, c, d = r.a, r.b, r.c, r.d
        rows = {"(S,S)": (a, b), "(S,T)": (p * a + (1 - p) * c, (1 - p) * b + p * d),
                "(T,S)": (p * c + (1 - p) * a, (1 - p) * d + p * b), "(T,T)": (c, d)}
        lines = {k: q * z + (1 - q) * cc for k, (z, cc) in rows.items() for q in [qs]}
        env = np.max(np.vstack(list(lines.values())), axis=0)
        ax.plot(qs, env, color="#d9d9d9", lw=6, solid_capstyle="round", zorder=1)
        style = {"(S,S)": (S1, "-"), "(S,T)": (S2, "-"), "(T,T)": (S3, "-"), "(T,S)": (INK2, (0, (3, 2)))}
        for k, y in lines.items():
            col, ls = style[k]
            ax.plot(qs, y, color=col, lw=1.6, ls=ls, zorder=2, label=k)
        eq = solve(a, b, c, d, p)
        qx, vy = float(eq["q"]), float(eq["v"])
        ax.scatter(qx, vy, s=40, color=INK, edgecolor="white", lw=1.2, zorder=4)
        ax.annotate(f"$q^*$ = {qx:.2f}", (qx, vy), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        ax.set_title(f"{cnt}, bases empty, 0 outs, $p_{{mix}}$ = {p:.2f}")
        ax.set_xlabel("Pitcher's zone rate q")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Batter payoff (runs per pitch)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color="#d9d9d9", lw=6, label="batter's best row (upper envelope)"))
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
    save(fig, "fig2_game")


# ---------------------------------------------------------------- 2. payoffs
def fig_payoffs():
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    shade_no_usable_state(ax)
    ax.axhline(0, color=AXIS, lw=0.8)
    specs = [("a", "a: swing at zone", S1, -0.21), ("b", "b: swing at chase", S2, -0.07),
             ("c", "c: take zone", S3, 0.07), ("d", "d: take chase", S4, 0.21)]
    for k, lab, col, dx in specs:
        dot(ax, X + dx, bc[k], col, label=lab)
    count_axis(ax)
    ax.set_ylabel("Mean ΔER (runs per pitch, batter)")
    ax.set_title("Payoffs a, b, c, d by count (averaged over outs and base states)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.2), handletextpad=0.2, columnspacing=1.2)
    ax.text(9, ax.get_ylim()[1], "shaded: no usable state", ha="center", va="top",
            fontsize=7, color=INK2)
    save(fig, "fig1_payoffs")


# ---------------------------------------------------------------- 3. behavior
def fig_behavior():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    shade_no_usable_state(ax)
    specs = [("q_obs", "Zone rate  q", S1), ("sZ_obs", "Zone swing rate  $s_Z$", S2),
             ("sC_obs", "Chase swing rate  $s_C$", S3)]
    for k, lab, col in specs:
        for b0 in range(4):
            ax.plot(X[3 * b0:3 * b0 + 3], bc[k][3 * b0:3 * b0 + 3], color=col, lw=1.6, zorder=2)
        dot(ax, X, bc[k], col, label=lab)
    count_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("Observed pitcher and batter behavior, MLB 2025 (lines join counts with equal balls)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    save(fig, "fig3_behavior")


# ---------------------------------------------------------------- 4. p estimates
def fig_p():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    shade_no_usable_state(ax)
    dot(ax, X - 0.2, bc.p_obs, S1, label="$p_{obs}$ (balanced accuracy)")
    dot(ax, X, bc.p_edge, S2, label="$p_{mix}$ (mixed-strategy implied)")
    dot(ax, X + 0.2, bc.p_star, S3, label="$p^*$ (equilibrium fit)")
    count_axis(ax)
    ax.set_ylim(0.48, 0.9)
    ax.set_ylabel("Perception p")
    ax.set_title("Three estimates of batter perception p by count")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3, columnspacing=1.0)
    save(fig, "fig4_p_estimates")


# ---------------------------------------------------------------- 5. equilibrium curves
def fig_curves():
    ident = [c for c, i in zip(COUNTS, IDENT) if i]
    fig, axes = plt.subplots(4, 3, figsize=(6.8, 9.0), sharex=True, sharey=True)
    for ax in axes.ravel()[len(ident):]:
        ax.axis("off")
    specs = [("q", "q_obs_id", "Zone rate $q$ = P(pitch in zone)", S1),
             ("sZ", "sZ_obs_id", "Zone swing rate $s_Z$ = P(swing | zone)", S2),
             ("sC", "sC_obs_id", "Chase swing rate $s_C$ = P(swing | chase)", S3)]
    for ax, cnt in zip(axes.ravel(), ident):
        c = curves[curves["count"] == cnt]
        r = bc[bc["count"] == cnt].iloc[0]
        for m, mo, lab, col in specs:
            # break the line where the equilibrium jumps between regimes
            y = c[m].values.astype(float)
            jump = np.r_[False, np.abs(np.diff(y)) > 0.1]
            y = np.where(jump, np.nan, y)
            ax.plot(c.p, y, color=col, lw=1.5)
            ax.axhline(r[mo], color=col, lw=1.0, ls=(0, (4, 2)), alpha=0.9)
        # p* sits on the left edge in several counts, so draw it slightly inside and label its value
        ps = max(r.p_star, 0.503)
        ax.axvline(ps, color=INK, lw=0.9)
        ax.axvline(r.p_edge, color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.text(ps + 0.012, 0.03, f"$p^*$={r.p_star:.2f}", fontsize=6.5, color=INK, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
        n_states = int(r.states_identified)
        ax.set_title(f"Count {cnt}  ({n_states} state{'s' if n_states != 1 else ''})")
        ax.set_xlim(0.5, 1); ax.set_ylim(0, 1)
    for ax in axes.ravel()[:len(ident)]:
        ax.set_xlabel("Batter perception $p$")
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Probability")
    handles = [Line2D([], [], color=col, lw=1.5, label=lab) for _, _, lab, col in specs]
    handles += [Line2D([], [], color=INK2, lw=1.5, label="Solid: equilibrium prediction"),
                Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 2)), label="Dashed: MLB 2025 (same color)"),
                Line2D([], [], color=INK, lw=0.9, label="$p^*$: best-fitting $p$ for the count"),
                Line2D([], [], color=INK2, lw=0.8, ls=(0, (1, 2)), label="$p_{mix}$: $p$ implied by MLB swing rates")]
    fig.legend(handles=handles, loc="upper left", ncol=1, bbox_to_anchor=(0.69, 0.225), fontsize=6.6,
               handlelength=1.8, title="3-0 not shown: no usable state", title_fontsize=6.6)
    fig.suptitle("Equilibrium vs MLB by count, as batter perception $p$ varies\n"
                 "(both averaged over the count's identified outs × base states, weighted by pitches)",
                 x=0.02, ha="left", fontsize=9, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig5_eq_curves")


# ---------------------------------------------------------------- 5b. outs
def fig_outs():
    by_outs = pd.read_csv(RES / "by_count_outs.csv")
    OUT_COLS = ["#84b9f3", "#2370cd", "#0e3d7e"]  # ordinal blue ramp: 0, 1, 2 outs
    cols = [("q", "Zone rate $q$ = P(pitch in zone)"), ("sZ", "Zone swing rate $s_Z$ = P(swing | zone)"),
            ("sC", "Chase swing rate $s_C$ = P(swing | chase)")]
    rows = [("eq", "Equilibrium at $p_{mix}$"), ("obs", "MLB 2025")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.2), sharey=True)
    for i, (suffix, row_lab) in enumerate(rows):
        for j, (m, col_lab) in enumerate(cols):
            ax = axes[i, j]
            for o in range(3):
                d = by_outs[by_outs.outs == o].set_index("count").reindex(COUNTS)
                y = d[f"{m}_{suffix}"].values
                for b0 in range(4):  # connect counts with the same number of balls
                    ax.plot(X[3 * b0:3 * b0 + 3], y[3 * b0:3 * b0 + 3], color=OUT_COLS[o], lw=1.4, zorder=2)
                ax.scatter(X, y, s=22, color=OUT_COLS[o], edgecolor="white", linewidth=1.0, zorder=3,
                           label=f"{o} out{'s' if o != 1 else ''}")
            ax.set_xticks(X, COUNTS, rotation=90, fontsize=7)
            ax.set_xlim(-0.6, 11.6); ax.set_ylim(0, 1)
            ax.grid(axis="x", visible=False)
            ax.set_title(col_lab if i == 0 else "", fontsize=8)
            if i == 1:
                ax.set_xlabel("Count (balls-strikes)")
        axes[i, 0].set_ylabel(f"{row_lab}\nprobability")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("How the number of outs changes play, by count "
                 "(averaged over identified base states, weighted by pitches; 3-0 has no usable state)",
                 x=0.02, ha="left", fontsize=8.5, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "fig7_outs")


# ---------------------------------------------------------------- 6. predicted vs observed
def fig_fit():
    ident = bc[IDENT]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    for ax, (o, s1, lab) in zip(axes, [("q_obs_id", "q_star", "Zone rate q"),
                                       ("sZ_obs_id", "sZ_star", "Zone swing $s_Z$"),
                                       ("sC_obs_id", "sC_star", "Chase swing $s_C$")]):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
        ax.scatter(ident[o], ident[s1], s=30, color=S1, edgecolor="white", lw=1, zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(lab)
        ax.set_xlabel("MLB observed")
    axes[0].set_ylabel("Equilibrium at $p^*$")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_fit")


# ---------------------------------------------------------------- 7. exploitability
def fig_exploit():
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    shade_no_usable_state(ax)
    w = 0.36
    ax.bar(X - w / 2 - 0.01, 100 * bc.pitcher_gain, w, color=S1, label="Pitcher (best response to MLB batters)")
    ax.bar(X + w / 2 + 0.01, 100 * bc.batter_gain, w, color=S2, label="Batter (best response to MLB pitchers)")
    count_axis(ax)
    ax.set_ylabel("Runs per 100 pitches")
    ax.set_title("How much each side could gain by deviating from MLB play")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    save(fig, "fig8_exploitability")


for f in (fig_game, fig_outs, fig_payoffs, fig_behavior, fig_p, fig_curves, fig_fit, fig_exploit):
    f()
print("figures written to", OUT)
