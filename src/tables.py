"""LaTeX tables generated from results/ -> paper/tables/ (no hand-copied numbers)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

bc = pd.read_csv(RES / "by_count.csv")
re24 = pd.read_csv(RES / "re24.csv", index_col=0)
summary = json.loads((RES / "summary.json").read_text())


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def sg(x, d=3):
    """Signed number aligned on the minus sign: $-$0.012 / phantom-minus 0.012."""
    if pd.isna(x):
        return "--"
    x = round(float(x), d) + 0.0  # avoid printing -0.000
    return (r"$-$" if x < 0 else r"\phantom{$-$}") + f"{abs(x):.{d}f}"


# ---- RE24
bases = {0: "---", 1: "1--", 2: "-2-", 3: "12-", 4: "--3", 5: "1-3", 6: "-23", 7: "123"}
lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Bases & 0 outs & 1 out & 2 outs \\", r"\midrule"]
for b, lab in bases.items():
    r = re24.loc[b]
    lines.append(f"\\texttt{{{lab}}} & {r['0']:.3f} & {r['1']:.3f} & {r['2']:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "re24.tex").write_text("\n".join(lines))

# ---- payoffs (count averages) and how many game states each count contributes
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{Average payoff over states} & \multicolumn{3}{c}{Outs $\times$ base states (of 24)} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
         r"Count & Pitches & $a$ & $b$ & $c$ & $d$ & enough data & $p$ matters & \% of pitches \\", r"\midrule"]
for _, r in bc.iterrows():
    lines.append(
        f"{r['count']} & {r.n:,} & {sg(r.a)} & {sg(r.b)} & {sg(r.c)} & {sg(r.d)} & {r.states_usable} & "
        f"{r.states_identified} & {100 * r.share_identified:.0f} \\\\")
lines += [r"\midrule",
          f"All & {summary['pitches_modeled']:,} & & & & & {summary['states_usable']} & {summary['states_identified']} & "
          f"{100 * summary['share_pitches_identified']:.0f} \\\\",
          r"\bottomrule", r"\end{tabular}"]
(OUT / "payoffs.tex").write_text("\n".join(lines))

# ---- behavior and perception by count
lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Behavioral $p$} & & \multicolumn{3}{c}{Observed (identified states)} "
         r"& \multicolumn{3}{c}{Equilibrium at $p^*$} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Count & $p_{obs}$ & $p_{mix}$ & $p^*$ & $q$ & $s_Z$ & $s_C$ & $q^*$ & $s_Z^*$ & $s_C^*$ & SSE \\",
         r"\midrule"]
for _, r in bc.iterrows():
    lines.append(f"{r['count']} & {f(r.p_obs)} & {f(r.p_edge)} & {f(r.p_star)} & {f(r.q_obs_id)} & {f(r.sZ_obs_id)} & "
                 f"{f(r.sC_obs_id)} & {f(r.q_star)} & {f(r.sZ_star)} & {f(r.sC_star)} & {f(r.loss_star)} \\\\")
lines += [r"\midrule",
          f"Pooled$^\\dagger$ & {summary['weighted_p_obs']:.3f} & {summary['weighted_p_edge']:.3f} & "
          f"{summary['p_star_pooled']:.3f} & & & & & & & \\\\",
          r"\bottomrule", r"\end{tabular}"]
(OUT / "perception.tex").write_text("\n".join(lines))

# ---- robustness: pooled p* under alternative choices
rob = [
    ("Main: count $\\times$ outs $\\times$ bases, $\\ge$30 pitches per cell", summary["states_identified"],
     summary["share_pitches_identified"], summary["p_star_pooled"]),
    ("Stricter: $\\ge$100 pitches per cell", summary["states_identified_min100"],
     summary["share_pitches_identified_min100"], summary["p_star_pooled_min100"]),
    ("Count-only games (outs and bases averaged)", summary["counts_identified_count_games"],
     summary["share_pitches_identified_count_games"],
     summary["p_star_pooled_count_games"]),
    ("Main, also fitting dominant-strategy states", summary["states_usable"], summary["share_pitches_usable"],
     summary["p_star_pooled_incl_degenerate"]),
]
lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Specification & Games & \% pitches & Pooled $p^*$ \\", r"\midrule"]
for lab, g, sh, ps in rob:
    lines.append(f"{lab} & {g} & {'--' if sh is None else f'{100 * sh:.0f}'} & {ps:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "robustness.tex").write_text("\n".join(lines))

# ---- appendix: optimal strategies in every usable game state, at the count's p_mix
states = pd.read_csv(RES / "states.csv")
u = states[states.usable].sort_values(["balls", "strikes", "outs", "bases"])
BASES = {0: "---", 1: "1--", 2: "-2-", 3: "12-", 4: "--3", 5: "1-3", 6: "-23", 7: "123"}
head = (r"Outs & Bases & Pitches & $q^*$ & Always swing & Act on signal & Never swing & Value \\"
        "\n" + r" & & & zone rate & $(S,S)$ & $(S,T)$ & $(T,T)$ & (runs) \\")
lines = [r"\begin{longtable}{rlrrrrrr}",
         r"\caption{Optimal strategies in every usable game state, solved at the count's $p_{mix}$. $q^*$ is the pitcher's "
         r"equilibrium probability of throwing in the zone; the next three columns are the batter's equilibrium probabilities "
         r"of always swinging, acting on what they see, and never swinging; Value is the batter's expected runs per pitch in "
         r"equilibrium. Bases: \texttt{1-3} = runners on first and third. $^\dagger$Dominant-strategy state.}"
         r"\label{tab:strategies}\\",
         r"\toprule", head, r"\midrule", r"\endfirsthead",
         r"\multicolumn{8}{l}{\small\itshape Table~\ref{tab:strategies}, continued}\\", r"\toprule", head, r"\midrule",
         r"\endhead", r"\bottomrule", r"\endfoot"]
first = True
for cnt, g in u.groupby("count", sort=False):
    pm = g.p_mix_count.iloc[0]
    if not first:
        lines.append(r"\midrule")
    first = False
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{Count {cnt}}} \\quad ($p_{{mix}}={pm:.3f}$, {len(g)} usable states)}} \\\\*")
    for _, r in g.iterrows():
        dag = "" if r.identified else r"$^\dagger$"
        lines.append(f"{r.outs} & \\texttt{{{BASES[r.bases]}}}{dag} & {r.n:,} & {r.q_mix:.2f} & {r.x_SS:.2f} & "
                     f"{r.x_ST:.2f} & {r.x_TT:.2f} & {sg(r.v_mix)} \\\\")
lines.append(r"\end{longtable}")
(OUT / "strategies.tex").write_text("\n".join(lines))

# ---- macros for numbers quoted in the text
s = summary
mac = {
    "NRaw": f"{s['pitches_raw']:,}", "NFilt": f"{s['pitches_after_walkoff_filter']:,}",
    "NMod": f"{s['pitches_modeled']:,}", "NGames": f"{s['games']:,}",
    "MinCell": str(s["min_cell"]), "NUsable": str(s["states_usable"]), "NIdent": str(s["states_identified"]),
    "ShareUsable": f"{100 * s['share_pitches_usable']:.0f}", "ShareIdent": f"{100 * s['share_pitches_identified']:.0f}",
    "LeagueQ": f"{s['league']['q']:.3f}", "LeagueSZ": f"{s['league']['sZ']:.3f}",
    "LeagueSC": f"{s['league']['sC']:.3f}",
    "PObs": f"{s['weighted_p_obs']:.3f}", "PEdge": f"{s['weighted_p_edge']:.3f}",
    "PStar": f"{s['p_star_pooled']:.3f}", "PStarAll": f"{s['p_star_pooled_incl_degenerate']:.3f}",
    "PStarHundred": f"{s['p_star_pooled_min100']:.3f}", "PStarCount": f"{s['p_star_pooled_count_games']:.3f}",
    "PitcherGain": f"{s['weighted_pitcher_gain_per100']:.2f}",
    "BatterGain": f"{s['weighted_batter_gain_per100']:.2f}",
    "ShareZoneBR": f"{100 * s['share_pitcher_prefers_zone']:.0f}",
}
(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()))
print("tables written to", OUT)
