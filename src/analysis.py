"""Full pipeline: run expectancy -> per-pitch dER -> payoffs a,b,c,d per game state
(count x outs x bases) -> equilibria and p* fits -> summaries by count.

Writes everything to results/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import balanced_accuracy, behavioral, frontier_p, solve

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
SEASON = 2025

COUNTS = [(b, s) for b in range(4) for s in range(3)]
COUNT_LABELS = [f"{b}-{s}" for b, s in COUNTS]
CELLS = ["ZS", "CS", "ZT", "CT"]  # a, b, c, d
SWING = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
TAKE = {"ball", "blocked_ball", "called_strike", "hit_by_pitch"}
BUNT_EVENTS = {"sac_bunt", "sac_bunt_double_play"}

# At p = 1 exactly the batter's equilibrium strategy can be non-unique, so grids stop
# just short of perfect perception.
P_GRID = np.round(np.linspace(0.5, 0.999, 500), 4)  # p, step .001
# A game state is used only if each of its four (location, action) cells has at least
# this many pitches; thinner states give unreliable payoff averages.
MIN_CELL = 30

# --------------------------------------------------------------------------- data
df = pd.read_parquet(ROOT / "data" / f"statcast_{SEASON}.parquet")
df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
n_raw = len(df)

# Half-innings in the bottom of the 9th or later can end on a walk-off before three
# outs, which truncates "runs to end of inning"; drop them (standard RE practice).
df = df[~((df.inning >= 9) & (df.inning_topbot == "Bot"))].reset_index(drop=True)
df["half"] = df.groupby(["game_pk", "inning", "inning_topbot"]).ngroup()

df["bases"] = (df.on_1b.notna().astype(int) + 2 * df.on_2b.notna().astype(int)
               + 4 * df.on_3b.notna().astype(int))
df["outs"] = df.outs_when_up.astype(int)
df["balls"] = df.balls.astype(int).clip(0, 3)
df["strikes"] = df.strikes.astype(int).clip(0, 2)
df["bat_score"] = df.bat_score.astype(int)
df["post_bat_score"] = df.post_bat_score.astype(int)
df["state"] = ((df.outs * 8 + df.bases) * 4 + df.balls) * 3 + df.strikes  # 0..287

# ------------------------------------------------------------- run expectancy (RE288)
end_runs = df.groupby("half")[["bat_score", "post_bat_score"]].max().max(axis=1)
df["end_runs"] = df.half.map(end_runs)
df["runs_rest"] = df.end_runs - df.bat_score
re288 = df.groupby("state").runs_rest.mean()
assert len(re288) == 288, len(re288)
df["ER_pre"] = df.state.map(re288)

# post state = state at the next pitch of the same half-inning; after the last pitch
# of a half-inning the inning is over, so ER_post = 0.
nxt_same = df.half.shift(-1) == df.half
df["ER_post"] = np.where(nxt_same, df.ER_pre.shift(-1), 0.0)
df["runs_scored"] = np.where(nxt_same, df.bat_score.shift(-1) - df.bat_score,
                             df.end_runs - df.bat_score)
df["dER"] = df.ER_post - df.ER_pre + df.runs_scored

# RE24 (bases x outs at the start of PAs) for the paper's table
re24 = (df[(df.balls == 0) & (df.strikes == 0) & (df.pitch_number == 1)]
        .groupby(["bases", "outs"]).runs_rest.mean().unstack())
re24.to_csv(RES / "re24.csv")
re288.to_csv(RES / "re288.csv")

# ----------------------------------------------------------------- classification
zone = df.zone.astype(float)
df["zc"] = np.where(zone.between(1, 9), "Z", np.where(zone >= 11, "C", None))
df["act"] = np.where(df.description.isin(SWING), "S",
                     np.where(df.description.isin(TAKE), "T", None))
use = df.zc.notna() & df.act.notna() & ~df.events.isin(BUNT_EVENTS)
pit = df.loc[use, ["game_pk", "balls", "strikes", "outs", "bases", "zc", "act", "dER"]].copy()
pit["count_i"] = pit.balls * 3 + pit.strikes
# game state = (count, outs, bases): 12 x 3 x 8 = 288 games
pit["sid"] = (pit.count_i * 3 + pit.outs) * 8 + pit.bases
pit["cell_i"] = (pit["zc"] + pit["act"]).map({c: i for i, c in enumerate(CELLS)})
print(f"pitches: raw {n_raw:,}; after walk-off filter {len(df):,}; modeled {len(pit):,}")

NS = 288
S_state = np.zeros((NS, 4)); N_state = np.zeros((NS, 4))
np.add.at(S_state, (pit.sid.values, pit.cell_i.values), pit.dER.values)
np.add.at(N_state, (pit.sid.values, pit.cell_i.values), 1)
S_count = np.zeros((12, 4)); N_count = np.zeros((12, 4))
np.add.at(S_count, (pit.count_i.values, pit.cell_i.values), pit.dER.values)
np.add.at(N_count, (pit.count_i.values, pit.cell_i.values), 1)
state_count = np.arange(NS) // 24          # count index of each state
state_outs = (np.arange(NS) // 8) % 3
state_bases = np.arange(NS) % 8


def summarize(Ssum, Nsum):
    """From cell sums (..., 4) to payoffs and observed behavior."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = Ssum / Nsum  # a, b, c, d
        nZ = Nsum[..., 0] + Nsum[..., 2]
        nC = Nsum[..., 1] + Nsum[..., 3]
        return {
            "a": pay[..., 0], "b": pay[..., 1], "c": pay[..., 2], "d": pay[..., 3],
            "q": nZ / (nZ + nC), "sZ": Nsum[..., 0] / nZ, "sC": Nsum[..., 1] / nC,
            "n": nZ + nC,
        }


def equilibria(st):
    """Equilibrium (q, sZ, sC, v) for each game on the p grid, and the squared-error
    distance to observed (q, sZ, sC)."""
    eq = solve(*(np.nan_to_num(st[k])[..., None] for k in "abcd"), P_GRID[None, :])
    loss = sum((eq[m] - np.nan_to_num(st[m])[..., None]) ** 2 for m in ("q", "sZ", "sC"))
    return eq, loss


def pooled_p(loss, w):
    """p minimizing the w-weighted sum of game losses."""
    return P_GRID[(loss * w[:, None]).sum(0).argmin()]


def classify(st, Nsum, min_cell):
    usable = Nsum.min(-1) >= min_cell
    # The game has its matching-pennies structure only if swinging beats taking on zone
    # pitches (a > c) and taking beats swinging on chase pitches (d > b). Where a <= c,
    # never swinging is the best row whatever the pitcher does and p is not identified.
    identified = usable & (st["a"] > st["c"]) & (st["d"] > st["b"])
    return usable, identified


# ------------------------------------------------------------------ state-level games
st = summarize(S_state, N_state)
usable, identified = classify(st, N_state, MIN_CELL)
eq_grid, loss = equilibria(st)
w_id = st["n"] * identified
pstar_pool = pooled_p(loss, w_id)
pstar_pool_incl_degenerate = pooled_p(loss, st["n"] * usable)
pstar_state = np.where(identified, P_GRID[loss.argmin(-1)], np.nan)
print(f"states: usable {usable.sum()}, identified {identified.sum()} of {NS}; "
      f"pitch share identified {w_id.sum() / st['n'].sum():.3f}; pooled p* {pstar_pool}")

# ------------------------------------------------------------------ count-level summaries
stc = summarize(S_count, N_count)           # all pitches in each count (descriptive)
p_obs = balanced_accuracy(stc["sZ"], stc["sC"])
p_edge = frontier_p(stc["sZ"], stc["sC"])   # p_mix in the paper

# Equilibrium predictions for a count = pitch-weighted average over its identified
# states; observed rates are averaged with the same weights so the two are comparable.
agg_eq, agg_obs, count_loss, pstar_count = {}, {}, np.full((12, len(P_GRID)), np.nan), np.full(12, np.nan)
for m in ("q", "sZ", "sC", "v"):
    agg_eq[m] = np.full((12, len(P_GRID)), np.nan)
for m in ("q", "sZ", "sC"):
    agg_obs[m] = np.full(12, np.nan)
for k in range(12):
    sel = (state_count == k) & identified
    if not sel.any():
        continue
    w = st["n"][sel] / st["n"][sel].sum()
    for m in ("q", "sZ", "sC", "v"):
        agg_eq[m][k] = (eq_grid[m][sel] * w[:, None]).sum(0)
    for m in ("q", "sZ", "sC"):
        agg_obs[m][k] = (st[m][sel] * w).sum()
    count_loss[k] = (loss[sel] * w[:, None]).sum(0)
    pstar_count[k] = P_GRID[count_loss[k].argmin()]

# ------------------------------------------------------------------ exploitability (usable states)
a, b, c, d = (st[x] for x in "abcd")
uZ = c + (a - c) * st["sZ"]
uC = d + (b - d) * st["sC"]
U = st["q"] * uZ + (1 - st["q"]) * uC
pitcher_gain = U - np.minimum(uZ, uC)
pm = frontier_p(st["sZ"], st["sC"])
rows_best = [st["q"] * (c + (a - c) * z) + (1 - st["q"]) * (d + (b - d) * cc)
             for z, cc in [(0, 0), (1, 1), (pm, 1 - pm), (1 - pm, pm)]]
batter_gain = np.max(rows_best, axis=0) - U
pitcher_prefers_zone = uZ < uC

# ------------------------------------------------------------------ robustness
_, ident100 = classify(st, N_state, 100)
pstar_pool_100 = pooled_p(loss, st["n"] * ident100)
_, ident_c = classify(stc, N_count, MIN_CELL)
_, loss_c = equilibria(stc)
pstar_pool_countgames = pooled_p(loss_c, stc["n"] * ident_c)

# ------------------------------------------------------------------ optimal strategies at p_mix
# Each usable state is solved at its count's p_mix. The batter's equilibrium swing rates are
# turned into a mix of the three sensible rows: with sig1 = P(swing | looks like strike) and
# sig2 = P(swing | looks like ball), sig1 >= sig2 gives x_SS = sig2, x_ST = sig1 - sig2, x_TT = 1 - sig1.
p_state = p_edge[state_count]
eq_mix = solve(np.nan_to_num(a), np.nan_to_num(b), np.nan_to_num(c), np.nan_to_num(d), p_state)
sig1, sig2 = behavioral(eq_mix["sZ"], eq_mix["sC"], p_state)
sig1, sig2 = np.clip(sig1, 0, 1), np.clip(sig2, 0, 1)
x_SS = np.minimum(sig1, sig2)
x_ST = np.abs(sig1 - sig2)
x_TT = 1 - np.maximum(sig1, sig2)
assert (sig1 >= sig2 - 1e-9)[usable].all(), "equilibrium never needs (T,S)"

# ------------------------------------------------------------------ outputs
states = pd.DataFrame({
    "count": [COUNT_LABELS[k] for k in state_count], "balls": state_count // 3, "strikes": state_count % 3,
    "outs": state_outs, "bases": state_bases, "n": st["n"].astype(int),
    **{f"n_{c_}": N_state[:, j].astype(int) for j, c_ in enumerate(CELLS)},
    **{x: st[x] for x in "abcd"},
    "usable": usable, "identified": identified,
    "q_obs": st["q"], "sZ_obs": st["sZ"], "sC_obs": st["sC"],
    "p_star": pstar_state, "loss_star": np.where(identified, loss.min(-1), np.nan),
    "pitcher_gain": pitcher_gain, "batter_gain": batter_gain, "pitcher_prefers_zone": pitcher_prefers_zone,
    "p_mix_count": p_state, "q_mix": eq_mix["q"], "v_mix": eq_mix["v"],
    "x_SS": x_SS, "x_ST": x_ST, "x_TT": x_TT,
})
states.to_csv(RES / "states.csv", index=False)


def wavg(x, mask):
    w = st["n"] * mask
    return float(np.nansum(x * w) / w.sum())


rows = []
for k, lab in enumerate(COUNT_LABELS):
    inc = state_count == k
    j = int(np.nanargmin(count_loss[k])) if not np.isnan(pstar_count[k]) else None
    row = {
        "count": lab, "n": int(stc["n"][k]),
        **{x: stc[x][k] for x in "abcd"},
        "states_usable": int((usable & inc).sum()), "states_identified": int((identified & inc).sum()),
        "share_identified": float(st["n"][identified & inc].sum() / st["n"][inc].sum()),
        "q_obs": stc["q"][k], "sZ_obs": stc["sZ"][k], "sC_obs": stc["sC"][k],
        "p_obs": p_obs[k], "p_edge": p_edge[k],
        "p_star": pstar_count[k],
        "q_obs_id": agg_obs["q"][k], "sZ_obs_id": agg_obs["sZ"][k], "sC_obs_id": agg_obs["sC"][k],
        "q_star": agg_eq["q"][k, j] if j is not None else np.nan,
        "sZ_star": agg_eq["sZ"][k, j] if j is not None else np.nan,
        "sC_star": agg_eq["sC"][k, j] if j is not None else np.nan,
        "loss_star": count_loss[k, j] if j is not None else np.nan,
        "q_star_min": np.nanmin(agg_eq["q"][k]) if j is not None else np.nan,
        "sC_star_min": np.nanmin(agg_eq["sC"][k]) if j is not None else np.nan,
        "pitcher_gain": wavg(pitcher_gain, usable & inc), "batter_gain": wavg(batter_gain, usable & inc),
        "share_pitcher_prefers_zone": wavg(pitcher_prefers_zone.astype(float), usable & inc),
    }
    rows.append(row)
by_count = pd.DataFrame(rows)
by_count.to_csv(RES / "by_count.csv", index=False)

curves = pd.DataFrame({
    "count": np.repeat(COUNT_LABELS, len(P_GRID)), "p": np.tile(P_GRID, 12),
    **{m: agg_eq[m].ravel() for m in ("q", "sZ", "sC", "v")}, "loss": count_loss.ravel(),
})
curves.to_csv(RES / "eq_curves.csv", index=False)

# ------------------------------------------------------------------ how outs shift the equilibrium
# Equilibrium at each count's p_mix and MLB behavior, by count and outs, each averaged over the
# identified base states of that (count, outs) with pitch weights.
rows_o = []
for k in range(12):
    for o in range(3):
        sel = (state_count == k) & (state_outs == o) & identified
        row = {"count": COUNT_LABELS[k], "outs": o, "states": int(sel.sum()), "n": int(st["n"][sel].sum())}
        if sel.any():
            w = st["n"][sel] / st["n"][sel].sum()
            for m in ("q", "sZ", "sC", "v"):
                row[f"{m}_eq"] = float((eq_mix[m][sel] * w).sum())
            for m in ("q", "sZ", "sC"):
                row[f"{m}_obs"] = float((st[m][sel] * w).sum())
            for x in "abcd":
                row[x] = float((st[x][sel] * w).sum())
        rows_o.append(row)
by_outs = pd.DataFrame(rows_o)
by_outs.to_csv(RES / "by_count_outs.csv", index=False)

tot = {m: float((stc[m] * stc["n"]).sum() / stc["n"].sum()) for m in ("q", "sZ", "sC")}
summary = {
    "season": SEASON, "pitches_raw": n_raw, "pitches_after_walkoff_filter": len(df),
    "pitches_modeled": len(pit), "games": int(pit.game_pk.nunique()),
    "min_cell": MIN_CELL, "states": NS, "states_usable": int(usable.sum()),
    "states_identified": int(identified.sum()),
    "share_pitches_usable": float(st["n"][usable].sum() / st["n"].sum()),
    "share_pitches_identified": float(w_id.sum() / st["n"].sum()),
    "league": tot,
    "weighted_p_obs": float((p_obs * stc["n"]).sum() / stc["n"].sum()),
    "weighted_p_edge": float((p_edge * stc["n"]).sum() / stc["n"].sum()),
    "p_star_pooled": float(pstar_pool),
    "p_star_pooled_incl_degenerate": float(pstar_pool_incl_degenerate),
    "p_star_pooled_min100": float(pstar_pool_100), "states_identified_min100": int(ident100.sum()),
    "share_pitches_identified_min100": float(st["n"][ident100].sum() / st["n"].sum()),
    "p_star_pooled_count_games": float(pstar_pool_countgames), "counts_identified_count_games": int(ident_c.sum()),
    "share_pitches_identified_count_games": float(stc["n"][ident_c].sum() / stc["n"].sum()),
    "weighted_pitcher_gain_per100": 100 * wavg(pitcher_gain, usable),
    "weighted_batter_gain_per100": 100 * wavg(batter_gain, usable),
    "share_pitcher_prefers_zone": wavg(pitcher_prefers_zone.astype(float), usable),
}
(RES / "summary.json").write_text(json.dumps(summary, indent=2))

pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
print(by_count[["count", "n", "states_usable", "states_identified", "share_identified", "a", "b", "c", "d"]])
print(by_count[["count", "p_obs", "p_edge", "p_star", "q_obs_id", "q_star", "q_star_min", "sZ_obs_id", "sZ_star",
                "sC_obs_id", "sC_star", "sC_star_min", "loss_star"]])
print(by_count[["count", "pitcher_gain", "batter_gain", "share_pitcher_prefers_zone"]])
print(json.dumps(summary, indent=2))
