"""The swing/take perception game, solved in closed form (vectorized).

Batter payoffs (runs, batter's perspective; the game is zero-sum):

            Z (zone)   C (chase)
    S        a          b
    T        c          d

The batter reads the pitch location correctly with probability p (a zone pitch looks
like a strike with prob. p, a chase pitch looks like a ball with prob. p). A pure
strategy is (action if it looks like a strike, action if it looks like a ball):

            Z                    C
    (S,S)   a                    b
    (S,T)   p a + (1-p) c        (1-p) b + p d
    (T,S)   p c + (1-p) a        (1-p) d + p b
    (T,T)   c                    d

Payoffs depend on a batter strategy only through its swing rates
sZ = P(swing | Z) and sC = P(swing | C), so the batter effectively chooses a point
in the parallelogram with vertices TT=(0,0), SS=(1,1), ST=(p, 1-p) and TS=(1-p, p)
in (sZ, sC) space:

    u_Z(s) = c + (a - c) sZ,      u_C(s) = d + (b - d) sC.

The pitcher throws Z with probability q.
"""
import numpy as np

STRATS = ("TT", "SS", "ST", "TS")


def vertices(p):
    """(sZ, sC) of the four pure strategies, stacked on a trailing axis."""
    p = np.asarray(p, float)
    zero, one = np.zeros_like(p), np.ones_like(p)
    sZ = np.stack([zero, one, p, 1 - p], -1)
    sC = np.stack([zero, one, 1 - p, p], -1)
    return sZ, sC


def solve(a, b, c, d, p):
    """Equilibrium of the zero-sum game. Inputs broadcast together; use p < 1.

    Returns dict with q (pitcher P(zone)), v (value, runs/pitch to batter),
    sZ, sC (batter equilibrium swing rates), swing (overall swing rate).
    """
    a, b, c, d, p = np.broadcast_arrays(*(np.asarray(x, float) for x in (a, b, c, d, p)))
    vz, vc = vertices(p)
    Z = c[..., None] + (a - c)[..., None] * vz  # payoff of each pure strategy vs Z
    C = d[..., None] + (b - d)[..., None] * vc  # ... vs C

    # The batter's guaranteed payoff is the upper envelope V(q) = max_k L_k(q); the
    # pitcher minimizes it. V is convex piecewise linear, so its minimum is at q=0,
    # q=1 or an intersection of two lines.
    slope = Z - C
    cands = [np.zeros(a.shape), np.ones(a.shape)]
    for i in range(4):
        for j in range(i + 1, 4):
            den = slope[..., i] - slope[..., j]
            with np.errstate(divide="ignore", invalid="ignore"):
                qij = (C[..., j] - C[..., i]) / den
            qij = np.where((np.abs(den) > 1e-14) & (qij >= 0) & (qij <= 1), qij, np.nan)
            cands.append(qij)
    Q = np.stack(cands, -1)  # (..., 8)
    V = (Q[..., None] * Z[..., None, :] + (1 - Q[..., None]) * C[..., None, :]).max(-1)
    V = np.where(np.isnan(Q), np.inf, V)
    k = V.argmin(-1)
    q = np.take_along_axis(Q, k[..., None], -1)[..., 0]
    v = np.take_along_axis(V, k[..., None], -1)[..., 0]

    # Batter's equilibrium behavior. With an interior q the optimal set is the single
    # point where both pitches yield exactly v; at a corner it is the best pure reply.
    with np.errstate(divide="ignore", invalid="ignore"):
        sZ = (v - c) / (a - c)
        sC = (d - v) / (d - b)
    # q = 1 (all zone): the batter maximizes u_Z, i.e. SS if a > c else TT.
    # q = 0 (all chase): the batter maximizes u_C, i.e. TT if d > b else SS.
    tol = 1e-9
    corner1 = np.where(a > c, 1.0, 0.0)
    corner0 = np.where(d > b, 0.0, 1.0)
    sZ = np.where(q >= 1 - tol, corner1, np.where(q <= tol, corner0, sZ))
    sC = np.where(q >= 1 - tol, corner1, np.where(q <= tol, corner0, sC))
    sZ, sC = np.clip(np.nan_to_num(sZ), 0, 1), np.clip(np.nan_to_num(sC), 0, 1)
    return {"q": q, "v": v, "sZ": sZ, "sC": sC, "swing": q * sZ + (1 - q) * sC}


def behavioral(sZ, sC, p):
    """Recover (P(swing | looks like strike), P(swing | looks like ball))."""
    det = 2 * p - 1
    s1 = (p * sZ - (1 - p) * sC) / det
    s2 = (p * sC - (1 - p) * sZ) / det
    return s1, s2


def frontier_p(sZ, sC):
    """Perception p for which observed (sZ, sC) lies on the efficient edge of the
    feasible parallelogram (TT-ST if passive, ST-SS if aggressive)."""
    sZ, sC = np.asarray(sZ, float), np.asarray(sC, float)
    passive = sZ / (sZ + sC)
    aggressive = (1 - sC) / ((1 - sZ) + (1 - sC))
    return np.where(sZ + sC <= 1, passive, aggressive)


def balanced_accuracy(sZ, sC):
    return 0.5 * (sZ + (1 - sC))


if __name__ == "__main__":
    # Sanity checks against a brute-force LP.
    from scipy.optimize import linprog

    rng = np.random.default_rng(0)
    for i in range(4000):
        a, b, c, d = rng.normal(0, 0.1, 4)
        if i < 2000:  # half the draws use the "usual" ordering a > c, d > b
            a, c = sorted([a, c])[::-1]
            d, b = sorted([d, b])[::-1]
        p = rng.uniform(0.5, 1)
        sol = solve(a, b, c, d, p)
        M = np.array([[a, b],
                      [p * a + (1 - p) * c, (1 - p) * b + p * d],
                      [p * c + (1 - p) * a, (1 - p) * d + p * b],
                      [c, d]])
        # pitcher LP: min v s.t. M y <= v, y in simplex
        res = linprog([0, 0, 1], A_ub=np.c_[M, -np.ones(4)], b_ub=np.zeros(4),
                      A_eq=[[1, 1, 0]], b_eq=[1], bounds=[(0, 1), (0, 1), (None, None)])
        assert abs(res.x[2] - sol["v"]) < 1e-9, (res.x, sol)
        # batter's behavior guarantees v against both pitches ...
        uZ = c + (a - c) * sol["sZ"]
        uC = d + (b - d) * sol["sC"]
        assert uZ >= sol["v"] - 1e-9 and uC >= sol["v"] - 1e-9, (uZ, uC, sol)
        # ... and is feasible: a mix of behavioral strategies in [0, 1]^2
        s1, s2 = behavioral(sol["sZ"], sol["sC"], p)
        assert -1e-7 <= s1 <= 1 + 1e-7 and -1e-7 <= s2 <= 1 + 1e-7, (s1, s2, sol)
    print("solver agrees with LP on 4000 random games (any payoff ordering)")
