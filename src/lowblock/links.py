"""The off-ball run each pass was aimed at, by the tracking provider's own tagging (the receiver labels' run).

Inputs: the provider's off-ball runs (one file per season: seasons without a file have no links), its player-id map
(provider player -> event-provider player, per match), the match tracking and the population's attacks and readout.

The clock shift of a match half: the provider's run clock + shift = the tracking clock. It is the lag that best lines up the
provider's low-block runs with our own runs of the same players (clock_shifts):
  - our runs (grid_runs): a grid through every attack at t_set + j x RunGrid.step_s up to t_end, each point read at the
    nearest frame within frame_tol_s. At each point, every attacking outfield player on the tape except the man on the ball
    (the nearest attacker, goalkeepers included, within on_ball_m of the ball) has a row: depth and lateral in the attacking
    team's frame, in single precision. A step between consecutive rows of one player in one attack, step_s +- step_tol_s
    apart, has speed = its distance / step_s, 0 above jump_ms. Run steps are steps at run_ms or faster, and a step at slow_ms
    or faster between two run steps; a run is a stretch of run steps from its first row to the row after its last step,
    lasting min_s or more and covering min_m or more over its run steps, whose first row's second of the attack (the floor of
    t - t_set) lies in a low-block period (lowblock.low_block.periods: period_start >= 0).
  - the provider's runs in a low-block phase with a player: their clock from time_start / time_end, a second half's less
    half2_s when that half's earliest run starts after half2_check_s.
  - per match half with provider runs: the lag in RunGrid.lags_s with the largest total overlap between the provider's runs
    (shifted by the lag) and our runs of the same player, the earliest lag on ties. A half without a pair, or whose pairs
    never overlap, takes the median lag of its season's paired halves (one value per half). The shift is that lag, less
    half2_s in a second half where it applied.
Runs are placed on the tracking clock with their half's shift; a half without one takes the median shift over the runs of
its season and period (place_runs). A pass decision is linked to a run tagged `targeted` whose player in possession (mapped
to the event provider's ids) is the pass's actor on the tape at the decision frame (the population's pid), in the same match
and period, whose window on the tracking clock, widened by Links.window_tol_s each side, holds the decision time. With
several, the one nearest the decision (the gap to the window, 0 inside it), then the latest ending (pass_links). Per pass:
run_pid (the runner's event-provider id; -1 when none), run_subtype, run_received, run_gap and n_runs (the runs that
qualified).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from lowblock.config import LINKS
from lowblock.tracking import attack_sign, frames_at

RUN_COLUMNS = ["sb_match_id", "sb_player_id", "period", "time_start", "time_end", "event_subtype", "targeted", "received", "player_in_possession_id",
               "team_out_of_possession_phase_type"]


@dataclass(frozen=True)
class RunGrid:
    """Our runs on a grid and the clock-shift search (grid_runs, clock_shifts)."""
    step_s: float = 0.4                      # grid points 0.4 s apart through every attack ...
    frame_tol_s: float = 0.21                # ... each at the nearest frame within 0.21 s (else no point)
    on_ball_m: float = 2.0                   # the man on the ball, who has no row: the nearest attacker within 2 m of the ball
    step_tol_s: float = 0.11                 # a step: two rows of one player 0.4 s +- 0.11 s apart
    jump_ms: float = 11.0                    # a step faster than 11 m/s is a tracking jump: speed 0
    run_ms: float = 4.17                     # run steps: 4.17 m/s (15 km/h) or faster ...
    slow_ms: float = 3.0                     # ... or 3 m/s or faster between two run steps
    min_s: float = 0.75                      # a run lasts 0.75 s or more ...
    min_m: float = 3.5                       # ... and covers 3.5 m or more over its run steps
    lags_s: tuple = (-12.0, 12.0, 0.5)       # the lags searched: -12 s to 12 s in 0.5 s steps
    half2_s: float = 2700.0                  # a second half's clock that runs on from 45:00 ...
    half2_check_s: float = 2400.0            # ... is taken back when the half's earliest run starts after 40:00


RUN_GRID = RunGrid()


def clock(c):
    """The provider's 'MM:SS.s' run clock -> seconds."""
    return c.str.split(":", expand=True).astype(float) @ np.array([60.0, 1.0])


def grid_runs(M, attacks, readout, rg=RUN_GRID):
    """Our runs in one match (module notes). M: lowblock.tracking.read_match; attacks: the match's attacks (team_id,
    period, possession, t_set, t_end); readout: its decision readout with period_start (lowblock.low_block.periods).
    Returns one row per run: period, team_id, possession, player (provider id), t0, t1, dist."""
    low = set(map(tuple, readout.loc[readout.period_start >= 0, ["team_id", "possession", "period", "k"]].astype("int64").to_numpy()))
    P, bxy, tclk, team_of, gk_of, half = M["P"], M["bxy"], M["tclk"], M["team_of"], M["gk_of"], M["half"]
    rows = []
    for ai, a in enumerate(attacks.itertuples(index=False)):
        A, p = int(a.team_id), int(a.period)
        n = int(np.floor((a.t_end - a.t_set) / rg.step_s + 1e-9)) + 1
        t = a.t_set + np.arange(n) * rg.step_s
        k = frames_at(M, p, t)
        ok = (k >= 0) & (np.abs(tclk[np.clip(k, 0, None)] - t) <= rg.frame_tol_s)
        t, k = t[ok], k[ok]
        if not len(k):
            continue
        sg = attack_sign(M, A, p)
        X, B = P[k] * sg, bxy[k] * sg
        att = (team_of == A)[None, :] & ~np.isnan(X[..., 0])
        dB = np.where(att, np.hypot(X[..., 0] - B[:, None, 0], X[..., 1] - B[:, None, 1]), np.inf)
        near = np.argmin(dB, 1)
        car = np.where(dB[np.arange(len(k)), near] <= rg.on_ball_m, near, -1)
        rec = att & ~gk_of[None, :]
        rec[np.flatnonzero(car >= 0), car[car >= 0]] = False
        ii, jj = np.nonzero(rec)
        d = (half - X[ii, jj, 0]).astype(np.float32).astype(float)
        y = X[ii, jj, 1].astype(np.float32).astype(float)
        rows.append(pd.DataFrame({"a": ai, "slot": jj, "t": t[ii], "d": d, "y": y}))
    cols = ["period", "team_id", "possession", "player", "t0", "t1", "dist"]
    if not rows:
        return pd.DataFrame(columns=cols)
    R = pd.concat(rows, ignore_index=True).sort_values(["a", "slot", "t"], kind="stable").reset_index(drop=True)
    a, s, t = R.a.to_numpy(), R.slot.to_numpy(), R.t.to_numpy()
    x, y = R.d.to_numpy(), R.y.to_numpy()
    same = (a[1:] == a[:-1]) & (s[1:] == s[:-1]) & (np.abs(t[1:] - t[:-1] - rg.step_s) < rg.step_tol_s)
    dd = np.hypot(np.diff(x), np.diff(y))
    v = np.where(same, dd / rg.step_s, 0.0)
    v[v > rg.jump_ms] = 0.0
    fast = v >= rg.run_ms
    slow = v >= rg.slow_ms
    fast[1:-1] |= slow[1:-1] & fast[:-2] & fast[2:] & same[1:-1]
    start = fast & ~np.r_[False, fast[:-1] & same[:-1]]
    seg = np.where(fast, np.cumsum(start), 0)
    ix = np.flatnonzero(fast)
    if not len(ix):
        return pd.DataFrame(columns=cols)
    G = pd.DataFrame({"seg": seg[ix], "i": ix, "d": dd[ix]}).groupby("seg").agg(i0=("i", "min"), i1=("i", "max"), dist=("d", "sum"))
    i0, i1 = G.i0.to_numpy(), G.i1.to_numpy() + 1
    At = attacks.reset_index(drop=True)
    U = pd.DataFrame({"period": At.period.to_numpy()[a[i0]], "team_id": At.team_id.to_numpy()[a[i0]], "possession": At.possession.to_numpy()[a[i0]],
                      "player": M["pids"][s[i0]], "t0": t[i0], "t1": t[i1], "dist": G.dist.to_numpy(), "t_set": At.t_set.to_numpy()[a[i0]]})
    U = U[(U.t1 - U.t0 >= rg.min_s) & (U.dist >= rg.min_m)]
    sec = np.floor(U.t0 - U.t_set + 1e-6).astype("int64")
    inlow = [(int(tm), int(ps), int(pr), int(k)) in low for tm, ps, pr, k in zip(U.team_id, U.possession, U.period, sec)]
    return U[np.asarray(inlow, bool)][cols].reset_index(drop=True)


def clock_shifts(prov, ours, rg=RUN_GRID):
    """The clock shift of every match half with provider low-block runs (module notes). prov: the provider's runs of the
    population's matches (RUN_COLUMNS, season); ours: grid_runs rows with season and sb_match_id. Returns season,
    sb_match_id, period, shift, lag, paired (False: the season median) and overlap_s (the best lag's total overlap, s;
    missing for a half without a pair)."""
    H = ["season", "sb_match_id", "period"]
    S = prov[prov.team_out_of_possession_phase_type.eq("low_block")].copy()
    S["ts"], S["te"] = clock(S.time_start), clock(S.time_end)
    S["season"] = S.season.astype(str)
    first = S.groupby(H).ts.transform("min")
    S["off2"] = np.where(S.period.eq(2) & (first > rg.half2_check_s), rg.half2_s, 0.0)
    S["ts"], S["te"] = S.ts - S.off2, S.te - S.off2
    S = S[S.sb_player_id.notna()].copy()
    S["player"] = S.sb_player_id.astype("int64")
    O = ours.assign(season=ours.season.astype(str), player=ours.player.astype("int64"))
    X = S[H + ["player", "ts", "te"]].merge(O[H + ["player", "t0", "t1"]], on=H + ["player"])
    lags = np.arange(rg.lags_s[0], rg.lags_s[1] + 0.01, rg.lags_s[2])
    hx = X.groupby(H, sort=False).ngroup().to_numpy()
    n = int(hx.max()) + 1 if len(hx) else 0
    cnt = np.zeros((n, len(lags)))
    for j, lag in enumerate(lags):
        ov = np.minimum(X.te.to_numpy() + lag, X.t1.to_numpy()) - np.maximum(X.ts.to_numpy() + lag, X.t0.to_numpy())
        cnt[:, j] = np.bincount(hx, np.clip(ov, 0, None), n)
    best = X.assign(h=hx).drop_duplicates("h").set_index("h")[H]
    best["lag"] = lags[cnt.argmax(1)][best.index.to_numpy()] if n else np.zeros(0)
    best["overlap_s"] = cnt.max(1)[best.index.to_numpy()] if n else np.zeros(0)
    best = best[best.overlap_s > 0]                         # pairs that never overlap: no pair
    T = S.drop_duplicates(H)[H + ["off2"]].merge(best, on=H, how="left")
    T["paired"] = T.lag.notna()
    T["lag"] = T.lag.fillna(T.season.map(T[T.paired].groupby("season").lag.median()))
    T["shift"] = T.lag - T.off2
    return T[H + ["shift", "lag", "paired", "overlap_s"]].sort_values(H).reset_index(drop=True)


def place_runs(runs, shifts):
    """runs: the provider's runs (RUN_COLUMNS, season); shifts: season, sb_match_id, period, shift (s). Returns the runs with a
    player, on our clock (t_r0, t_r1)."""
    S = runs[runs.sb_player_id.notna()].copy()
    S["ts"], S["te"] = clock(S.time_start), clock(S.time_end)
    S = S.merge(shifts[["season", "sb_match_id", "period", "shift"]], on=["season", "sb_match_id", "period"], how="left")
    S["shift"] = S["shift"].fillna(S.groupby(["season", "period"])["shift"].transform("median"))
    S["t_r0"], S["t_r1"] = S.ts + S["shift"], S.te + S["shift"]
    return S


def pass_links(passes, runs, players, lt=LINKS):
    """passes: the pass decisions (any key columns, season, sb_match_id, period, pid, t_dec); runs: place_runs output;
    players: the provider's player map (season, sb_match_id, sc_player_id, sb_player_id). Returns passes with run_pid,
    run_subtype, run_received, run_gap, n_runs."""
    S = runs.copy()
    S["sc_player_id"] = pd.to_numeric(S.player_in_possession_id, errors="coerce")
    pm = players[["season", "sb_match_id", "sc_player_id", "sb_player_id"]].drop_duplicates(["season", "sb_match_id", "sc_player_id"])
    S = S.merge(pm.rename(columns={"sb_player_id": "pip"}), on=["season", "sb_match_id", "sc_player_id"], how="left")
    S = S[S.targeted.astype(bool) & S.pip.notna()]
    P = passes.reset_index(drop=True)
    P["_row"] = np.arange(len(P))
    q = P[["_row", "season", "sb_match_id", "period", "pid", "t_dec"]].merge(S[["season", "sb_match_id", "period", "pip", "sb_player_id", "event_subtype", "received", "t_r0", "t_r1"]],
                                                                           left_on=["season", "sb_match_id", "period", "pid"], right_on=["season", "sb_match_id", "period", "pip"])
    q = q[(q.t_dec >= q.t_r0 - lt.window_tol_s) & (q.t_dec <= q.t_r1 + lt.window_tol_s)].copy()
    q["gap"] = np.maximum(np.maximum(q.t_r0 - q.t_dec, q.t_dec - q.t_r1), 0.0)
    n = q.groupby("_row").size()
    q = q.sort_values(["_row", "gap", "t_r1"], ascending=[True, True, False]).drop_duplicates("_row").set_index("_row")
    out = P.drop(columns="_row")
    out["run_pid"] = q.sb_player_id.reindex(P._row).fillna(-1).astype("int64").to_numpy()
    out["run_subtype"] = q.event_subtype.reindex(P._row).to_numpy()
    out["run_received"] = q.received.reindex(P._row).fillna(False).astype(bool).to_numpy()
    out["run_gap"] = q.gap.reindex(P._row).to_numpy()
    out["n_runs"] = n.reindex(P._row).fillna(0).astype("int64").to_numpy()
    return out
