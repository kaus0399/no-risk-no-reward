"""A match's 5 Hz tracking read into arrays, and the graph's windows built at any frame from it.

read_match keeps every fifth frame of the provider's 25 Hz feed: per frame the ball's place and height and every player's
place (players in columns, sorted by provider id), a clock in seconds from the start of the period, each player's team and
goalkeeper flag, the pitch's half length and each period's attacking direction. windows() builds the graph's input at any
anchor frame by the windows' own rules: 101 frames back at 5 Hz; slots set at the anchor frame (node 0 the ball, then the
first 11 players of the attacking team on the tape, then the first 11 of the defending team); positions in the attacking
team's frame (depth from the goal attacked, lateral); velocities and accelerations by backward differences over 0.2 s; and
how many earlier frames exist (kinematics flags). forward() follows the same slots 101 frames on from the anchor.
"""
import json

import numpy as np
import pandas as pd

from lowblock.config import CONTROL, DEFAULT

PROVIDER_HZ = 25                                          # the provider's frame rate
PERIOD_START_S = {1: 0.0, 2: 2700.0, 3: 5400.0, 4: 6300.0}
CLOCK_SLACK_S = 5.0                                       # a period's clock runs on when it starts within 5 s of its nominal start


def period_clock(df):
    """game_clock in seconds from the start of the period, whether or not the feed resets each period."""
    start = df["period"].map(PERIOD_START_S)
    runs_on = df.groupby("period")["game_clock"].transform("min") >= start - CLOCK_SLACK_S
    return np.where(runs_on & (df["period"] > 1), df["game_clock"] - start, df["game_clock"])


def match_paths(data_root, seasons=DEFAULT.seasons.all):
    """{(season, provider match id): the match's folder} for every match folder with a match_metadata.json."""
    out = {}
    for s in seasons:
        for p in sorted((data_root / s).glob("*/match_metadata.json")):
            out[(s, int(json.loads(p.read_text())["sb_match_id"]))] = p.parent
    return out


def read_match(path, cfg=DEFAULT):
    """The match's 5 Hz tracking: frame index fr, period per, period clock tclk, ball place bxy and height bz, the feed's
    ball-live flag live, the team it flags in possession poss (0 = none) and the team it has last on the ball last_touch (the
    home team where the feed says home, else the away team) [frames], player places P [frames, players, 2], players'
    provider ids pids, team team_of and goalkeeper flag gk_of [players], rows of each period pidx, half length, home team id
    and each period's attacking direction dirp."""
    meta = json.loads((path / "match_metadata.json").read_text())
    cols = ["frame_idx", "period", "game_clock", "live", "last_touch", "home_away_ball", "is_team_in_possession", "team_statsbomb_id", "player_statsbomb_id",
            "player_position", "x", "y", "z"]
    tr = pd.read_parquet(path / "tracking" / "tracking.parquet", columns=cols)
    tr["frame_idx"] = tr.frame_idx.astype("int64")
    tr = tr[tr.frame_idx % (PROVIDER_HZ // cfg.frames.hz) == 0]
    tr["period"] = tr.period.astype(int)
    ball = tr[tr.home_away_ball == "ball"].sort_values("frame_idx").drop_duplicates("frame_idx")
    fr, per = ball.frame_idx.to_numpy(), ball.period.to_numpy()
    tclk = np.asarray(period_clock(ball), float)
    bxy, bz = ball[["x", "y"]].to_numpy(float), ball.z.to_numpy(float)
    pl = tr[(tr.home_away_ball != "ball") & tr.player_statsbomb_id.notna() & tr.team_statsbomb_id.notna()].copy()
    del tr
    pl["pid"] = pl.player_statsbomb_id.astype(float).astype("int64")
    pl["tid"] = pl.team_statsbomb_id.astype(float).astype("int64")
    pids = np.sort(pl.pid.unique())
    team_of = pl.groupby("pid").tid.agg(lambda s: s.value_counts().index[0]).reindex(pids).to_numpy()
    lab = pl.dropna(subset=["player_position"])
    gk_share = (lab.player_position == "Goalkeeper").groupby(lab.pid).mean().reindex(pids)
    gk_of = gk_share.fillna(0).to_numpy() > cfg.low_block.gk_label_share
    if gk_share.isna().any():                             # a player never labelled: his longest position in the event feed
        f = path / "statsbomb" / "player_positions.csv"
        if f.exists():
            pos = pd.read_csv(f, usecols=["player_statsbomb_id", "player_position_name", "seconds_in_position"])
            pos = pos.sort_values("seconds_in_position").drop_duplicates("player_statsbomb_id", keep="last").set_index("player_statsbomb_id").player_position_name
            miss = gk_share.isna().to_numpy()
            gk_of[miss] = [pos.get(q, "") == "Goalkeeper" for q in pids[miss]]
    fi = np.searchsorted(fr, pl.frame_idx.to_numpy())
    ok = (fi < len(fr)) & (fr[np.clip(fi, 0, len(fr) - 1)] == pl.frame_idx.to_numpy())
    si = np.searchsorted(pids, pl.pid.to_numpy())
    P = np.full((len(fr), len(pids), 2), np.nan)
    P[fi[ok], si[ok]] = pl[["x", "y"]].to_numpy(float)[ok]
    poss = np.zeros(len(fr), np.int64)
    itp = pl.is_team_in_possession.to_numpy().astype(bool) & ok
    poss[fi[itp]] = pl.tid.to_numpy()[itp]
    last = np.where(ball.last_touch.to_numpy() == "home", int(meta["home_team_sb_id"]), int(meta["away_team_sb_id"])).astype("int64")
    return {"fr": fr, "per": per, "tclk": tclk, "bxy": bxy, "bz": bz, "live": ball.live.to_numpy().astype(bool), "poss": poss, "last_touch": last, "P": P, "pids": pids,
            "team_of": team_of, "gk_of": gk_of,
            "pidx": {int(p): np.where(per == p)[0] for p in np.unique(per)}, "half": float(meta["pitch_length"]) / 2,
            "home": int(meta["home_team_sb_id"]), "dirp": {int(p): bool(v) for p, v in meta["direction_by_period"].items()}}


def frames_at(M, p, ts):
    """The nearest frame row to each time in ts (period p); -1 where the period is missing."""
    m = M["pidx"].get(int(p))
    ts = np.asarray(ts, float)
    if m is None or not len(m):
        return np.full(len(ts), -1)
    tc = M["tclk"][m]
    j = np.clip(np.searchsorted(tc, ts), 0, len(m) - 1)
    jm = np.clip(j - 1, 0, len(m) - 1)
    j = np.where(np.abs(tc[jm] - ts) < np.abs(tc[j] - ts), jm, j)
    return m[j]


def attack_sign(M, team, period):
    """+1 if the team attacks towards +x in the period, else -1."""
    return 1.0 if (M["dirp"][int(period)] if team == M["home"] else not M["dirp"][int(period)]) else -1.0


def step(cfg=DEFAULT):
    """Provider frames between two 5 Hz frames."""
    return PROVIDER_HZ // cfg.frames.hz


def take(m, n):
    """The first n True columns of each row of m [N, S], in column order; -1 where fewer."""
    o = np.argsort(~m, axis=1, kind="stable")[:, :n]
    return np.where(np.take_along_axis(m, o, 1), o, -1)


def windows(M, k0, team, per, cfg=DEFAULT):
    """The graph's windows at anchor frame rows k0 [n] of the attacking teams team [n] in periods per [n]: N [n, 101, 23, 6],
    BZ [n, 101, 2] (ball height and vertical speed), live [n, 101] (the frame is on the tape), kin [n, 101], gk [n, 22],
    tau0 [n] (the anchor's clock) and sl [n, 22] (each slot's player column, -1 empty)."""
    NF, dt, st = cfg.frames.window, cfg.frames.dt, step(cfg)
    n = len(k0)
    back = np.arange(NF + 2)
    Kx = k0[:, None] - back[None, :]
    Kc = np.clip(Kx, 0, None)
    there = (Kx >= 0) & (M["fr"][Kc] == M["fr"][k0][:, None] - st * back[None, :]) & (M["per"][Kc] == M["per"][k0][:, None])
    sg = np.array([attack_sign(M, a, p) for a, p in zip(team, per)])
    P0 = M["P"][k0]
    pres = np.isfinite(P0[..., 0])
    isA = M["team_of"][None, :] == team[:, None]
    sl = np.concatenate([take(pres & isA, 11), take(pres & ~isA, 11)], 1)
    slc = np.clip(sl, 0, None)
    X = np.full((n, NF + 2, 23, 2), np.nan)
    Z = np.full((n, NF + 2), np.nan)
    for f in range(NF + 2):
        pl = np.take_along_axis(M["P"][Kc[:, f]], slc[:, :, None], 1)
        pl[sl < 0] = np.nan
        raw = np.concatenate([M["bxy"][Kc[:, f]][:, None, :], pl], 1)
        X[:, f, :, 0] = M["half"] - raw[..., 0] * sg[:, None]
        X[:, f, :, 1] = raw[..., 1] * sg[:, None]
        Z[:, f] = M["bz"][Kc[:, f]]
        X[~there[:, f], f] = np.nan
        Z[~there[:, f], f] = np.nan
    Vv = (X[:, :-1] - X[:, 1:]) / dt
    Aa = (Vv[:, :-1] - Vv[:, 1:]) / dt
    VZ = (Z[:, :-1] - Z[:, 1:]) / dt
    kin = (there[:, :NF] & there[:, 1:NF + 1]).astype(np.int8) + (there[:, :NF] & there[:, 1:NF + 1] & there[:, 2:NF + 2]).astype(np.int8)
    N = np.concatenate([X[:, :NF], np.nan_to_num(Vv[:, :NF]), np.nan_to_num(Aa[:, :NF])], -1).astype(np.float32)
    N[..., 2:4][kin < 1] = 0.0
    N[..., 4:6][kin < 2] = 0.0
    BZ = np.stack([Z[:, :NF], np.where(kin >= 1, np.nan_to_num(VZ[:, :NF]), 0.0)], -1).astype(np.float32)
    return {"N": N, "BZ": BZ, "live": there[:, :NF], "kin": kin, "gk": np.where(sl >= 0, M["gk_of"][slc], False), "tau0": M["tclk"][k0].astype(np.float64), "sl": sl}


def ball_live(M, k0, cfg=DEFAULT):
    """The feed's ball-live flag on each of the windows' frames at anchor rows k0 [n] (windows()): [n, 101]; a frame off the
    tape reads its nearest earlier row's flag (windows' live / touch say whether a frame is on the tape)."""
    Kc = np.clip(k0[:, None] - np.arange(cfg.frames.window)[None, :], 0, None)
    return M["live"][Kc]


def touch(M, k0, team, cfg=DEFAULT):
    """On each of the windows' frames at anchor rows k0 [n] (windows()): on the tape and the attacking team (team [n]) last on
    the ball [n, 101]."""
    back = np.arange(cfg.frames.window)
    Kx = k0[:, None] - back[None, :]
    Kc = np.clip(Kx, 0, None)
    there = (Kx >= 0) & (M["fr"][Kc] == M["fr"][k0][:, None] - step(cfg) * back[None, :]) & (M["per"][Kc] == M["per"][k0][:, None])
    return there & (M["last_touch"][Kc] == np.asarray(team)[:, None])


def forward(M, k0, team, per, t_end, sl, cfg=DEFAULT, cc=CONTROL):
    """The frames from anchor rows k0 [n] on, 101 at 5 Hz (the anchor first), of the attacking teams team [n] in periods per
    [n], with the windows' slots sl [n, 22] (windows()): XY [n, 101, 22, 2] the slots' places and B [n, 101, 3] the ball's place
    and height (the attacking team's frame; missing off the tape), there [n, 101] (the frame is on the tape), inposs [n, 101]
    (its clock is no later than the attack's end t_end [n], with time_tol_s) and rows [n, 101] (the frames' rows in M)."""
    NF, st = cfg.frames.window, step(cfg)
    n, fwd = len(k0), np.arange(cfg.frames.window)
    Kx = k0[:, None] + fwd[None, :]
    Kc = np.clip(Kx, None, len(M["fr"]) - 1)
    there = (Kx < len(M["fr"])) & (M["fr"][Kc] == M["fr"][k0][:, None] + st * fwd[None, :]) & (M["per"][Kc] == M["per"][k0][:, None])
    inposs = M["tclk"][Kc] <= np.asarray(t_end, float)[:, None] + cc.time_tol_s
    sg = np.array([attack_sign(M, a, p) for a, p in zip(team, per)])
    slc, ok = np.clip(sl, 0, None), sl >= 0
    XY = np.full((n, NF, 22, 2), np.nan, np.float32)
    B = np.full((n, NF, 3), np.nan, np.float32)
    rows = np.arange(n)[:, None]
    for f in range(NF):
        Pf, b = M["P"][Kc[:, f]], M["bxy"][Kc[:, f]]
        d, y = M["half"] - Pf[..., 0] * sg[:, None], Pf[..., 1] * sg[:, None]
        th = there[:, f]
        XY[:, f, :, 0] = np.where(ok & th[:, None], d[rows, slc], np.nan)
        XY[:, f, :, 1] = np.where(ok & th[:, None], y[rows, slc], np.nan)
        B[:, f] = np.where(th[:, None], np.column_stack([M["half"] - b[:, 0] * sg, b[:, 1] * sg, M["bz"][Kc[:, f]]]), np.nan)
    return {"XY": XY, "B": B, "there": there, "inposs": inposs, "rows": Kc}
