"""The drawn-move check (Section 4.4.2, Appendix B.5): can the model value a move a coach draws on a frozen frame?

Pairs are two adjacent passes of one possession: pass 1 completed to a receiver, who then plays pass 2. The window of pass
1's decision (its decision frame and the 48 frames before it: rows s .. s + 48 of the saved window, s its frame shift) is
edited to show the moment pass 1 arrives, and the model values pass 2 from that drawn frame:
- the ball is put where pass 1 arrived, at rest, with a straight history;
- the second receiver is put where he was when pass 1 arrived (pass 1's strike + its event duration, in the frames after the
  strike), with his velocity there (a backward difference over one model frame; at the strike frame itself the saved
  window's own velocity) and a straight history;
- nobody else moves (the literal edit). An added edit also puts the first receiver on the ball.
The completion head values pass 2 (the second receiver as candidate, the first receiver on the ball). The clean-break chance
is V's (lowblock.heads.predict_vmix): Q_break weighted by P(option | moment) over the options possible at decision 2 (its
lay-off rule, lowblock.analysis.validation.layoff_ok), on the drawn frames and on the real frame at pass 2 alike; the real
frame at pass 1 reads decision 1's rule.
Against what happened (pass 2 completed; a clean break after decision 2 on FILTERED decisions) the drawn values are scored by
AUC and the mean calibration gap over equal-count bins, each with its interval from resampling whole matches (the same draws
for both), beside the values the same heads give on the real frame at pass 2 (decision 2's own window at its decision
frame). Because V_mix weighs the options by what teams would choose, each drawn and
real frame also gets P(the option decision 2 played | the frame) from the same propensity, against the support floor.
Pairs are left out, and counted, when the second receiver is not on the tape when pass 1 arrives, or is not a candidate of
the completion head (on the tape, not the passer) at pass 1's or at pass 2's decision frame, and (check) when either decision
is a data error.

The result reads the pairs whose second decision lies in the receiver and completion heads' population: the ball not yet
struck at that decision's decision frame (its acceleration below config.receiver.max_ball_acc). Every pair is reported beside
it.

Coverage: which moves the check can speak for. Both counts use the kept decisions, by season and pooled, and give the share
whose second decision lies in the heads' population, and the same share for the first decision.
- The pairs: the two-pass pairs above (gap up to 4 s), after the data-error drops.
- Every two-pass move [a definitional choice]: two consecutive decisions of one possession (same match, period, team and
  possession; the next decision in time), where the first is a pass or cross completed to a recipient identified in its
  window (the receiver labels' a_row), and the second, a pass or cross with any outcome, is made by that recipient (the same
  provider id in his slot of the first window and in the passer's slot of the second) as his next action: nobody else is on
  the ball in between (lowblock.analysis.two_pass). There is no time limit. The pairs are built from consecutive decisions
  without that next-action rule, and further need 0 < gap <= 4 s, the second receiver known and on the tape, and pass 1's end
  point and pass 2's duration saved.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from lowblock import heads, io, model
from lowblock.analysis import bootstrap as B
from lowblock.config import ANALYSIS, DEFAULT
from lowblock.decisions import kept
from lowblock.embed import BATCH, KEPT_NODES, shifted


def arrival(dur1, XY, there, v0, cfg=DEFAULT):
    """The second receiver when pass 1 arrives. dur1 [m] pass 1's event duration (s); XY [m, after, 2] his place in the frames
    from the strike on; there [m, after] whether the frame is on the tape; v0 [m, 2] his velocity at the strike frame.
    Returns k1 [m] (frames after the strike), pos [m, 2] and vel [m, 2] (NaN when he is not on the tape)."""
    last = cfg.frames.after - 1
    k1 = np.clip(np.rint(np.nan_to_num(np.asarray(dur1, float)) / cfg.frames.dt), 0, last).astype(int)
    ar = np.arange(len(k1))
    prev = np.clip(k1 - 1, 0, last)
    pos = np.where(there[ar, k1][:, None], XY[ar, k1], np.nan)
    v_back = (XY[ar, k1] - XY[ar, prev]) / cfg.frames.dt
    vel = np.where((k1 == 0)[:, None], v0, np.where(((k1 >= 1) & there[ar, prev])[:, None], v_back, np.nan))
    return k1, pos, vel


def straight(state, present, cfg=DEFAULT):
    """A history [m, graph frames, 6] for a node at `state` (d, y, vd, vy) at the strike: straight back in time at that
    velocity, no acceleration; NaN where the node is not on the tape (present [m, graph frames])."""
    k = (np.arange(cfg.frames.graph_frames) * cfg.frames.dt)[None, :]
    one = np.ones((len(state), cfg.frames.graph_frames))
    tr = np.stack([state[:, :1] - state[:, 2:3] * k, state[:, 1:2] - state[:, 3:4] * k, state[:, 2:3] * one, state[:, 3:4] * one, 0.0 * one, 0.0 * one], -1)
    tr[~present] = np.nan
    return tr.astype(np.float32)


def edited_windows(N, BZ, ball_end, receiver2, r1, j, cfg=DEFAULT):
    """N [m, graph frames, 23, 6] and BZ [m, graph frames, 2]: the saved window at pass 1's strike (node 0 the ball, 1 + slot an
    attacker). ball_end [m, 2] where pass 1 arrived; receiver2 [m, 4] the second receiver's place and velocity then; r1, j the
    first and second receivers' slots. Returns the literal edit (NA, BA) and the added edit's nodes (NB; it shares BA)."""
    m, ar = len(N), np.arange(len(N))
    ball = np.column_stack([ball_end, np.zeros((m, 2))])
    NA, BA = N.copy(), BZ.copy()
    NA[ar, :, 0] = straight(ball, np.isfinite(N[:, :, 0, 0]), cfg)
    BA[:, :, 0], BA[:, :, 1] = BZ[:, :1, 0], 0.0                    # the ball's height as at the strike, no vertical speed
    NA[ar, :, 1 + j] = straight(receiver2, np.isfinite(N[ar, :, 1 + j, 0]), cfg)
    NB = NA.copy()
    NB[ar, :, 1 + r1] = straight(ball, np.isfinite(N[ar, :, 1 + r1, 0]), cfg)
    return NA, BA, NB


def package_model(held):
    """The package's fold model for run(): the fold's frozen graph (model.load), its saved completion head (derived/heads)
    and its saved V_mix heads (derived/vmix_heads): the clean-break chance is V's over the possible options given to
    moment(), and the propensity comes with it."""
    net, _ = model.load(io.graph_path(held))
    saved = heads.load(io.derived() / f"{io.OUTPUT_PREFIX}heads" / f"fold_{held}.pt")
    vmix = heads.load(io.derived() / f"{io.OUTPUT_PREFIX}vmix_heads" / f"fold_{held}.pt")

    def embed(N, BZ, gk, kin, vctx):
        hs, xs = [], []
        with torch.no_grad():
            for i in range(0, len(N), BATCH):
                b = slice(i, i + BATCH)
                tN, tB, tg = torch.from_numpy(N[b]).float(), torch.from_numpy(BZ[b]).float(), torch.from_numpy(gk[b])
                tk, tv = torch.from_numpy(kin[b]).long(), torch.from_numpy(vctx[b])
                hs.append(net.latest(tN, tB, tg, tk, tv)[1].float().numpy())
                xs.append(net.nodes(tN[:, :1], tB[:, :1], tg, tk[:, :1])[:, 0, :KEPT_NODES].float().numpy())
        return np.concatenate(hs), np.concatenate(xs)

    def completion(N0, h, nodes, candidate, on_ball):
        return heads.predict_receiver(saved["receiver"], N0, h, nodes, on_ball)[1][np.arange(len(h)), candidate]

    def moment(h, possible):
        return {"p_break": heads.predict_vmix(vmix, h, possible=possible)["p_break"],
                "propensity": heads.predict_propensity(vmix["propensity"], h).astype(np.float32).astype(np.float64)}
    return embed, completion, moment


def run(pairs, fold_model, folders, cfg=DEFAULT):
    """Value every pair on the real frames of its two decisions and on the two drawn frames.
    pairs: one row per pair with season, file (the match file), a1, a2 (the two decisions' attempt ids), shift1, shift2 (their
    frame shifts: a decision frame is row `shift` of the saved window), onb1, r1, j (decision 1's window: pass 1's passer and
    receiver, the second receiver), onb2, s2 (decision 2's window: its passer, the second receiver), k2 (the option decision 2
    played), lo1, lo2 (whether each decision's lay-off is possible), b1d, b1y (where pass 1 arrived), dur1 and gap.
    fold_model(held_out_season) -> (embed, completion, moment) for the fold that never saw that season: embed(N, BZ, gk, kin,
    vctx) -> (h, nodes) the 128 numbers and the nodes' embeddings at the window's first row (the ball, then the attacking
    slots); completion(N0, h, nodes, candidate, on_ball) -> P(a pass from on_ball to candidate arrives), NaN when the
    candidate is not one; moment(h, possible) -> {"p_break": the clean-break chance over the possible options (possible
    [n, 9]: lowblock.heads.possible_options), "propensity": P(option | moment) [n, 9]}. package_model is the package's.
    folders: the per-match "windows", "window_labels" and "frames_after" folders.
    Returns the pairs valued, with k1, the second receiver's place and the values (c1, pb1 real frame at pass 1; cA, pbA
    literal edit; cB, pbB added edit; c2, pb2 real frame at pass 2; pkA, pkB, pk2 P(k2) on those frames), whether the first
    receiver is on the ball (onA, onB) and whether pass 2's decision frame is in the receiver head's population (ball not yet
    struck: config.receiver.max_ball_acc); and the pairs left out, by reason and gap."""
    F = cfg.frames.graph_frames
    out, left = [], []
    for held in cfg.seasons.all:
        ps = pairs[pairs.season.astype(str) == held]
        if not len(ps):
            continue
        embed, completion, moment = fold_model(held)
        for fn, q in ps.groupby("file", sort=True):
            f9, z, y = np.load(folders["frames_after"] / fn), np.load(folders["windows"] / fn), np.load(folders["window_labels"] / fn)
            i9 = pd.Series(np.arange(len(f9["attempt_id"])), index=f9["attempt_id"]).loc[q.a1.to_numpy()].to_numpy()
            iz = pd.Series(np.arange(len(z["attempt_id"])), index=z["attempt_id"])
            j = q.j.to_numpy(int)
            k1, pos, vel = arrival(q.dur1.to_numpy(float), f9["XY"][i9, :, j], f9["there"][i9], z["N"][iz.loc[q.a1.to_numpy()].to_numpy(), 0, 1 + j, 2:4], cfg)
            got = np.isfinite(pos).all(1) & np.isfinite(vel).all(1)
            left.append(q.loc[~got, ["gap"]].assign(reason="second receiver not on the tape when pass 1 arrives"))
            q = q[got].assign(k1=k1[got], p1d=pos[got, 0], p1y=pos[got, 1], v1d=vel[got, 0], v1y=vel[got, 1])
            if not len(q):
                continue
            w = {}
            for d in ("1", "2"):
                i, sh = iz.loc[q[f"a{d}"].to_numpy()].to_numpy(), q[f"shift{d}"].to_numpy(int)
                w[d] = (shifted(z["N"][i], sh, F), shifted(z["BZ"][i], sh, F), z["gk"][i], shifted(z["kin"][i], sh, F), shifted(y["vctx"][i], sh, F))
            N, BZ, gk, kin, vc = w["1"]
            r1, onb1, onb2, s2, j = q.r1.to_numpy(int), q.onb1.to_numpy(int), q.onb2.to_numpy(int), q.s2.to_numpy(int), q.j.to_numpy(int)
            NA, BA, NB = edited_windows(N, BZ, q[["b1d", "b1y"]].to_numpy(float), q[["p1d", "p1y", "v1d", "v1y"]].to_numpy(float), r1, j, cfg)
            ar = np.arange(len(q))
            vals = {}
            pos1, pos2 = heads.possible_options(q.lo1.to_numpy(bool)), heads.possible_options(q.lo2.to_numpy(bool))      # decision 2's rule on its drawn and real frames
            for tag, (Nw, Bw, g, kn, v), cand, on, pos in (("1", w["1"], r1, onb1, pos1), ("A", (NA, BA, gk, kin, vc), j, r1, pos2), ("B", (NB, BA, gk, kin, vc), j, r1, pos2),
                                                           ("2", w["2"], s2, onb2, pos2)):
                h, nodes = embed(Nw, Bw, g, kn, v)
                m = moment(h, pos)
                vals["c" + tag], vals["pb" + tag] = completion(Nw[:, 0], h, nodes, cand, on), m["p_break"]
                if tag != "1":
                    vals["pk" + tag] = m["propensity"][ar, q.k2.to_numpy(int)]
                if tag in ("A", "B"):
                    vals["on" + tag] = np.hypot(Nw[ar, 0, 1 + on, 0] - Nw[:, 0, 0, 0], Nw[ar, 0, 1 + on, 1] - Nw[:, 0, 0, 1]) <= ANALYSIS.on_ball_m
            acc2 = np.hypot(w["2"][0][:, 0, 0, 4].astype(float), w["2"][0][:, 0, 0, 5].astype(float))
            q = q.assign(**vals, pass2_in_population=np.isfinite(acc2) & (acc2 < cfg.receiver.max_ball_acc))
            drawn, real = np.isfinite(q[["cA", "cB"]].to_numpy()).all(1), np.isfinite(q.c2.to_numpy())
            left.append(q.loc[~drawn, ["gap"]].assign(reason="second receiver not a candidate at pass 1's decision frame"))
            left.append(q.loc[drawn & ~real, ["gap"]].assign(reason="second receiver not a candidate at pass 2's decision frame"))
            out.append(q[drawn & real])
    return pd.concat(out, ignore_index=True), left_out(pd.concat(left, ignore_index=True))


def left_out(L):
    """Pairs left out, by reason and by the samples' gaps."""
    return {r: {f"gap <= {g:.1f} s": int((L[L.reason == r].gap <= g).sum()) for g in ANALYSIS.drawn_gaps_s} for r in sorted(L.reason.unique())}


def check(pairs, frame_table, labels, folders, layoff, fold_model=package_model, cfg=DEFAULT):
    """The drawn-move check on the kept decisions: the pairs whose two decisions are kept (lowblock.decisions.kept), each window read
    at its decision frame (the frame table's frame_shift), the passers' slots from the frame table (onb), decision 2's option
    from the final labels (k_f3B), each decision's lay-off rule from layoff (group, attempt_id, layoff_ok), everything valued
    by fold_model (by default the package's graphs and saved heads). Returns the pairs valued (with pass2_in_population: the
    result reads those inside) and the pairs left out."""
    F = frame_table.set_index(["group", "attempt_id"])
    keep = pd.Series(kept(frame_table), index=F.index)
    k1, k2 = (pd.MultiIndex.from_arrays([pairs.group, pairs[a]]) for a in ("a1", "a2"))
    ok = keep.reindex(k1).fillna(False).to_numpy(bool) & keep.reindex(k2).fillna(False).to_numpy(bool)
    lab = labels.set_index(["group", "attempt_id"]).k_f3B
    lo = layoff.set_index(["group", "attempt_id"]).layoff_ok
    P = pairs[ok].assign(shift1=F.frame_shift.reindex(k1[ok]).to_numpy(int), shift2=F.frame_shift.reindex(k2[ok]).to_numpy(int), onb2=F.onb.reindex(k2[ok]).to_numpy(int),
                         k2=lab.reindex(k2[ok]).to_numpy(int), lo1=lo.reindex(k1[ok]).fillna(False).to_numpy(bool), lo2=lo.reindex(k2[ok]).fillna(False).to_numpy(bool))
    R, left = run(P, fold_model, folders, cfg)
    return R, left | left_out(pairs.loc[~ok, ["gap"]].assign(reason="a decision of the pair is a data error (not kept)"))


def coverage(pairs, moves, in_population, frame_table, cfg=DEFAULT):
    """Coverage by season and pooled (see the module's notes): for the pairs and for every two-pass move (one row each with
    group, a1, a2, season), after dropping those with a data-error decision, the count, the share whose second decision and
    whose first decision lie in the heads' population (in_population: their group and attempt_id), and for the moves, how
    many are pairs."""
    key = lambda T, a: pd.MultiIndex.from_arrays([T.group.astype(str), T[a]])      # noqa: E731
    keep = pd.MultiIndex.from_frame(frame_table.loc[kept(frame_table), ["group", "attempt_id"]])
    pop = pd.MultiIndex.from_frame(in_population[["group", "attempt_id"]])
    paired = pd.MultiIndex.from_arrays([pairs.group.astype(str), pairs.a1, pairs.a2])
    rows = []
    for name, T in (("pairs", pairs), ("every two-pass move", moves)):
        T = T[key(T, "a1").isin(keep) & key(T, "a2").isin(keep)]
        in1, in2 = key(T, "a1").isin(pop), key(T, "a2").isin(pop)
        is_pair = pd.MultiIndex.from_arrays([T.group.astype(str), T.a1, T.a2]).isin(paired)
        sea = T.season.astype(str).to_numpy()
        for s in tuple(cfg.seasons.all) + ("pooled",):
            m = np.ones(len(T), bool) if s == "pooled" else sea == s
            share = lambda v: float(100 * v[m].mean()) if m.any() else np.nan      # noqa: E731
            rows.append({"set": name, "season": s, "count": int(m.sum()), "second decision in the population %": share(in2), "first decision in the population %": share(in1),
                         "both in the population %": share(in1 & in2), "of which pairs": int(is_pair[m].sum())})
    return pd.DataFrame(rows)


def calibration_gap(p, y, bins=None):
    """Mean |predicted - observed| over equal-count bins of p (by rank, ties in row order), in points."""
    bins = bins or ANALYSIS.drawn_bins
    b = np.argsort(np.argsort(p, kind="stable"), kind="stable") * bins // len(p)
    n = np.bincount(b, minlength=bins)
    return float(100 * np.mean(np.abs(np.bincount(b, p, bins) - np.bincount(b, y, bins)) / n))


def resampled_gaps(p, y, mc, W, bins=None):
    """The calibration gap in each whole-match resample: rows repeated as often as their match is drawn, then equal-count bins."""
    bins = bins or ANALYSIS.drawn_bins
    o = np.argsort(p, kind="stable")
    po, yo, mo = p[o], y[o], mc[o]
    out = np.empty(len(W))
    for r, w in enumerate(W):
        rows = np.repeat(np.arange(len(o)), w[mo].astype(int))
        b = np.arange(len(rows)) * bins // len(rows)
        with np.errstate(invalid="ignore", divide="ignore"):                  # a tiny sample can leave a bin empty: that resample is NaN
            out[r] = 100 * np.mean(np.abs(np.bincount(b, po[rows], bins) - np.bincount(b, yo[rows], bins)) / np.bincount(b, None, bins))
    return out


def auc_interval(p, y, mc, W):
    """The AUC's interval over the whole-match resamples (ties ignored: the values are continuous)."""
    W = W.astype(np.float32)
    o = np.argsort(p, kind="stable")
    w, yo = W[:, mc[o]], np.asarray(y)[o].astype(np.float32)
    neg = np.cumsum(w * (1 - yo)[None, :], 1)
    a = (w * yo[None, :] * neg).sum(1) / ((w * yo[None, :]).sum(1) * neg[:, -1])
    return B.interval(a)


def summary(R, cfg=DEFAULT):
    """One row per sample (gap), edit and value: the drawn values' AUC (its whole-match interval on the main sample), their
    calibration gap with its interval, the mean drawn value, the observed rate and the real frame's mean, AUC and gap, and the
    optimism (drawn minus real, points). R holds the pairs with their values and the real-frame
    values at pass 2, c2 (completion of pass 2) and pb2 (clean-break chance of decision 2)."""
    main = ANALYSIS.drawn_gaps_s[0]
    rows = []
    for g in ANALYSIS.drawn_gaps_s:
        q = R[R.gap <= g]
        qf = q[q.filtered2.astype(bool)]
        for edit, tag in (("literal edit", "A"), ("first receiver also on the ball", "B")):
            for value, d, p, real, yc in (("completion of pass 2", q, "c" + tag, "c2", "completed2"), ("clean break after decision 2", qf, "pb" + tag, "pb2", "brk2")):
                y, p2, pr = d[yc].to_numpy(float), d[p].to_numpy(float), d[real].to_numpy(float)
                mc, W = B.match_weights(d.sb_match_id.to_numpy(), d.season.to_numpy(), cfg)
                gaps = resampled_gaps(p2, y, mc, W)
                rows.append({"sample": f"gap <= {g:.1f} s", "edit": edit, "value": value, "rows": int(len(d)), "drawn AUC": float(roc_auc_score(y, p2)),
                             "drawn AUC 95%": auc_interval(p2, y, mc, W) if g == main else None, "drawn calibration gap, points": calibration_gap(p2, y),
                             "drawn calibration gap 95%": B.interval(gaps),
                             "drawn mean %": float(100 * p2.mean()), "observed %": float(100 * y.mean()), "real-frame mean %": float(100 * pr.mean()),
                             "real-frame AUC": float(roc_auc_score(y, pr)), "real-frame calibration gap, points": calibration_gap(pr, y),
                             "optimism, points (drawn minus real)": float(100 * (p2 - pr).mean())})
    return pd.DataFrame(rows)


def support(R, cfg=DEFAULT):
    """P(the option decision 2 played | frame) on the drawn frames and on the real frame at pass 2: per sample (gap) and frame,
    the share below the support floor (config.propensity.support_floor) and the median; for a drawn frame, also the median
    drawn minus real and the share of pairs below the floor on the drawn frame but not on the real one."""
    floor, rows = cfg.propensity.support_floor, []
    for g in ANALYSIS.drawn_gaps_s:
        q = R[R.gap <= g]
        real = q.pk2.to_numpy(float)
        for frame, col in (("literal edit", "pkA"), ("first receiver also on the ball", "pkB"), ("real frame at pass 2", "pk2")):
            v = q[col].to_numpy(float)
            r = {"sample": f"gap <= {g:.1f} s", "frame": frame, "pairs": int(len(q)), f"P(played option) below {floor} %": float(100 * np.mean(v < floor)), "median P(played option)": float(np.median(v))}
            if col != "pk2":
                r |= {"median drawn minus real": float(np.median(v - real)), "below the floor on the drawn frame only %": float(100 * np.mean((v < floor) & (real >= floor)))}
            rows.append(r)
    return pd.DataFrame(rows)


def release(pairs, moves, frame_table, labels, in_population, folders, layoff, fold_model=package_model, cfg=DEFAULT):
    """The drawn-move check: the pairs whose pass 2 lies in the heads' population (the result) and every pair, each with its
    summary, the propensity on the frames, and the coverage. Returns the tables, the
    entry for analysis.json and the values per pair."""
    R, left = check(pairs, frame_table, labels, folders, layoff, fold_model, cfg)
    tables, entry = {}, {"pairs left out": left}
    for name, D in (("drawn_move", R[R.pass2_in_population]), ("drawn_move_all_pairs", R)):
        tables[name] = summary(D, cfg)
        tables[name.replace("drawn_move", "drawn_move_support")] = support(D, cfg)
        entry["pass 2 in the heads' population" if name == "drawn_move" else "all pairs"] = {"pairs": int(len(D))}
    tables["drawn_move_coverage"] = coverage(pairs, moves, in_population, frame_table, cfg)
    entry["coverage"] = tables["drawn_move_coverage"].to_dict("records")
    return tables, entry, R
