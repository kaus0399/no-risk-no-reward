"""The small heads on the frozen graph's 128 numbers, one leave-one-season-out fold at a time.

  state heads   option-blind: P(ball lost within 5 s) and P(a shot of ours to come) from one head with two outputs; xG =
                P(shot) x the fold's mean attack xG when a shot followed; P(clean break) from its own head, fitted on
                FILTERED decisions
  option heads  the same two heads with the option played added as one of nine: every decision's chances and xG under each
                of the nine options (its Q), one table per seed; an option's Q is the mean over the five seeds
  propensity    P(option | the moment): multinomial logistic regression on the 128 numbers
  V_mix         the value of the moment, V = sum over the options possible at that moment of P(option | moment) x Q(option),
                divided by the sum of P over those options. The only option that can be impossible is the lay-off: it is
                possible only when its precondition holds (lowblock.analysis.validation.layoff_ok); every other option is
                always possible (possible_options)
  receiver      who receives (a softmax over the candidates) and completion (a logistic for one candidate), from the node
                embeddings at the decision frame, on decisions whose ball is not yet struck

The state, option, receiver and completion heads are two-layer MLPs (GELU, dropout) fitted with AdamW in batches, stopped
early on the validation loss and calibrated by one temperature per output on the validation matches. Splits: train = the
other four seasons' non-validation matches, validation = their file-hash-0 matches, the held-out season is scored once (the
propensity, which has no early stopping, is fitted on all of the other four seasons). Every function takes arrays and returns
arrays or tables; reading and writing files is left to the run_heads.py script.

Saved heads: run_heads.py writes each fold's fitted state, receiver and completion heads to derived/heads/fold_<season>.pt
and its V_mix heads to derived/vmix_heads/fold_<season>.pt (read both with load(); tensors, lists and numbers only):
  {"fold": season,
   "state": {"turnover_shot": {"state": weights, "temperature": [lost, shot], "mu": [1, 128], "sd": [1, 128]},
             "break": {"state": weights, "temperature": [break], "mu": [1, 128], "sd": [1, 128]},
             "xg_constant": the training seasons' mean attack xG when a shot followed},
   "receiver": {"A": {"state": weights, "temperature": [t]},          who receives
                "C": {"state": weights, "temperature": [t]},          completion
                "standardise": {"candidate", "passer", "ball", "h": {"mu", "sd"}}}}
  {"fold": season, "seeds": [...],
   "options": [per seed: {"turnover_shot": {...}, "break": {...}, "xg_when_a_shot_followed": [9]}],
   "propensity": {"coef": [9, 128], "intercept": [9], "mu": [1, 128], "sd": [1, 128]}}
predict_state, predict_receiver and predict_vmix give the heads' values on any decisions or frames; the held-out scores are
made by these same functions.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from lowblock.config import DEFAULT, HEAD_FIT, OPTIONS

KEY = ["group", "attempt_id"]
EYE = np.eye(len(OPTIONS), dtype=np.float32)
SLOTS = 11                        # attacking slots: the receiver's candidates
CHUNK = 8192                      # decisions per forward pass when the receiver heads score many rows
NOT_A_CANDIDATE = -1e9            # the logit of a slot that cannot receive


class Head(nn.Module):
    """d_in -> hidden (GELU, dropout) -> outputs. One output comes back as a vector, several as columns."""

    def __init__(self, d_in, outputs=1, cfg=DEFAULT):
        super().__init__()
        self.outputs = outputs
        self.net = nn.Sequential(nn.Linear(d_in, cfg.heads.hidden), nn.GELU(), nn.Dropout(cfg.heads.dropout), nn.Linear(cfg.heads.hidden, outputs))

    def forward(self, x):
        z = self.net(x)
        return z.squeeze(-1) if self.outputs == 1 else z


def splits(season, val, held):
    """Held-out, training and validation rows of the fold that holds `held` out."""
    te = np.asarray(season).astype(str) == held
    val = np.asarray(val, bool)
    return te, ~te & ~val, ~te & val


def moments(h, rows, fit_cfg=HEAD_FIT):
    """Mean and spread of h over the rows, to standardise with (the spread kept away from 0)."""
    return h[rows].mean(0, keepdims=True), h[rows].std(0, keepdims=True) + fit_cfg.eps_sd


def _early_stopped(net, train_loss, valid_loss, n_train, seed, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """AdamW in batches over a new permutation of the training rows each pass; keeps the state with the best validation
    loss and stops after `patience` passes without a better one. train_loss(rows) is the loss of those training rows,
    valid_loss() the validation loss. Leaves net in the best state, in eval mode. Returns (passes run, best loss)."""
    hc = cfg.heads
    opt = torch.optim.AdamW(net.parameters(), lr=hc.lr, weight_decay=hc.weight_decay)
    best, state, bad, passes = np.inf, None, 0, 0
    rng = np.random.default_rng(seed)
    for _ in range(hc.max_epochs):
        net.train()
        perm = rng.permutation(n_train)
        for i in range(0, len(perm), hc.batch):
            loss = train_loss(perm[i:i + hc.batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(valid_loss())
        passes += 1
        if v < best - fit_cfg.min_delta:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= hc.patience:
                break
    net.load_state_dict(state)
    net.eval()
    return passes, best


def _temperature(z, y, lossf, fit_cfg=HEAD_FIT):
    """One temperature t for logits z on the validation matches: the t minimising lossf(z / t, y)."""
    lt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([lt], lr=fit_cfg.lbfgs_lr, max_iter=fit_cfg.temperature_max_iter)

    def closure():
        opt.zero_grad()
        loss = lossf(z / lt.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(lt.detach().exp())


def fit(X_tr, Y_tr, X_va, Y_va, seed, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """A binary head on float32 features. Y [n] for one output or [n, m] for m outputs (0/1 or soft targets), each output
    weighing the same in the loss. Returns (net, one temperature per output, fit log)."""
    outputs = 1 if Y_tr.ndim == 1 else Y_tr.shape[1]
    torch.manual_seed(seed)
    net = Head(X_tr.shape[1], outputs, cfg)
    bce = nn.BCEWithLogitsLoss()
    Xt, Yt, Xv, Yv = map(torch.from_numpy, (X_tr, Y_tr, X_va, Y_va))
    passes, best = _early_stopped(net, lambda ix: bce(net(Xt[ix]), Yt[ix]), lambda: bce(net(Xv), Yv), len(Xt), seed, cfg, fit_cfg)
    with torch.no_grad():
        zv = net(Xv)
    cols = [(zv, Yv)] if outputs == 1 else [(zv[:, j], Yv[:, j]) for j in range(outputs)]
    temp = [_temperature(z, y, bce, fit_cfg) for z, y in cols]
    return net, temp, {"epochs_run": passes, "best_val_loss": round(best, 5), "temperature": [round(t, 4) for t in temp]}


def predict(net, temp, X):
    """Calibrated probabilities (float64): [n] for a one-output head, [n, m] otherwise."""
    with torch.no_grad():
        z = net(torch.from_numpy(X)).numpy().astype(np.float64)
    return 1 / (1 + np.exp(-z / (temp[0] if z.ndim == 1 else np.array(temp)[None, :])))


def _packed(net, temp, **tensors):
    """A fitted head as plain values for saving: its weights, its temperatures and any standardisation tensors."""
    return {"state": {k: v.detach().clone() for k, v in net.state_dict().items()}, "temperature": [float(t) for t in temp], **tensors}


def _rebuilt(part, cfg=DEFAULT):
    """The head saved in `part`, in eval mode (its sizes read from its weights)."""
    w = part["state"]
    net = Head(w["net.0.weight"].shape[1], w["net.3.weight"].shape[0], cfg)
    net.load_state_dict(w)
    net.eval()
    return net


def _tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def load(path):
    """A fold's saved heads (derived/heads/fold_<season>.pt, see the module's notes): {"fold", "state", "receiver"}."""
    return torch.load(path, map_location="cpu")


def predict_state(saved, h, cfg=DEFAULT):
    """The saved state heads (saved["state"] of a fold) on the 128 numbers h [n, 128]: a dict of [n] arrays p_turn, p_shot,
    xg and p_break (the break head on every row; it was fitted on FILTERED decisions)."""
    h = np.asarray(h, np.float32)
    ts, br = saved["turnover_shot"], saved["break"]
    p2 = predict(_rebuilt(ts, cfg), ts["temperature"], ((h - ts["mu"].numpy()) / ts["sd"].numpy()).astype(np.float32))
    pb = predict(_rebuilt(br, cfg), br["temperature"], ((h - br["mu"].numpy()) / br["sd"].numpy()).astype(np.float32))
    return {"p_turn": p2[:, 0], "p_shot": p2[:, 1], "xg": p2[:, 1] * saved["xg_constant"], "p_break": pb}


def state_heads(E, filtered, brk, held, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """The option-blind state heads of one fold, scored on its held-out season.

    E: the fold's embeddings (h, season, val, lost, shot, axg, group, attempt_id, frame_shift), one row per decision;
    filtered, brk [n] aligned with E (brk is defined on FILTERED decisions). Returns (table, fit log, saved heads). In the
    table P(break) is NaN outside FILTERED; p_break_unfiltered gives the break head's value on every decision.
    """
    te, tr, va = splits(E["season"], E["val"], held)
    filt = np.asarray(filtered, bool)
    brk = np.where(filt, np.asarray(brk, float), np.nan)
    seed = cfg.heads.seeds[0]
    h = E["h"].astype(np.float32)
    mu, sd = moments(h, tr, fit_cfg)
    X = ((h - mu) / sd).astype(np.float32)
    Y2 = np.stack([E["lost"], E["shot"]], 1).astype(np.float32)
    net2, temp2, f2 = fit(X[tr], Y2[tr], X[va], Y2[va], seed, cfg, fit_cfg)
    c_att = float(E["axg"][~te & (E["shot"] == 1)].mean())
    mub, sdb = moments(h, tr & filt, fit_cfg)
    Xb = ((h - mub) / sdb).astype(np.float32)
    yb = brk.astype(np.float32)
    net1, temp1, f1 = fit(Xb[tr & filt], yb[tr & filt], Xb[va & filt], yb[va & filt], seed, cfg, fit_cfg)
    saved = {"turnover_shot": _packed(net2, temp2, mu=_tensor(mu), sd=_tensor(sd)), "break": _packed(net1, temp1, mu=_tensor(mub), sd=_tensor(sdb)),
             "xg_constant": c_att}
    p = predict_state(saved, h[te], cfg)
    O = pd.DataFrame({"group": np.asarray(E["group"]).astype(str)[te], "attempt_id": E["attempt_id"][te], "season": held, "filtered": filt[te],
                      "frame_shift": E["frame_shift"][te], "p_turn": p["p_turn"], "p_shot": p["p_shot"], "xg": p["xg"],
                      "p_break": np.where(filt[te], p["p_break"], np.nan), "p_break_unfiltered": p["p_break"], "xg_constant": c_att})
    assert np.isfinite(O[["p_turn", "p_shot", "xg", "p_break_unfiltered"]].to_numpy()).all()
    return O, {"rows": {"train": int(tr.sum()), "validation": int(va.sum()), "held_out": int(te.sum())},
               "turnover_shot": f2, "break": f1, "xg_constant": round(c_att, 6)}, saved


def predict_options(saved, h, cfg=DEFAULT):
    """One seed's saved option heads on the 128 numbers h [n, 128]: a dict of [n] arrays, for each option j in turn pt_j
    (lost), ps_j (shot), pb_j (clean break) and xg_j."""
    h = np.asarray(h, np.float32)
    ts, br = saved["turnover_shot"], saved["break"]
    X = ((h - ts["mu"].numpy()) / ts["sd"].numpy()).astype(np.float32)
    Xb = ((h - br["mu"].numpy()) / br["sd"].numpy()).astype(np.float32)
    net2, net1 = _rebuilt(ts, cfg), _rebuilt(br, cfg)
    out, n = {}, len(h)
    for j in range(len(OPTIONS)):
        ok = np.repeat(EYE[j][None, :], n, 0)
        p2 = predict(net2, ts["temperature"], np.concatenate([X, ok], 1))
        out[f"pt_{j}"], out[f"ps_{j}"] = p2[:, 0], p2[:, 1]
        out[f"pb_{j}"] = predict(net1, br["temperature"], np.concatenate([Xb, ok], 1)).reshape(-1)
        out[f"xg_{j}"] = p2[:, 1] * saved["xg_when_a_shot_followed"][j]
    return out


def option_heads(E, k, filtered, brk, held, seed, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """The option heads of one fold and one seed, scored on its held-out season under each of the nine options.

    E: the fold's embeddings (see state_heads); k [n]: the option played (0-8); filtered, brk [n]. Returns (table, fit log,
    saved heads); the table has, for option j, pt_j (lost), ps_j (shot), pb_j (clean break) and xg_j = ps_j x the mean
    attack xG when a shot followed option j in the training seasons.
    """
    te, tr, va = splits(E["season"], E["val"], held)
    k = np.asarray(k).astype(int)
    filt = np.asarray(filtered, bool)
    brk = np.where(filt, np.asarray(brk, float), 0.0).astype(np.float32)
    h = E["h"].astype(np.float32)
    mu, sd = moments(h, tr, fit_cfg)
    mub, sdb = moments(h, tr & filt, fit_cfg)
    X, Xb = ((h - mu) / sd).astype(np.float32), ((h - mub) / sdb).astype(np.float32)
    Y2 = np.stack([E["lost"], E["shot"]], 1).astype(np.float32)
    oh = EYE[k]
    net2, temp2, f2 = fit(np.concatenate([X[tr], oh[tr]], 1), Y2[tr], np.concatenate([X[va], oh[va]], 1), Y2[va], seed, cfg, fit_cfg)
    net1, temp1, f1 = fit(np.concatenate([Xb[tr & filt], oh[tr & filt]], 1), brk[tr & filt], np.concatenate([Xb[va & filt], oh[va & filt]], 1), brk[va & filt], seed, cfg, fit_cfg)
    shot4 = ~te & (E["shot"] == 1)
    cxg = np.array([float(E["axg"][shot4 & (k == j)].mean()) if (shot4 & (k == j)).any() else np.nan for j in range(len(OPTIONS))])
    saved = {"turnover_shot": _packed(net2, temp2, mu=_tensor(mu), sd=_tensor(sd)), "break": _packed(net1, temp1, mu=_tensor(mub), sd=_tensor(sdb)),
             "xg_when_a_shot_followed": [float(c) for c in cxg]}
    O = pd.DataFrame({"group": np.asarray(E["group"]).astype(str)[te], "attempt_id": E["attempt_id"][te], "season": held, "k": k[te], "filtered": filt[te]})
    for c, v in predict_options(saved, h[te], cfg).items():
        O[c] = v
    return O, {"seed": seed, "turnover_shot": f2, "break": f1, "xg_when_a_shot_followed": [round(float(c), 6) for c in cxg]}, saved


def ensemble(tables):
    """The mean over seeds of the option tables (the same decisions in each), column by column, in the first table's order."""
    base = tables[0][KEY + ["season", "k", "filtered"]].reset_index(drop=True)
    cols = [c for c in tables[0].columns if c[:3] in ("pt_", "ps_", "pb_", "xg_")]
    idx = pd.MultiIndex.from_frame(base[KEY])
    S = np.stack([t.set_index(KEY).reindex(idx)[cols].to_numpy(float) for t in tables])
    assert np.isfinite(S).all(), "a seed's table misses a decision"
    return pd.concat([base, pd.DataFrame(S.mean(0), columns=cols)], axis=1)


def _logistic(cfg=DEFAULT):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=cfg.propensity.C, max_iter=cfg.propensity.max_iter)


def predict_propensity(saved, h, cfg=DEFAULT):
    """The saved propensity on the 128 numbers h [n, 128]: P(option | moment) [n, 9] (float64)."""
    m = _logistic(cfg)
    m.coef_, m.intercept_, m.classes_ = saved["coef"].numpy(), saved["intercept"].numpy(), np.arange(len(OPTIONS))
    return m.predict_proba((np.asarray(h, np.float64) - saved["mu"].numpy()) / saved["sd"].numpy())


def propensity(E, k, held, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """P(option | the moment) for the held-out season's decisions (float32 columns p_0 .. p_8): a multinomial logistic
    regression on the 128 numbers, standardised and fitted on every decision of the other four seasons. Returns (table, log
    loss on the held-out season of the model and of the training seasons' option shares, saved propensity)."""
    from sklearn.metrics import log_loss
    season = np.asarray(E["season"]).astype(str)
    tr, te = season != held, season == held
    k = np.asarray(k).astype(int)
    h = E["h"].astype(np.float64)
    mu, sd = moments(h, tr, fit_cfg)
    m = _logistic(cfg).fit((h[tr] - mu) / sd, k[tr])
    assert list(m.classes_) == list(range(len(OPTIONS))), "an option never played in the training seasons"
    saved = {"coef": _tensor(m.coef_), "intercept": _tensor(m.intercept_), "mu": _tensor(mu), "sd": _tensor(sd)}
    P = predict_propensity(saved, h[te], cfg)
    base = np.bincount(k[tr], minlength=len(OPTIONS)) / tr.sum()
    O = pd.DataFrame({"group": np.asarray(E["group"]).astype(str)[te], "attempt_id": E["attempt_id"][te]})
    for j in range(len(OPTIONS)):
        O[f"p_{j}"] = P[:, j].astype(np.float32)
    labels = range(len(OPTIONS))
    return O, {"held_out_log_loss": round(float(log_loss(k[te], P, labels=labels)), 4),
               "held_out_log_loss_option_shares": round(float(log_loss(k[te], np.tile(base, (te.sum(), 1)), labels=labels)), 4)}, saved


VMIX = (("p_turn", "pt"), ("p_break", "pb"), ("p_shot", "ps"))      # V_mix's values and the option-table columns they mix
LAYOFF = OPTIONS.index("lay-off")


def possible_options(layoff_ok):
    """possible [n, 9]: the options possible at each moment. Every option is possible but the lay-off, which is possible only
    where its precondition holds (layoff_ok [n]: lowblock.analysis.validation.layoff_ok)."""
    possible = np.ones((len(layoff_ok), len(OPTIONS)), bool)
    possible[:, LAYOFF] = np.asarray(layoff_ok, bool)
    return possible


def weights(P, possible=None):
    """The options' weights in V: P(option | moment) [n, 9] over the possible options (possible [n, 9]), rescaled to sum to one
    where an option is impossible (its weight is 0); P itself where every option is possible, or when possible is None."""
    if possible is None:
        return P
    possible = np.asarray(possible, bool)
    rows = ~possible.all(1)
    if not rows.any():
        return P
    W = P.copy(order="K")                                                   # P's memory layout: the sums run as without the rule
    Wp = np.where(possible[rows], P[rows], 0.0)
    W[rows] = Wp / Wp.sum(1, keepdims=True)
    return W


def vmix(prop, q, possible=None):
    """V per decision: the options' Q weighted by P(option | moment) over the options possible at that moment, V = sum over the
    possible options of P x Q / sum over them of P, for the chance of losing the ball, of a clean break and of a shot (where
    every option is possible this is sum P x Q). prop: p_0 .. p_8 per decision; q: the option table (ensemble()); possible:
    [n, 9] in q's order (possible_options), None for every option possible. In q's order."""
    X = q[KEY].merge(prop, on=KEY, validate="one_to_one").merge(q, on=KEY, validate="one_to_one")
    P = weights(X[[f"p_{j}" for j in range(len(OPTIONS))]].to_numpy(float), possible)
    v = {name: (P * X[[f"{c}_{j}" for j in range(len(OPTIONS))]].to_numpy(float)).sum(1) for name, c in VMIX}
    return pd.DataFrame({"group": X.group, "attempt_id": X.attempt_id, **v})


def predict_vmix(saved, h, cfg=DEFAULT, possible=None):
    """V on any readings h [n, 128] (decisions or counterfactual frames) from a fold's saved V_mix heads: a dict of [n] arrays
    p_turn, p_break, p_shot, over the options possible at each reading (possible [n, 9], None for every option possible). As
    vmix(): Q is the mean over the seeds of the option heads, P the propensity held as the propensity table holds it
    (float32), and the options are summed one after another."""
    Q = [predict_options(s, h, cfg) for s in saved["options"]]
    P = weights(predict_propensity(saved["propensity"], h, cfg).astype(np.float32).astype(np.float64), possible)
    J = range(len(OPTIONS))
    out = {}
    for name, c in VMIX:
        M = np.stack([np.stack([q[f"{c}_{j}"] for j in J], 1) for q in Q]).mean(0)
        v = np.zeros(len(P))
        for j in J:
            v = v + P[:, j] * M[:, j]
        out[name] = v
    return out


def _candidates(N0, onb):
    """[n, 11]: the attacking slots on the tape at the decision frame, the passer's own slot left out."""
    return np.isfinite(N0[:, 1:1 + SLOTS, 0]) & (np.arange(SLOTS)[None, :] != onb[:, None])


def _receiver_stats(nodes, h, onb, cand, rows, fit_cfg=HEAD_FIT):
    """Mean and spread over the training rows of each block the receiver heads read: a candidate's node (over candidate
    slots only), the passer's node, the ball's node and the 128 numbers."""
    Xc = nodes[:, 1:1 + SLOTS]
    stats = {"candidate": {"mu": Xc[rows][cand[rows]].mean(0), "sd": Xc[rows][cand[rows]].std(0) + fit_cfg.eps_sd}}
    for name, a in (("passer", nodes[np.arange(len(nodes)), 1 + onb]), ("ball", nodes[:, 0]), ("h", h)):
        stats[name] = {"mu": a[rows].mean(0), "sd": a[rows].std(0) + fit_cfg.eps_sd}
    return stats


def _receiver_inputs(nodes, h, onb, stats):
    """The standardised inputs: every slot's node [n, 11, 96] and the context [n, 320] (passer's node, ball's node, h)."""
    st = lambda a, name: ((a - stats[name]["mu"]) / stats[name]["sd"]).astype(np.float32)      # noqa: E731
    ctx = np.concatenate([st(nodes[np.arange(len(nodes)), 1 + onb], "passer"), st(nodes[:, 0], "ball"), st(h, "h")], 1)
    return torch.from_numpy(st(nodes[:, 1:1 + SLOTS], "candidate")), torch.from_numpy(ctx)


def _receiver_scores(netA, tA, netC, tC, cand, Xc, ctx):
    """PA [n, 11]: who receives (a softmax over the candidates); C [n, 11]: completion. NaN where a slot is not a candidate."""
    n = len(cand)
    PA, Cv = np.full((n, SLOTS), np.nan), np.full((n, SLOTS), np.nan)
    with torch.no_grad():
        for i in range(0, n, CHUNK):
            F = torch.cat([Xc[i:i + CHUNK], ctx[i:i + CHUNK][:, None, :].expand(-1, SLOTS, -1)], -1)
            m = torch.from_numpy(cand[i:i + CHUNK])
            pa = torch.softmax((netA(F) / tA).masked_fill(~m, NOT_A_CANDIDATE), 1).numpy().astype(np.float64)
            cc = 1 / (1 + np.exp(-netC(F).numpy().astype(np.float64) / tC))
            mm = m.numpy()
            PA[i:i + CHUNK], Cv[i:i + CHUNK] = np.where(mm, pa, np.nan), np.where(mm, cc, np.nan)
    return PA, Cv


def predict_receiver(saved, N0, h, nodes, onb, cfg=DEFAULT):
    """The saved receiver and completion heads (saved["receiver"] of a fold) on decisions given by the tracking at the
    decision frame N0 [n, 23, 6], the 128 numbers h [n, 128], the node embeddings [n, 12, 96] and the passer's slot onb [n].
    Returns PA, C [n, 11] (NaN where a slot is not a candidate)."""
    onb = np.asarray(onb).astype(int)
    stats = {k: {"mu": v["mu"].numpy(), "sd": v["sd"].numpy()} for k, v in saved["standardise"].items()}
    Xc, ctx = _receiver_inputs(nodes, np.asarray(h, np.float32), onb, stats)
    A, C = saved["A"], saved["C"]
    return _receiver_scores(_rebuilt(A, cfg), A["temperature"][0], _rebuilt(C, cfg), C["temperature"][0], _candidates(N0, onb), Xc, ctx)


def receiver_heads(labels, N0, h, nodes, held, cfg=DEFAULT, fit_cfg=HEAD_FIT):
    """The receiver head (who receives) and the completion head (does the pass to this player arrive) of one fold.

    labels: one row per decision with group, attempt_id, season, val, onb (the passer's slot), rec_slot (the slot that
    received a completed pass, -1 none), tgt_slot (the named target of a failed one, -1 none), a_row (completed pass or cross
    with its recipient found), f_row (failed one with a named target); N0 [n, 23, 6]: the tracking at the decision frame;
    h [n, 128]; nodes [n, 12, 96]: the ball's and the 11 attacking slots' node embeddings; all in the labels' order.
    Candidates are the attacking players on the tape other than the passer. Only decisions whose ball is not yet struck at
    the decision frame (ball acceleration below the limit) are fitted and scored. Each head reads [the candidate's node, the
    passer's node, the ball's node, the 128 numbers], standardised on the fold's training rows.
    Returns (scores of the held-out season's decisions, log, saved heads).
    """
    from sklearn.metrics import roc_auc_score
    n = len(labels)
    seed = cfg.heads.seeds[0]
    onb = labels.onb.to_numpy(int)
    cand = _candidates(N0, onb)
    dist = np.where(cand, np.hypot(N0[:, 1:1 + SLOTS, 0] - N0[:, :1, 0], N0[:, 1:1 + SLOTS, 1] - N0[:, :1, 1]), np.inf)
    acc = np.hypot(N0[:, 0, 4].astype(float), N0[:, 0, 5].astype(float))
    keep = np.isfinite(acc) & (acc < cfg.receiver.max_ball_acc)
    sea, val = labels.season.astype(str).to_numpy(), labels.val.to_numpy(bool)
    tr, va, te = (sea != held) & ~val & keep, (sea != held) & val & keep, (sea == held) & keep
    stats = _receiver_stats(nodes, h, onb, cand, tr, fit_cfg)
    Xc, ctx = _receiver_inputs(nodes, h, onb, stats)
    cand_t = torch.from_numpy(cand)

    def feats(rows, slots=None):
        """[B, 11, d] for every slot of the rows, or [B, d] for one slot a row."""
        r = torch.as_tensor(rows)
        if slots is None:
            return torch.cat([Xc[r], ctx[r][:, None, :].expand(-1, SLOTS, -1)], -1)
        return torch.cat([Xc[r, torch.as_tensor(slots)], ctx[r]], -1)

    def train(kind, rtr, rva, ytr, yva, s_tr=None, s_va=None):
        """Head A: cross-entropy over the candidates; head C: logistic for one slot. Then one temperature."""
        torch.manual_seed(seed)
        net = Head(Xc.shape[-1] + ctx.shape[-1], 1, cfg)
        yt, yv = torch.from_numpy(ytr), torch.from_numpy(yva)
        lossf = {"A": nn.CrossEntropyLoss(), "C": nn.BCEWithLogitsLoss()}[kind]

        def out(rows, slots):
            if kind == "A":
                return net(feats(rows)).masked_fill(~cand_t[torch.as_tensor(rows)], NOT_A_CANDIDATE)
            return net(feats(rows, slots))

        def valid():
            with torch.no_grad():
                return torch.cat([out(rva[i:i + CHUNK], None if s_va is None else s_va[i:i + CHUNK]) for i in range(0, len(rva), CHUNK)])
        passes, best = _early_stopped(net, lambda ix: lossf(out(rtr[ix], None if s_tr is None else s_tr[ix]), yt[ix]),
                                      lambda: lossf(valid(), yv), len(rtr), seed, cfg, fit_cfg)
        t = _temperature(valid(), yv, lossf, fit_cfg)
        return net, t, {"epochs_run": passes, "best_val_loss": round(best, 5), "temperature": round(t, 4), "train_rows": int(len(rtr)), "val_rows": int(len(rva))}

    idx = np.arange(n)
    a_row, f_row = labels.a_row.to_numpy(bool), labels.f_row.to_numpy(bool)
    rec, tgt = labels.rec_slot.to_numpy(int), labels.tgt_slot.to_numpy(int)
    a_row = a_row & (rec >= 0) & cand[idx, np.clip(rec, 0, SLOTS - 1)]               # the recipient must be on the tape at the decision frame
    f_row = f_row & (tgt >= 0) & cand[idx, np.clip(tgt, 0, SLOTS - 1)]
    slot_c = np.where(a_row, rec, tgt)
    c_row = a_row | f_row
    info = {"fold": held, "rows": {"train_decisions": int(tr.sum()), "validation_decisions": int(va.sum()), "held_out_decisions": int(te.sum())},
            "ball not yet struck at the decision frame %": round(float(100 * keep.mean()), 2)}
    netA, tA, info["A"] = train("A", idx[tr & a_row], idx[va & a_row], rec[tr & a_row].astype(np.int64), rec[va & a_row].astype(np.int64))
    netC, tC, info["C"] = train("C", idx[tr & c_row], idx[va & c_row], a_row[tr & c_row].astype(np.float32), a_row[va & c_row].astype(np.float32), slot_c[tr & c_row], slot_c[va & c_row])
    saved = {"A": _packed(netA, [tA]), "C": _packed(netC, [tC]),
             "standardise": {k: {"mu": _tensor(v["mu"]), "sd": _tensor(v["sd"])} for k, v in stats.items()}}
    PA, Cv = predict_receiver(saved, N0[te], h[te], nodes[te], onb[te], cfg)
    # held-out checks: the receiver against the teammate nearest the ball, completion's ranking and calibration
    qa = a_row[te]
    ra = rec[te][qa]
    pa, da = np.nan_to_num(PA[qa], nan=-1.0), dist[te][qa]
    top1, top3 = pa.argmax(1) == ra, (np.argsort(-pa, 1)[:, :3] == ra[:, None]).any(1)
    b1, b3 = da.argmin(1) == ra, (np.argsort(da, 1)[:, :3] == ra[:, None]).any(1)
    info["A_held_out"] = {"rows": int(qa.sum()), "top1": round(float(top1.mean()), 4), "top3": round(float(top3.mean()), 4),
                          "baseline_nearest_top1": round(float(b1.mean()), 4), "baseline_three_nearest_top3": round(float(b3.mean()), 4)}
    qc = c_row[te]
    yc, pc = a_row[te][qc].astype(float), Cv[qc][np.arange(qc.sum()), slot_c[te][qc]]
    bins = np.argsort(np.argsort(pc)) * 10 // len(pc)
    ece = float(sum(abs(pc[bins == b].mean() - yc[bins == b].mean()) * (bins == b).mean() for b in range(10)))
    info["C_held_out"] = {"rows": int(qc.sum()), "completed_share": round(float(yc.mean()), 4), "auc": round(float(roc_auc_score(yc, pc)), 4), "ece_10_bins": round(ece, 4)}
    PAz = np.nan_to_num(PA, nan=-1.0)
    scores = {"group": labels.group.to_numpy()[te].astype(str), "attempt_id": labels.attempt_id.to_numpy()[te], "PA": PA.astype(np.float32), "C": Cv.astype(np.float32),
              "a_row": qa, "rec_slot": rec[te].astype(np.int8), "a_top1": np.where(qa, PAz.argmax(1) == rec[te], False),
              "a_top3": np.where(qa, (np.argsort(-PAz, 1)[:, :3] == rec[te][:, None]).any(1), False)}
    return scores, info, saved
