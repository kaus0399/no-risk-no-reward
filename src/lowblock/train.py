"""Training the graph for one leave-one-season-out fold.

The graph is trained on the other four seasons' tiles (every frame of every attack, each owned by one tile) and never opens
the held-out season. The matches whose file-name hash is 0 mod 10 are held back for validation: early stopping, and the
calibration (one scale and one shift per output on the logit, fitted by log-loss). Half the training windows are mirrored
left-right. Before and after training a self-test checks that the graph is causal and has no clock: later frames never move
earlier outputs, the same frames slid along the window give the same outputs, and frames beyond the look-back move nothing.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from lowblock import model
from lowblock.config import DEFAULT, GRAPH, GRAPH_TRAINING

TARGETS = ("lost", "shot", "axg", "cshot", "cxg")


def is_validation(file_name, cfg=DEFAULT):
    """A match is a validation match when the hash of its window file's name is 0 mod 10."""
    return int(hashlib.sha1(file_name.encode()).hexdigest(), 16) % cfg.heads.val_hash_mod == 0


def match_files(folder, seasons):
    """The window files of the given seasons (file names are <group>_<season>_<match>.npz), in name order."""
    return sorted(p for p in Path(folder).glob("*.npz") if p.name.split("_")[1] in seasons)


def load_tiles(files, labels_dir, T, cfg=GRAPH):
    """All tiles of the files, their first T frames (frame 0 = the tile's anchor), with their labels.
    Outputs that hold one value per window (counter shot, counter xG) are repeated over the loss frames."""
    o = {k: [] for k in ("N", "BZ", "gk", "kin", "vctx", "vpop", "mid") + TARGETS}
    for i, p in enumerate(files):
        z, y = np.load(p), np.load(Path(labels_dir) / p.name)
        assert np.array_equal(z["attempt_id"], y["attempt_id"]), f"{p.name}: tiles and labels do not line up"
        n = len(z["attempt_id"])
        o["N"].append(z["N"][:, :T]), o["BZ"].append(z["BZ"][:, :T]), o["gk"].append(z["gk"]), o["kin"].append(z["kin"][:, :T])
        o["vctx"].append(y["vctx"][:, :T]), o["vpop"].append(y["vpop"]), o["mid"].append(np.full(n, i, np.int32))
        o["lost"].append(y["y_lost"]), o["shot"].append(y["y_shot"]), o["axg"].append(y["axg"])
        o["cshot"].append(np.repeat(y["cshot"][:, None], cfg.loss_frames, 1)), o["cxg"].append(np.repeat(y["cxg"][:, None], cfg.loss_frames, 1))
    o = {k: np.concatenate(v) for k, v in o.items()}
    o["val"] = np.array([is_validation(f.name) for f in files])[o["mid"]]
    o["files"] = [f.name for f in files]
    return o


def batch(Dt, ix, dev):
    """Tensors of the windows ix: N, BZ, gk, kin, valid (frames that may be read), targets and the frames the loss reads."""
    g = lambda k, dt=torch.float32: torch.from_numpy(Dt[k][ix]).to(dev, dt)      # noqa: E731
    N, BZ, kin = g("N"), g("BZ"), g("kin", torch.int64)
    gk = torch.from_numpy(Dt["gk"][ix]).to(dev)
    valid = torch.from_numpy(Dt["vctx"][ix]).to(dev)
    y = {k: g(k) for k in TARGETS}
    return N, BZ, gk, kin, valid, y, torch.from_numpy(Dt["vpop"][ix]).to(dev)


def run(net, Dt, idx, dev, bs, amp):
    """Logits [n, loss_frames, 5] and per output (loss sum, count), with no mirror and no dropout."""
    net.eval()
    out, tot = [], np.zeros((model.OUTPUTS, 2))
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            ix = np.sort(idx[i:i + bs])
            N, BZ, gk, kin, valid, y, m = batch(Dt, ix, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                z = net(N, BZ, gk, kin, valid)
            for h, (s, c) in enumerate(model.losses(z, y, m)):
                tot[h] += [float(s), float(c)]
            out.append((ix, z.float().cpu().numpy()))
    order = np.concatenate([a for a, _ in out])
    Z = np.concatenate([b for _, b in out])
    return order, Z, tot


def platt(z, t, m, tcfg=GRAPH_TRAINING):
    """Scale and shift on the logit by log-loss (soft targets allowed); z, t, m flat arrays, m = the frames that count.
    With too few frames: no calibration. A scale at or below 0 (no better than chance): the plain rate."""
    z, t = torch.tensor(z[m], dtype=torch.float64), torch.tensor(t[m], dtype=torch.float64)
    if len(z) < tcfg.platt_min_rows:
        return 1.0, 0.0
    a, b = torch.ones(1, dtype=torch.float64, requires_grad=True), torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=tcfg.platt_lr, max_iter=tcfg.platt_max_iter)

    def f():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * z + b, t)
        loss.backward()
        return loss
    opt.step(f)
    a, b = float(a.detach()), float(b.detach())
    if a <= 0:
        r = float(t.mean().clamp(1e-6, 1 - 1e-6))
        return 0.0, float(np.log(r / (1 - r)))
    return a, b


def selftest(net, Dt, dev):
    """Causality and no clock, on up to 8 windows with every frame marked readable:
    (1) the five latest frames changed: earlier outputs must not move; (2) the same frames slid 7 frames along the window:
    the same outputs; (3) frames older than frame 20's look-back scrambled and marked unreadable: frames 0-20 must not move."""
    net.eval()
    ix = np.arange(min(8, len(Dt["N"])))
    N, BZ, gk, kin, valid, _, _ = batch(Dt, ix, dev)
    T = valid.shape[1]
    valid = torch.ones_like(valid)
    N, BZ = torch.nan_to_num(N), torch.nan_to_num(BZ)
    with torch.no_grad():
        z0 = net(N, BZ, gk, kin, valid).float()
        N2 = N.clone()
        N2[:, :5] += 3.0
        z1 = net(N2, BZ, gk, kin, valid).float()
        s = 7                                                                # slide: frame j + s becomes frame j
        pad = lambda x: torch.cat([x[:, s:], x[:, :s]], 1)                   # noqa: E731
        v3 = pad(valid).clone()
        v3[:, T - s:] = False
        z3 = net(pad(N), pad(BZ), gk, pad(kin), v3).float()
        c = 20
        N4, v4 = N.clone(), valid.clone()
        N4[:, c + net.RF + 1:] = N4[:, c + net.RF + 1:].flip(0) + 5.0
        v4[:, c + net.RF + 1:] = False
        z4 = net(N4, BZ, gk, kin, v4).float()
    LF = net.cfg.loss_frames
    return {"later_frames_changed_earlier_outputs_moved_by": float((z1[:, 5:] - z0[:, 5:]).abs().max()),
            "later_frames_changed_their_own_outputs_moved_by": float((z1[:, :5] - z0[:, :5]).abs().max()),
            "slid_window_same_frames_outputs_differ_by": float((z3[:, :LF - s] - z0[:, s:]).abs().max()),
            "frames_beyond_the_look_back_removed_outputs_moved_by": float((z4[:, :c + 1] - z0[:, :c + 1]).abs().max()),
            "the_same_change_moved_later_frames_outputs_by": float((z4[:, c + 1:] - z0[:, c + 1:]).abs().max())}


def train_fold(held_out, tiles_dir, labels_dir, out_dir, device="cpu", files=None, tcfg=GRAPH_TRAINING, cfg=DEFAULT):
    """Train the graph on every season but `held_out` and write out_dir/graph.pt ({"state", "cal", "K", "amp"}),
    out_dir/graph.state.pt (the best state so far, rewritten during training) and out_dir/train.json. Returns the log.
    files: the tile files to train on (default: every file of the four training seasons)."""
    assert held_out in cfg.seasons.all
    seasons = tuple(s for s in cfg.seasons.all if s != held_out)
    torch.manual_seed(tcfg.seed)
    dev = torch.device(device)
    K = cfg.frames.lookback_per_layer
    T = GRAPH.loss_frames + 2 * (K - 1)                                      # every frame the loss reads has its whole look-back in the window
    t0 = time.time()
    files = match_files(tiles_dir, seasons) if files is None else files
    assert all(p.name.split("_")[1] in seasons for p in files), "a tile file of the held-out season"
    Dt = load_tiles(files, labels_dir, T)
    tr, va = np.where(~Dt["val"])[0], np.where(Dt["val"])[0]
    info = {"held_out": held_out, "seasons": seasons, "windows_train": int(len(tr)), "windows_val": int(len(va)),
            "frames_train": int(Dt["vpop"][tr].sum()), "frames_val": int(Dt["vpop"][va].sum()), "matches": len(Dt["files"]),
            "K_lookback_frames_per_layer": K, "frames_in": T, "settings": tcfg.__dict__, "load_s": round(time.time() - t0)}
    net = model.Net(K=K).to(dev)
    info["params"] = int(sum(p.numel() for p in net.parameters()))
    amp = tcfg.bf16
    try:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            N, BZ, gk, kin, valid, y, m = batch(Dt, tr[:4], dev)
            net(N, BZ, gk, kin, valid)
    except Exception as e:                                                   # bfloat16 not available on this device
        info["amp_note"] = f"bfloat16 autocast failed ({type(e).__name__}); trained in float32"
        amp = False
    info["amp"] = "bfloat16" if amp else "float32"
    info["selftest_before"] = selftest(net, Dt, dev)
    assert info["selftest_before"]["frames_beyond_the_look_back_removed_outputs_moved_by"] < tcfg.causal_tolerance, "the model can read its place in the window"
    print(json.dumps({k: v for k, v in info.items() if k != "settings"}), flush=True)
    steps = tcfg.max_epochs * int(len(tr) / tcfg.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg.lr, total_steps=max(steps, 1), pct_start=tcfg.warmup_share)
    best, hist, bad, step = None, [], 0, 0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(tcfg.seed)
    W = tcfg.head_weights
    for ep in range(tcfg.max_epochs):
        net.train()
        perm = rng.permutation(tr)
        run_l, te = np.zeros(model.OUTPUTS), time.time()
        for i in range(0, len(perm) - tcfg.batch + 1, tcfg.batch):
            ix = np.sort(perm[i:i + tcfg.batch])
            N, BZ, gk, kin, valid, y, m = batch(Dt, ix, dev)
            flip = torch.rand(len(ix), device=dev) < tcfg.flip_share
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                z = net(N, BZ, gk, kin, valid, flip)
            L = model.losses(z, y, m)
            loss = sum(w * s / c.clamp_min(1) for w, (s, c) in zip(W, L))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tcfg.grad_clip)
            opt.step()
            if step < steps - 1:
                sched.step()
            step += 1
            run_l += [float(s.detach() / c.clamp_min(1)) for s, c in L]
            if (i // tcfg.batch) % 500 == 499:
                print(f"  pass {ep} step {i // tcfg.batch + 1}: {np.round(run_l / (i // tcfg.batch + 1), 4).tolist()} {time.time() - te:.0f} s", flush=True)
            if not torch.isfinite(loss):
                raise RuntimeError("loss is not finite")
        _, _, tot = run(net, Dt, va, dev, 2 * tcfg.batch, amp)
        vl = (tot[:, 0] / np.maximum(tot[:, 1], 1)).tolist()
        score = float(sum(w * v for w, v in zip(W, vl)))
        hist.append({"epoch": ep, "val_loss_by_head": [round(v, 5) for v in vl], "val_weighted": round(score, 5), "epoch_s": round(time.time() - te)})
        print(json.dumps(hist[-1]), flush=True)
        if best is None or score < best[0] - tcfg.min_delta:
            best, bad = (score, ep), 0
            torch.save(net.state_dict(), out_dir / "graph.state.pt")
        else:
            bad += 1
        if bad >= tcfg.patience or (time.time() - t0) / 60 > tcfg.max_minutes:
            break
    net.load_state_dict(torch.load(out_dir / "graph.state.pt", map_location=dev))
    order, Z, tot = run(net, Dt, va, dev, 2 * tcfg.batch, amp)
    assert np.array_equal(order, va)
    m = Dt["vpop"][va]
    ys = [Dt[k][va] for k in TARGETS]
    ms = [m, m, m & Dt["shot"][va], m & Dt["lost"][va], m & Dt["lost"][va] & Dt["cshot"][va]]
    cal = [platt(Z[..., h].ravel(), ys[h].astype(np.float64).ravel(), ms[h].ravel(), tcfg) for h in range(model.OUTPUTS)]
    info.update({"history": hist, "best_epoch": best[1], "calibration_scale_shift": [[round(x, 4) for x in c] for c in cal],
                 "selftest_after": selftest(net, Dt, dev), "val_frames_by_head": [int(x.sum()) for x in ms],
                 "val_rate_by_head": [round(float(ys[h][ms[h]].mean()), 5) for h in range(model.OUTPUTS)],
                 "train_rate_lost_shot": [round(float(Dt[k][tr][Dt["vpop"][tr]].mean()), 5) for k in ("lost", "shot")],
                 "minutes": round((time.time() - t0) / 60, 1)})
    torch.save({"state": net.state_dict(), "cal": cal, "K": K, "amp": info["amp"]}, out_dir / "graph.pt")
    (out_dir / "train.json").write_text(json.dumps(info, indent=1, default=str))
    return info
