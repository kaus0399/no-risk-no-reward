"""The graph network.

Each frame is a graph of 23 nodes (node 0 the ball, 1-11 the attacking slots, 12-22 the defending slots) with an edge
between every pair. Three edge-aware attention layers mix the nodes of one frame. A readout (the ball's node, the man
on the ball, the pooled attackers, the pooled defenders and a ball-in-flight flag) turns the frame into 128 numbers. Two
causal temporal attention layers, each looking back at most K frames, mix the frames. A small head gives five logits a frame:
  0 the ball lost within 5 s, 1 a shot of ours in the rest of the attack, 2 that shot's xG (given a shot),
  3 a counter shot within 20 s (given the ball lost), 4 that counter shot's xG.

Window order: index 0 is the latest frame (the strike or the decision frame), index j is 0.2 j s earlier. Everything derived
from positions (goal distance and angle, the block's line, the man on the ball, the edges) is computed after any left-right
mirror. The input scales below are constants: nothing is fitted to data; the graphs are trained and read with them.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lowblock.config import DEFAULT, GRAPH

NODES = DEFAULT.frames.nodes
TEAM = torch.tensor([0] + [1] * 11 + [2] * 11)            # 0 the ball, 1 an attacker, 2 a defender
NODE_F, EDGE_F, OUTPUTS = 18, 8, 5
# input scales (m, m/s, m/s2) and clamps
DEPTH_M, WIDTH_M, SPEED, ACC, EDGE_M, CLOSING = 50.0, 34.0, 10.0, 20.0, 30.0, 10.0
V_CLAMP, A_CLAMP, CLOSING_CLAMP = 40.0, 100.0, 40.0
BALL_Z_M, BALL_VZ, BALL_VZ_CLAMP, LINE_M = 5.0, 10.0, 30.0, 20.0
ABSENT = 1e3                                              # a stand-in distance for an absent player
MASKED = -1e4                                             # attention logit of a node or frame that may not be read


def featurize(N, BZ, gk, kin, flip=None, cfg=GRAPH):
    """Node and edge features of every frame.

    N [B, T, 23, 6]: depth from the goal attacked, lateral position, their causal velocities and accelerations (NaN = absent);
    BZ [B, T, 2]: ball height and vertical speed; gk [B, 22]: which player slots hold a goalkeeper; kin [B, T]: how many
    earlier frames exist (2 = velocity and acceleration both real); flip [B] (optional): mirror these windows left-right.
    Returns node [B, T, 23, 18], edge [B, T, 23, 23, 8], present [B, T, 23], carrier [B, T, 23] (one-hot on the man on the
    ball) and in_flight [B, T] (no attacker within the carrier radius of the ball).
    """
    N = N.clone()
    if flip is not None:                                  # mirror first: lateral position, velocity, acceleration
        s = torch.where(flip, -1.0, 1.0).to(N.dtype)[:, None, None]
        N[..., 1], N[..., 3], N[..., 5] = N[..., 1] * s, N[..., 3] * s, N[..., 5] * s
    pres = torch.isfinite(N[..., 0])
    N = torch.nan_to_num(N, nan=0.0)
    BZ = torch.nan_to_num(BZ, nan=0.0)
    d, y = N[..., 0], N[..., 1]
    v, a = N[..., 2:4].clamp(-V_CLAMP, V_CLAMP), N[..., 4:6].clamp(-A_CLAMP, A_CLAMP)
    dist = torch.hypot(d, y).clamp_min(1e-3)
    B, T = d.shape[:2]
    isgk = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=d.device), gk], 1)[:, None, :].expand(B, T, NODES)
    # the block's line: mean depth of the deepest outfield defenders present
    dd = d[:, :, 12:].masked_fill(~pres[:, :, 12:] | isgk[:, :, 12:], ABSENT)
    low = dd.topk(cfg.line_defenders, dim=-1, largest=False).values
    ok = (low < ABSENT - 1).to(d.dtype)
    line = (low * ok).sum(-1) / ok.sum(-1).clamp_min(1)
    # the man on the ball: the attacker nearest the ball, within the carrier radius
    da = torch.hypot(d[:, :, 1:12] - d[:, :, :1], y[:, :, 1:12] - y[:, :, :1]).masked_fill(~pres[:, :, 1:12], ABSENT)
    mn, idx = da.min(-1)
    has = (mn <= cfg.carrier_radius_m) & pres[:, :, 0]
    carrier = torch.zeros(B, T, NODES, device=d.device, dtype=d.dtype)
    carrier.scatter_(2, (idx + 1)[..., None], has[..., None].to(d.dtype))
    team = TEAM.to(d.device)
    one = torch.ones(B, T, NODES, device=d.device, dtype=d.dtype)
    ballz = torch.zeros(B, T, NODES, 2, device=d.device, dtype=d.dtype)
    ballz[:, :, 0] = torch.stack([BZ[..., 0] / BALL_Z_M, BZ[..., 1].clamp(-BALL_VZ_CLAMP, BALL_VZ_CLAMP) / BALL_VZ], -1)
    k1, k2 = (kin >= 1).to(d.dtype)[..., None] * one, (kin >= 2).to(d.dtype)[..., None] * one
    node = torch.stack([d / DEPTH_M, y / WIDTH_M, v[..., 0] / SPEED, v[..., 1] / SPEED, a[..., 0] / ACC, a[..., 1] / ACC,
                        dist / DEPTH_M, y / dist, d / dist, (d - line[..., None]) / LINE_M, (team == 0) * one, (team == 1) * one,
                        carrier, isgk.to(d.dtype), ballz[..., 0], ballz[..., 1], k1, k2], -1)
    node = node * pres[..., None]
    pos = N[..., :2]
    rel = pos[:, :, None, :, :] - pos[:, :, :, None, :]                  # [B, T, i, j, 2] = j minus i
    de = torch.hypot(rel[..., 0], rel[..., 1]).clamp_min(1e-3)
    relv = v[:, :, None, :, :] - v[:, :, :, None, :]
    closing = -(rel * relv).sum(-1) / de                                 # positive = the two are getting closer
    same = ((team[:, None] == team[None, :]) & (team[:, None] > 0)).to(d.dtype)
    balle = ((team[:, None] == 0) | (team[None, :] == 0)).to(d.dtype)
    edge = torch.stack([rel[..., 0] / EDGE_M, rel[..., 1] / EDGE_M, de / EDGE_M, closing.clamp(-CLOSING_CLAMP, CLOSING_CLAMP) / CLOSING,
                        rel[..., 1] / de, rel[..., 0] / de, same.expand(B, T, NODES, NODES), balle.expand(B, T, NODES, NODES)], -1)
    pair = (pres[:, :, :, None] & pres[:, :, None, :] & ~torch.eye(NODES, dtype=torch.bool, device=d.device)).to(d.dtype)
    edge = edge * pair[..., None]
    return node, edge, pres, carrier, ~has


class EdgeLayer(nn.Module):
    """Dense attention over the 23 nodes of a frame; each pair's edge embedding biases the attention and adds to the message."""

    def __init__(self, H, De, heads, drop):
        super().__init__()
        self.h, self.dh = heads, H // heads
        self.qkv = nn.Linear(H, 3 * H)
        self.eb = nn.Linear(De, heads)
        self.ev = nn.Linear(heads * De, H)
        self.out = nn.Linear(H, H)
        self.n1, self.n2 = nn.LayerNorm(H), nn.LayerNorm(H)
        self.ff = nn.Sequential(nn.Linear(H, 2 * H), nn.GELU(), nn.Linear(2 * H, H))
        self.drop = nn.Dropout(drop)

    def forward(self, x, e, pres):                        # x [G, 23, H], e [G, 23, 23, De], pres [G, 23]
        G = x.shape[0]
        q, k, v = self.qkv(x).view(G, NODES, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logit = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + self.eb(e).permute(0, 3, 1, 2)
        logit = logit.masked_fill(~pres[:, None, None, :], MASKED)
        a = logit.softmax(-1)                             # [G, heads, 23, 23]
        msg = (a @ v).transpose(1, 2).reshape(G, NODES, -1)
        em = torch.einsum("ghij,gijd->gihd", a, e).reshape(G, NODES, -1)
        x = self.n1(x + self.drop(self.out(msg) + self.ev(em)))
        return self.n2(x + self.drop(self.ff(x)))


class Pool(nn.Module):
    """Attention pooling of a set of nodes into one vector (absent nodes take no weight)."""

    def __init__(self, H):
        super().__init__()
        self.s = nn.Linear(H, 1)

    def forward(self, x, m):                              # x [G, n, H], m [G, n]
        w = self.s(x).squeeze(-1).masked_fill(~m, MASKED).softmax(-1)
        return (w[..., None] * x).sum(1)


class TemporalLayer(nn.Module):
    """Causal attention over frames with rotary positions, so only time differences reach the attention."""

    def __init__(self, Dm, heads, drop):
        super().__init__()
        self.h, self.dh = heads, Dm // heads
        self.qkv, self.out = nn.Linear(Dm, 3 * Dm), nn.Linear(Dm, Dm)
        self.n1, self.n2 = nn.LayerNorm(Dm), nn.LayerNorm(Dm)
        self.ff = nn.Sequential(nn.Linear(Dm, 2 * Dm), nn.GELU(), nn.Linear(2 * Dm, Dm))
        self.drop = nn.Dropout(drop)
        f = 1.0 / (10000 ** (torch.arange(0, self.dh, 2).float() / self.dh))
        self.register_buffer("freq", f, persistent=False)

    def rot(self, x):
        T = x.shape[-2]
        ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * self.freq[None, :]
        c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)

    def forward(self, x, allow):                          # x [B, T, D] in time order; allow [B, T, T] True = may attend
        B, T, Dm = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logit = (self.rot(q) @ self.rot(k).transpose(-1, -2)) / math.sqrt(self.dh)
        a = logit.masked_fill(~allow[:, None], MASKED).softmax(-1)
        x = x + self.drop(self.out((a @ v).transpose(1, 2).reshape(B, T, Dm)))
        return x + self.drop(self.ff(self.n2(x)))


class Net(nn.Module):
    """The graph. K: frames each temporal layer looks back; the two layers reach RF = 2 (K - 1) frames back."""

    def __init__(self, K=DEFAULT.frames.lookback_per_layer, cfg=GRAPH):
        super().__init__()
        self.cfg, self.K = cfg, K
        self.RF = 2 * (K - 1)                             # frames back that can reach an output through the two time layers
        self.T_in = cfg.loss_frames + self.RF             # so every frame the loss reads has its whole look-back inside the window
        H, De, Dm, heads, drop = cfg.hidden, cfg.edge_hidden, cfg.width, cfg.attention_heads, cfg.dropout
        self.nin = nn.Sequential(nn.Linear(NODE_F, H), nn.GELU(), nn.Linear(H, H))
        self.ein = nn.Sequential(nn.Linear(EDGE_F, De), nn.GELU(), nn.Linear(De, De))
        self.sp = nn.ModuleList([EdgeLayer(H, De, heads, drop) for _ in range(cfg.spatial_layers)])
        self.pa, self.pd = Pool(H), Pool(H)
        self.read = nn.Sequential(nn.Linear(4 * H + 1, Dm), nn.GELU())
        self.tm = nn.ModuleList([TemporalLayer(Dm, heads, drop) for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(Dm), nn.Linear(Dm, Dm), nn.GELU(), nn.Linear(Dm, OUTPUTS))

    def _spatial(self, node, edge, pres):
        """Every frame's nodes after the last spatial layer, [B * T, 23, H], and presence [B * T, 23]."""
        B, T = node.shape[:2]
        x = self.nin(node).reshape(B * T, NODES, -1)
        e = self.ein(edge).reshape(B * T, NODES, NODES, -1)
        p = pres.reshape(B * T, NODES)
        for layer in self.sp:
            x = layer(x, e, p)
        return x, p

    def _frames(self, N, BZ, gk, kin, flip=None):
        """Each frame's readout, [B, T, width], in window order."""
        node, edge, pres, carrier, flight = featurize(N, BZ, gk, kin, flip, self.cfg)
        B, T = node.shape[:2]
        x, p = self._spatial(node, edge, pres)
        car = (carrier.reshape(B * T, NODES, 1) * x).sum(1)                  # zero vector when the ball is in flight
        return self.read(torch.cat([x[:, 0], car, self.pa(x[:, 1:12], p[:, 1:12]), self.pd(x[:, 12:], p[:, 12:]),
                                    flight.reshape(B * T, 1).to(x.dtype)], -1)).reshape(B, T, -1)

    def _time(self, f, valid):
        """The two temporal layers over frames f [B, T, width] (window order); valid [B, T]: frames that may be read.
        Returns [B, T, width] in time order (the last index is the latest frame)."""
        f, vt = f.flip(1), valid.flip(1)
        T = f.shape[1]
        i = torch.arange(T, device=f.device)
        band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.K)       # [t, s]: s at or before t, within the look-back
        allow = (band[None] & vt[:, None, :]) | torch.eye(T, dtype=torch.bool, device=f.device)[None]
        for layer in self.tm:
            f = layer(f, allow)
        return f

    def forward(self, N, BZ, gk, kin, valid, flip=None):
        """valid [B, T]: frames that exist with the attacking team on the ball. Returns logits [B, loss_frames, 5], window order."""
        assert valid.shape[1] >= self.T_in, "window shorter than the look-back: the model could read its place in the window"
        f = self._time(self._frames(N, BZ, gk, kin, flip), valid)
        return self.head(f).flip(1)[:, :self.cfg.loss_frames]

    def latest(self, N, BZ, gk, kin, valid):
        """The latest frame's logits [B, 5] and its 128 numbers [B, width], from the RF + 1 frames that can reach it: the
        computation of forward()'s output at window index 0 (equal to it up to float rounding, about 1e-6)."""
        T = self.RF + 1
        f = self._time(self._frames(N[:, :T], BZ[:, :T], gk, kin[:, :T]), valid[:, :T])
        h = f[:, -1]
        return self.head(h), h

    def nodes(self, N, BZ, gk, kin):
        """Every node's embedding after the last spatial layer, [B, T, 23, H] (each frame on its own)."""
        node, edge, pres, _, _ = featurize(N, BZ, gk, kin, cfg=self.cfg)
        x, _ = self._spatial(node, edge, pres)
        return x.reshape(N.shape[0], N.shape[1], NODES, -1)


def losses(logit, y, mask):
    """logit [B, loss_frames, 5]; y: dict of [B, loss_frames] targets lost, shot, axg, cshot, cxg; mask [B, loss_frames]:
    the frames that count. Each output's loss counts only where it is defined. Returns per output (loss sum, count)."""
    bce = lambda z, t: F.binary_cross_entropy_with_logits(z.float(), t.float(), reduction="none")      # noqa: E731
    m = [mask, mask, mask & (y["shot"] > 0), mask & (y["lost"] > 0), mask & (y["lost"] > 0) & (y["cshot"] > 0)]
    t = [y["lost"], y["shot"], y["axg"], y["cshot"], y["cxg"]]
    return [((bce(logit[..., h], t[h]) * m[h]).sum(), m[h].sum()) for h in range(OUTPUTS)]


def load(path, device="cpu"):
    """A saved graph ({"K", "state", "cal", ...}), frozen, in eval mode, and its calibration [5, 2] (scale, shift per output)."""
    ck = torch.load(path, map_location=device)
    net = Net(K=ck["K"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net, np.asarray(ck["cal"], np.float64)
