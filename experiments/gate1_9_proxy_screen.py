"""Gate 1.9 Stage 1B: offline recall/mass screen of RoPE-respecting sub-linear discovery proxies.

For every real snapshot event (Stage 1A: LLaDA RULER4K 97, RULER32K 95, DG
GW-45K B = 64; canvas calls 1/2/5 of the first two canvases; 5 layers) the
exact FP32 tile log-masses ``logsumexp(s q k^T)`` are recomputed from the
stored Q/K, and each proxy's tile ranking is scored against them:

* ``A1`` Q-probe x full K (BF16 or FP8 e4m3 with per-channel scales), tile
  ``amax`` of the logit or exact probe-row ``lse``; probe rows by stride or local mean.
* ``A2`` sub-tile pooled keys (``S`` 16- or 8-token means per KV64 tile), ``amax`` or ``lse``.
* ``A3`` landmark real keys (``S`` per tile: strided, or the max-norm key of each sub-block).
* ``A4`` channel-compressed K (``r`` static top-energy channels per KV head; logit ``amax``).
* ``A5`` two stage: coarse proxy -> per-KV-group top-M pool -> exact log-masses on the pool ->
  exact selector restricted to the pool (pool-normalized probabilities).

Unit = query head (LLaDA, 32 rows) or (head, 128-row query tile) (DG). For a
proxy, row-level approximate tile log-masses ``a[h, i, t]`` are row-normalized
and maxed over the unit's (probe) rows: the proxy analogue of the Wave key
``max_i p[u, t, i]``. Metrics per event: top-B / top-2B tile recall against
the exact keys, top-4B candidate recall of the exact top-B, and retained exact
mass of the proxy-selected set relative to the exact selection at the same
budget (EM@B per unit for 1-stage proxies; per-layer exact budget R1 and EM@B
within the pool for A5). Reported overall and on needle tasks (niah / GW).
No text, token or prompt leaves ``private/``: the output is aggregate numbers.
"""
import argparse
import csv
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
DEV = os.environ.get("GATE19_DEVICE", "cuda")


# ----------------------------------------------------------------------------- snapshot loading

def events_from_file(path, model):
    """Yield (layer, canvas, call, m0, length, q, K [HK, L, D]) with delta-decoded keys (CPU tensors)."""
    import torch
    records = torch.load(path, map_location="cpu", weights_only=False)
    prefix = {}
    for rec in records:
        if rec.get("kind") != "snapshot":
            continue
        layer = rec["layer"]
        kt = rec["k_tail"]
        kn = rec["k_new"]
        if model == "dg":                                   # token-major [L', HK, D] -> head-major
            kt = kt.transpose(0, 1)
            kn = kn.transpose(0, 1) if kn is not None else None
        prev = prefix.get(layer)
        lo = rec["k_lo"]
        if kn is not None:
            base = prev[:, :lo] if prev is not None else kn[:, :0]
            prefix[layer] = torch.cat((base, kn), 1)
        m0 = rec["m0"]
        pre = prefix[layer][:, :64 * m0]
        assert pre.shape[1] == 64 * m0, (pre.shape, m0)
        k = torch.cat((pre, kt), 1)
        assert k.shape[1] == rec["length"]
        q = rec["q"]
        if model == "dg":
            q = q.transpose(0, 1)                           # [n, H, D] -> [H, n, D]
        yield dict(layer=layer, canvas=rec["canvas"], call=rec["call"], m0=m0, length=rec["length"], q=q, k=k)


# ----------------------------------------------------------------------------- exact quantities

class Event:
    """Exact per-(unit, tile, row) probabilities for one GLOBAL-layer snapshot (GPU, FP32)."""

    def __init__(self, ev, model, budget):
        import torch
        self.model = model
        q = ev["q"].to(DEV)                                  # [H, Rq, D]
        k = ev["k"].to(DEV)                                  # [HK, L, D]
        self.H, self.Rq, self.D = q.shape
        self.HK, self.L = k.shape[:2]
        self.G = self.H // self.HK
        self.scale = self.D ** -0.5 if model == "llada" else 1.0
        self.T = math.ceil(self.L / 64)
        self.m0 = ev["m0"]
        self.q, self.k = q, k
        self.rows_per_unit = 32 if model == "llada" else 128
        self.qb = math.ceil(self.Rq / self.rows_per_unit)
        self.U = self.H * self.qb
        self.B = budget(self.T, self.m0)
        logits = self.logits(q, k)                          # [H, Rq, T*64] fp32 (padded -inf)
        lm = logits.view(self.H, self.Rq, self.T, 64).logsumexp(-1)     # [H, Rq, T]
        self.row_lse = lm.logsumexp(-1)                     # [H, Rq]
        p = (lm - self.row_lse[..., None]).exp()            # [H, Rq, T]
        self.p_rows = p
        self.p = self.to_units(p)                           # [U, T, R] (padded rows zero)
        self.valid = self.to_units(torch.ones(self.H, self.Rq, 1, device=DEV)).squeeze(1) > 0   # [U, R]
        self.mand = self.p[:, self.m0:, :].sum(1)           # [U, R]
        self.key = self.p[:, :self.m0, :].amax(-1)          # [U, m0] exact Wave key
        del logits

    def logits(self, q, k):
        import torch
        kf = torch.nn.functional.pad(k.float(), (0, 0, 0, self.T * 64 - self.L))
        s = torch.einsum("gjrd,gld->gjrl", q.float().view(self.HK, self.G, -1, self.D), kf) * self.scale
        s = s.reshape(self.H, -1, self.T * 64)
        s[..., self.L:] = -math.inf
        return s

    def to_units(self, x):
        """[H, Rq, T] -> [U, T, R] with zero-padded rows (DG query tiles)."""
        import torch
        h, rq, t = x.shape
        r = self.rows_per_unit
        pad = self.qb * r - rq
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        return x.view(h, self.qb, r, t).permute(0, 1, 3, 2).reshape(h * self.qb, t, r)

    def unit_of_rows(self, rows):
        """Map probe row indices (within a head) to their unit query tile."""
        return [i // self.rows_per_unit for i in rows]

    # ---- selections (keep masks over optional tiles [U, m0])
    def topb(self, score, b):
        import torch
        keep = torch.zeros_like(score, dtype=torch.bool)
        b = min(b, self.m0)
        if b > 0:
            keep.scatter_(1, score.topk(b, dim=1).indices, True)
        return keep

    def retained(self, keep):
        """Mean retained exact mass over valid (unit, row), and the worst row."""
        ret = self.mand + (self.p[:, :self.m0, :] * keep[..., None]).sum(1)
        v = ret[self.valid]
        return float(v.mean()), float(v.min())

    def r1(self, p_opt, mand, valid, total, cap, order=None):
        """Per-layer exact-budget residual-mass selection over [U, M] candidate columns.

        ``p_opt`` [U, M, R] (probabilities used for ranking), ``mand`` [U, R]. Returns keep [U, M].
        """
        import torch
        U, M, R = p_opt.shape
        cap = min(cap, M)
        keep = torch.zeros((U, M), dtype=torch.bool, device=p_opt.device)
        if total <= 0 or cap <= 0:
            return keep
        key = p_opt.amax(-1) if order is None else order
        idx = key.topk(cap, dim=1).indices                       # [U, cap] Wave rank
        pk = p_opt.gather(1, idx[..., None].expand(-1, -1, R))
        before = pk.cumsum(1) - pk
        res = (1 - mand[:, None, :] - before).masked_fill(~valid[:, None, :], -math.inf).amax(-1)   # [U, cap]
        rank = torch.arange(cap, device=p_opt.device, dtype=torch.float32)
        res = res - rank[None, :] * 1e-7                        # strict monotone per unit (prefix closed)
        total = min(total, U * cap)
        pick = res.flatten().topk(total).indices
        chosen = torch.zeros(U * cap, dtype=torch.bool, device=p_opt.device)
        chosen[pick] = True
        keep.scatter_(1, idx, chosen.view(U, cap))
        return keep


# ----------------------------------------------------------------------------- proxies

def probe_rows(ev, n_probe, how):
    """Per-head probe query rows [H, P, D] and the unit index of each probe row."""
    import torch
    r = ev.rows_per_unit
    per_unit = max(1, n_probe)
    qs, units = [], []
    for qt in range(ev.qb):
        lo, hi = qt * r, min((qt + 1) * r, ev.Rq)
        n = hi - lo
        if how == "full" or per_unit >= n:
            qs.append(ev.q[:, lo:hi])
            units += [qt] * n
            continue
        if how == "stride":
            step = n / per_unit
            idx = [lo + int(step * j + step / 2) for j in range(per_unit)]
            qs.append(ev.q[:, idx])
        else:                                                # local mean of contiguous row groups
            g = n // per_unit
            qs.append(ev.q[:, lo:lo + g * per_unit].float().view(ev.H, per_unit, g, ev.D).mean(2).to(ev.q.dtype))
        units += [qt] * per_unit
    return torch.cat(qs, 1), torch.tensor(units, device=DEV)


def mand_norm(ev, qp):
    """Exact log-mass of each probe query row on the mandatory (current-block) keys [H, P]."""
    km = ev.k[:, 64 * ev.m0:]
    return grouped_dot(ev, qp, km).logsumexp(-1)


def unit_score(ev, approx, units, norm_rows=None):
    """approx [H, P, T] row-level approximate tile log-mass -> unit keys [U, m0] (max normalized row).

    ``norm_rows`` [H, P]: subtract this per-row normalizer (e.g. the exact mandatory-tile log-mass, as the
    coarse kernel does) instead of the proxy's own logsumexp over tiles.
    """
    import torch
    if norm_rows is None:
        norm = approx - approx.logsumexp(-1, keepdim=True)
    else:
        norm = approx - norm_rows[..., None]
    norm = norm[..., :ev.m0]
    out = torch.full((ev.H, ev.qb, ev.m0), -math.inf, device=DEV)
    for qt in range(ev.qb):
        sel = units == qt
        if sel.any():
            out[:, qt] = norm[:, sel].amax(1)
    return out.reshape(ev.U, ev.m0)


def tile_reduce(x, ev, per_tile, mode, count=None):
    """x [H, P, T*per_tile] approximate logits -> [H, P, T] via amax or lse (+ log token count)."""
    import torch
    x = x.view(x.shape[0], x.shape[1], ev.T, per_tile)
    if mode == "amax":
        return x.amax(-1)
    if count is not None:
        x = x + torch.log(count).view(ev.T, per_tile)[None, None]
    return x.logsumexp(-1)


def kpad(ev, k=None):
    import torch
    k = ev.k if k is None else k
    return torch.nn.functional.pad(k, (0, 0, 0, ev.T * 64 - ev.L))


def grouped_dot(ev, qp, keys):
    """qp [H, P, D], keys [HK, N, D] -> [H, P, N] FP32 logits (GQA)."""
    import torch
    out = torch.einsum("gjpd,gnd->gjpn", qp.float().view(ev.HK, ev.G, qp.shape[1], ev.D), keys.float())
    return out.reshape(ev.H, qp.shape[1], keys.shape[1]) * ev.scale


def proxy_a1(ev, n_probe, how, mode, fp8, norm=None):
    import torch
    qp, units = probe_rows(ev, n_probe, how)
    nr = mand_norm(ev, qp) if norm == "mand" else None
    k = kpad(ev)
    if fp8:
        amax = k.float().abs().amax(1, keepdim=True).clamp_min(1e-6)      # per (KV head, channel)
        s = amax / 448.
        k = ((k.float() / s).to(torch.float8_e4m3fn).float() * s)
    s_ = grouped_dot(ev, qp, k)
    s_[..., ev.L:] = -math.inf
    return unit_score(ev, tile_reduce(s_, ev, 64, mode), units, nr)


def tile_landmarks(ev, S, how):
    """[HK, T*S, D] summary keys and per-summary token counts [T*S]."""
    import torch
    k = kpad(ev).float()
    hk, _, d = k.shape
    sub = 64 // S
    kk = k.view(hk, ev.T, S, sub, d)
    tok = torch.arange(ev.T * 64, device=DEV).view(ev.T, S, sub) < ev.L
    cnt = tok.sum(-1).clamp_min(1).float()                                 # [T, S]
    if how == "mean":
        lm = (kk * tok[None, ..., None]).sum(3) / cnt[None, ..., None]
    elif how == "stride":
        lm = kk[:, :, :, 0]
    else:                                                                  # max-norm real key per sub-block
        norms = kk.norm(dim=-1).masked_fill(~tok[None], -1.)
        idx = norms.argmax(-1)                                             # [HK, T, S]
        lm = kk.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, d)).squeeze(3)
    return lm.reshape(hk, ev.T * S, d).to(torch.bfloat16), cnt.reshape(-1)


def proxy_landmark(ev, S, how, mode, n_probe, probe_how, norm=None):
    import torch
    lm, cnt = tile_landmarks(ev, S, how)
    qp, units = probe_rows(ev, n_probe, probe_how)
    nr = mand_norm(ev, qp) if norm == "mand" else None
    s_ = grouped_dot(ev, qp, lm)                                           # [H, P, T*S]
    empty = (cnt.view(ev.T, S) == 0) | (torch.arange(ev.T * 64, device=DEV).view(ev.T, S, -1)[..., 0] >= ev.L)
    s_ = s_.masked_fill(empty.reshape(-1)[None, None], -math.inf)
    count = cnt if how == "mean" else torch.full_like(cnt, 64. / S)
    return unit_score(ev, tile_reduce(s_, ev, S, mode, count), units, nr)


def proxy_a4(ev, r, mode, n_probe, probe_how, norm=None):
    import torch
    k = kpad(ev).float()
    energy = (k[:, :ev.L] ** 2).mean(1)                                    # [HK, D] static per prompt
    ch = energy.topk(r, dim=1).indices                                     # [HK, r]
    kc = k.gather(2, ch[:, None, :].expand(-1, k.shape[1], -1))
    qp, units = probe_rows(ev, n_probe, probe_how)
    qg = qp.float().view(ev.HK, ev.G, qp.shape[1], ev.D)
    qc = qg.gather(3, ch[:, None, None, :].expand(-1, ev.G, qp.shape[1], -1))
    s_ = torch.einsum("gjpc,gnc->gjpn", qc, kc).reshape(ev.H, qp.shape[1], -1) * ev.scale
    s_[..., ev.L:] = -math.inf
    return unit_score(ev, tile_reduce(s_, ev, 64, mode), units, mand_norm(ev, qp) if norm == "mand" else None)


# ----------------------------------------------------------------------------- metrics

def recall(sel, ref):
    """Mean over units of |sel & ref| / |ref|."""
    inter = (sel & ref).sum(1).float()
    n = ref.sum(1).float().clamp_min(1)
    return float((inter / n).mean())


def evaluate_proxy(ev, score, cap_mult=2.0):
    B = ev.B
    ref_b, ref_2b = ev.topb(ev.key, B), ev.topb(ev.key, 2 * B)
    sel_b, sel_2b, sel_4b = ev.topb(score, B), ev.topb(score, 2 * B), ev.topb(score, 4 * B)
    exact_mass, _ = ev.retained(ref_b)
    mass, worst = ev.retained(sel_b)
    return dict(recall_b=recall(sel_b, ref_b), recall_2b=recall(sel_2b, ref_2b), pool4b_recall=recall(sel_4b, ref_b),
                mass=mass, mass_exact=exact_mass, mass_ratio=mass / max(exact_mass, 1e-12), worst=worst)


def evaluate_pool(ev, score, mult, floor=32, cap_mult=2.0):
    """A5: per-KV-group top-M pool by the coarse unit keys, exact masses on the pool, R1 and EM@B in pool."""
    import torch
    B, m0 = ev.B, ev.m0
    M = min(m0, max(floor, math.ceil(mult * B)))
    per_group = ev.U // ev.HK
    g = score.view(ev.HK, per_group, m0).amax(1)                             # [HK, m0]
    pool = g.topk(M, dim=1).indices                                           # [HK, M]
    member = torch.zeros((ev.HK, m0), dtype=torch.bool, device=DEV).scatter_(1, pool, True)
    member_u = member.repeat_interleave(per_group, 0)                         # [U, m0]
    cap = min(m0, max(3, math.ceil(cap_mult * B)))
    total = ev.U * B
    # exact full-context selections
    full_r1 = ev.r1(ev.p[:, :m0], ev.mand, ev.valid, total, cap)
    full_em = ev.topb(ev.key, B)
    # pool-normalized probabilities (the runtime only sees pool + mandatory tiles)
    idx_u = pool.repeat_interleave(per_group, 0)                              # [U, M]
    p_pool = ev.p[:, :m0].gather(1, idx_u[..., None].expand(-1, -1, ev.p.shape[-1]))
    z = p_pool.sum(1) + ev.mand
    z = z.clamp_min(1e-30)
    keep_c = ev.r1(p_pool / z[:, None], ev.mand / z, ev.valid, total, cap)
    pool_r1 = torch.zeros((ev.U, m0), dtype=torch.bool, device=DEV).scatter_(1, idx_u, keep_c)
    key_pool = torch.full_like(ev.key, -1.).scatter_(1, idx_u, ev.key.gather(1, idx_u))
    pool_em = ev.topb(key_pool, B)
    m_full_r1, w_full_r1 = ev.retained(full_r1)
    m_pool_r1, w_pool_r1 = ev.retained(pool_r1)
    m_full_em, _ = ev.retained(full_em)
    m_pool_em, _ = ev.retained(pool_em)
    pool_mass = float((ev.p[:, :m0] * member_u[..., None]).sum(1)[ev.valid].mean())
    opt_mass = float(ev.p[:, :m0].sum(1)[ev.valid].mean())
    return dict(M=M, pool_frac=M / m0, r1_recall=recall(pool_r1, full_r1), r1_pool_coverage=recall(member_u, full_r1),
                em_pool_coverage=recall(member_u, full_em), mass_r1=m_pool_r1, mass_r1_full=m_full_r1,
                mass_ratio_r1=m_pool_r1 / max(m_full_r1, 1e-12), worst_r1=w_pool_r1, worst_r1_full=w_full_r1,
                mass_em=m_pool_em, mass_em_full=m_full_em, mass_ratio_em=m_pool_em / max(m_full_em, 1e-12),
                pool_mass_share=pool_mass / max(opt_mass, 1e-12))


PROXIES_LLADA = {
    "A1_qp4_stride_amax_bf16": ("a1", dict(n_probe=4, how="stride", mode="amax", fp8=False)),
    "A1_qp8_stride_amax_bf16": ("a1", dict(n_probe=8, how="stride", mode="amax", fp8=False)),
    "A1_qp8_stride_amax_fp8": ("a1", dict(n_probe=8, how="stride", mode="amax", fp8=True)),
    "A1_qp8_mean_amax_fp8": ("a1", dict(n_probe=8, how="mean", mode="amax", fp8=True)),
    "A1_qp8_stride_lse_bf16": ("a1", dict(n_probe=8, how="stride", mode="lse", fp8=False)),
    "A1_full_amax_fp8": ("a1", dict(n_probe=0, how="full", mode="amax", fp8=True)),
    "A2_s4_mean_lse": ("lm", dict(S=4, how="mean", mode="lse", n_probe=0, probe_how="full")),
    "A2_s8_mean_lse": ("lm", dict(S=8, how="mean", mode="lse", n_probe=0, probe_how="full")),
    "A2_s8_mean_amax": ("lm", dict(S=8, how="mean", mode="amax", n_probe=0, probe_how="full")),
    "A2_s8_mean_lse_qp8": ("lm", dict(S=8, how="mean", mode="lse", n_probe=8, probe_how="stride")),
    "A3_s4_maxnorm_lse": ("lm", dict(S=4, how="maxnorm", mode="lse", n_probe=0, probe_how="full")),
    "A3_s8_maxnorm_lse": ("lm", dict(S=8, how="maxnorm", mode="lse", n_probe=0, probe_how="full")),
    "A3_s8_maxnorm_amax": ("lm", dict(S=8, how="maxnorm", mode="amax", n_probe=0, probe_how="full")),
    "A3_s8_stride_lse": ("lm", dict(S=8, how="stride", mode="lse", n_probe=0, probe_how="full")),
    "A4_r32_amax": ("a4", dict(r=32, mode="amax", n_probe=0, probe_how="full")),
    "A4_r64_amax": ("a4", dict(r=64, mode="amax", n_probe=0, probe_how="full")),
}
PROXIES_LLADA_PASS2 = {
    "A1_qp8_stride_amax_fp8_mandnorm": ("a1", dict(n_probe=8, how="stride", mode="amax", fp8=True, norm="mand")),
    "A1_qp4_stride_amax_fp8_mandnorm": ("a1", dict(n_probe=4, how="stride", mode="amax", fp8=True, norm="mand")),
    "A1_full_amax_fp8_mandnorm": ("a1", dict(n_probe=0, how="full", mode="amax", fp8=True, norm="mand")),
    "A4_r64_amax_mandnorm": ("a4", dict(r=64, mode="amax", n_probe=0, probe_how="full", norm="mand")),
    "A3_s16_stride_lse": ("lm", dict(S=16, how="stride", mode="lse", n_probe=0, probe_how="full")),
    "A3_s32_stride_lse": ("lm", dict(S=32, how="stride", mode="lse", n_probe=0, probe_how="full")),
    "A3_s16_stride_amax_mandnorm": ("lm", dict(S=16, how="stride", mode="amax", n_probe=0, probe_how="full",
                                              norm="mand")),
}
PROXIES_DG_PASS2 = {
    "A1_qp64_stride_amax_fp8_mandnorm": ("a1", dict(n_probe=64, how="stride", mode="amax", fp8=True, norm="mand")),
    "A1_qp128_stride_amax_fp8_mandnorm": ("a1", dict(n_probe=128, how="stride", mode="amax", fp8=True,
                                                     norm="mand")),
    "A2_s8_mean_lse_mandnorm": ("lm", dict(S=8, how="mean", mode="lse", n_probe=0, probe_how="full", norm="mand")),
    "A2_s16_mean_lse": ("lm", dict(S=16, how="mean", mode="lse", n_probe=0, probe_how="full")),
    "A3_s16_stride_lse": ("lm", dict(S=16, how="stride", mode="lse", n_probe=0, probe_how="full")),
}
PROXIES_DG = {
    "A1_qp32_stride_amax_bf16": ("a1", dict(n_probe=32, how="stride", mode="amax", fp8=False)),
    "A1_qp64_stride_amax_bf16": ("a1", dict(n_probe=64, how="stride", mode="amax", fp8=False)),
    "A1_qp64_stride_amax_fp8": ("a1", dict(n_probe=64, how="stride", mode="amax", fp8=True)),
    "A1_qp32_mean_amax_fp8": ("a1", dict(n_probe=32, how="mean", mode="amax", fp8=True)),
    "A1_qp64_stride_lse_bf16": ("a1", dict(n_probe=64, how="stride", mode="lse", fp8=False)),
    "A2_s4_mean_lse": ("lm", dict(S=4, how="mean", mode="lse", n_probe=0, probe_how="full")),
    "A2_s8_mean_lse": ("lm", dict(S=8, how="mean", mode="lse", n_probe=0, probe_how="full")),
    "A2_s8_mean_lse_qp32": ("lm", dict(S=8, how="mean", mode="lse", n_probe=32, probe_how="stride")),
    "A2_s8_mean_amax": ("lm", dict(S=8, how="mean", mode="amax", n_probe=0, probe_how="full")),
    "A3_s4_maxnorm_lse": ("lm", dict(S=4, how="maxnorm", mode="lse", n_probe=0, probe_how="full")),
    "A3_s8_maxnorm_lse": ("lm", dict(S=8, how="maxnorm", mode="lse", n_probe=0, probe_how="full")),
    "A3_s8_maxnorm_lse_qp32": ("lm", dict(S=8, how="maxnorm", mode="lse", n_probe=32, probe_how="stride")),
    "A3_s8_stride_lse": ("lm", dict(S=8, how="stride", mode="lse", n_probe=0, probe_how="full")),
    "A4_r64_amax": ("a4", dict(r=64, mode="amax", n_probe=32, probe_how="stride")),
    "A4_r128_amax": ("a4", dict(r=128, mode="amax", n_probe=32, probe_how="stride")),
}
POOL_COARSE_PASS2 = tuple(PROXIES_LLADA_PASS2) + tuple(PROXIES_DG_PASS2) + (
    "A1_qp8_stride_amax_fp8", "A4_r64_amax", "A1_qp64_stride_amax_fp8", "A2_s8_mean_lse")
POOL_COARSE = ("A1_qp8_stride_amax_fp8", "A2_s8_mean_lse", "A3_s8_maxnorm_lse", "A3_s4_maxnorm_lse", "A4_r32_amax",
               "A1_qp64_stride_amax_fp8", "A2_s8_mean_lse_qp32", "A3_s8_maxnorm_lse_qp32", "A4_r64_amax")


def run_proxy(ev, kind, kw):
    if kind == "a1":
        return proxy_a1(ev, **kw)
    if kind == "lm":
        return proxy_landmark(ev, **kw)
    return proxy_a4(ev, **kw)


def panels(stage1):
    from experiments.gate1_bvsa_selectors import prefix_budget
    return {
        "llada_ruler4k_97": dict(model="llada", leaf=stage1 / "snap_llada_ruler4k_97/wave_frozen_2_rc2-full",
                                 budget=lambda t, m0: prefix_budget(t, t - m0, 0.9805), audit="audit.jsonl"),
        "llada_ruler32k_95": dict(model="llada", leaf=stage1 / "snap_llada_ruler32k_95/wave_frozen_2_rc2-full",
                                  budget=lambda t, m0: prefix_budget(t, t - m0, 0.95), audit="audit.jsonl"),
        "dg_gw45k_64": dict(model="dg", leaf=stage1 / "snap_dg_gw45k_64/wave_frozen_2_rc2-full",
                            budget=lambda t, m0: min(64, m0), audit=None),
    }


def task_of(panel, leaf, index_file):
    if panel.startswith("dg"):
        return "graphwalks"
    rows = [json.loads(x) for x in (leaf / "audit.jsonl").read_text().splitlines()]
    return rows


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage1", type=Path)
    parser.add_argument("--panels", nargs="+", default=["llada_ruler4k_97", "llada_ruler32k_95", "dg_gw45k_64"])
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--pass2", action="store_true", help="second pass: normalization / density variants, x8 pools")
    args = parser.parse_args()
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    out_rows, pool_rows = [], []
    started = time.time()
    for panel in args.panels:
        spec = panels(args.stage1)[panel]
        leaf = spec["leaf"]
        files = sorted((leaf / "private").glob("masks_*.pt"))
        if spec["model"] == "llada":
            tasks = [json.loads(x)["task"] for x in (leaf / "audit.jsonl").read_text().splitlines()]
        else:
            tasks = ["graphwalks"] * len(files)
        proxies = PROXIES_LLADA if spec["model"] == "llada" else PROXIES_DG
        if args.pass2:
            base = proxies
            proxies = dict(PROXIES_LLADA_PASS2 if spec["model"] == "llada" else PROXIES_DG_PASS2)
            for name in POOL_COARSE_PASS2:
                if name in base:
                    proxies[name] = base[name]
        n_ev = 0
        for fi, path in enumerate(files):
            if spec["model"] == "llada":
                index = int(path.stem.split("_")[1])
                task = tasks[index]
            else:
                task = "graphwalks"
            needle = task.startswith("niah") or task == "graphwalks"
            for raw in events_from_file(path, spec["model"]):
                if args.max_events and n_ev >= args.max_events:
                    break
                ev = Event(raw, spec["model"], spec["budget"])
                if ev.m0 < 2 or ev.B < 1:
                    continue
                n_ev += 1
                meta = dict(panel=panel, file=path.name, task=task, needle=needle, layer=raw["layer"],
                            canvas=raw["canvas"], call=raw["call"], T=ev.T, m0=ev.m0, B=ev.B, U=ev.U)
                scores = {}
                for name, (kind, kw) in proxies.items():
                    s = run_proxy(ev, kind, kw)
                    scores[name] = s
                    out_rows.append(dict(meta, proxy=name, **evaluate_proxy(ev, s)))
                # exact control (pool = exact keys) and exact R1 vs EM@B at the same budget
                scores["exact"] = ev.key
                coarse = POOL_COARSE_PASS2 if args.pass2 else POOL_COARSE
                for name in list(coarse) + ["exact"]:
                    if name not in scores:
                        continue
                    for mult in ((4, 8) if args.pass2 else (2, 4)):
                        pool_rows.append(dict(meta, coarse=name, mult=mult, **evaluate_pool(ev, scores[name], mult)))
                del ev
        print(panel, "events", n_ev, "s", round(time.time() - started), flush=True)
    out = args.stage1 / "pass2" if args.pass2 else args.stage1
    out.mkdir(exist_ok=True)
    for name, rows in (("proxy_recall_events.csv", out_rows), ("proxy_pool_events.csv", pool_rows)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    summarize(out, out_rows, pool_rows)


def summarize(out, rows, pool_rows):
    """Aggregate per (panel, proxy[, mult]) overall and needle-only (means over events)."""
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for scope in ("all", "needle") if r["needle"] else ("all",):
            key = (r["panel"], r["proxy"], scope)
            for m in ("recall_b", "recall_2b", "pool4b_recall", "mass", "mass_exact", "mass_ratio", "worst"):
                agg[key][m].append(float(r[m]))
    lines = []
    for (panel, proxy, scope), d in sorted(agg.items()):
        lines.append(dict(panel=panel, proxy=proxy, stage="1-stage", mult="", scope=scope, events=len(d["mass"]),
                          **{m: sum(v) / len(v) for m, v in d.items()},
                          mass_ratio_of_means=sum(d["mass"]) / max(sum(d["mass_exact"]), 1e-12)))
    pagg = defaultdict(lambda: defaultdict(list))
    for r in pool_rows:
        for scope in ("all", "needle") if r["needle"] else ("all",):
            key = (r["panel"], r["coarse"], r["mult"], scope)
            for m in ("M", "pool_frac", "r1_recall", "r1_pool_coverage", "em_pool_coverage", "mass_r1", "mass_r1_full",
                      "mass_ratio_r1", "worst_r1", "worst_r1_full", "mass_em", "mass_em_full", "mass_ratio_em",
                      "pool_mass_share"):
                pagg[key][m].append(float(r[m]))
    plines = []
    for (panel, coarse, mult, scope), d in sorted(pagg.items()):
        plines.append(dict(panel=panel, proxy="A5:" + coarse, stage="2-stage", mult=mult, scope=scope,
                           events=len(d["M"]), **{m: sum(v) / len(v) for m, v in d.items()},
                           mass_ratio_r1_of_means=sum(d["mass_r1"]) / max(sum(d["mass_r1_full"]), 1e-12),
                           mass_ratio_em_of_means=sum(d["mass_em"]) / max(sum(d["mass_em_full"]), 1e-12)))
    for name, data in (("proxy_recall.csv", lines), ("proxy_pool_recall.csv", plines)):
        keys = []
        for d in data:
            for k in d:
                if k not in keys:
                    keys.append(k)
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    print("summary rows", len(lines), len(plines), flush=True)


if __name__ == "__main__":
    main()
