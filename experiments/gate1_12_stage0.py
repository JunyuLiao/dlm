"""Gate 1.12 Stage 0: real-tensor forensic diagnostic of FP8 discovery precision and L2-MR allocation (exposed
development cohorts only; no raw text, prompts or token ids leave mode-0700 ``private/`` directories).

``capture-llada <ruler32k|ruler4k|humaneval> <target> <out>`` / ``capture-dg <graphwalks45k|humaneval> <point> <out>``
    Runs the Gate 1.11B frozen arm ``f1:2:fl=q:bos=1:disc=afp8:dm=lse`` (deterministic; its trajectories are the
    published Gate 1.11B ones) through the Gate 1.12 workers on a few exposed items (LLaDA RULER: 5 items over
    diverse tasks; HumanEval: the first 5; DG GraphWalks: the first 3; DG HumanEval: the first 5) and, at selected
    refresh events (LLaDA layers 0/4/9/14/19, DG GLOBAL layers 5/11/17/23/29), stores the GLOBAL-layer query and the
    keys (delta-coded per layer: newly committed prefix + current-canvas region) into ``<out>/snapshots/private``.
    Values are never stored (the audit depends only on Q and K). Snapshots are deleted after Stage 0; their SHA-256
    hashes are kept in the Stage 0 receipt.
``analyze <label=snapshot_dir> ... --out <dir>``
    On the H100 (lease), per snapshot event: exact per-tile log masses (FP32 accumulation of the BF16 Q/K, ``lse``
    and ``amax``) and the FP8 discovery variants
      ``fp8_cur``          frozen Gate 1.11 all-row FP8 WGMMA kernel (first-build channel scales incl. BOS);
      ``fp8_cur_fp32acc``  the same e4m3 inputs accumulated in FP32 (torch reference);
      ``fp8_t0``           ``fp8_cur`` with tile 0 replaced by its exact BF16 value (isolates tile 0);
      ``fp8_nobos_t0``     BOS-excluded channel scales + exact BF16 tile 0 (Gate 1.12 ``*_t0`` WGMMA kernel);
      ``fp8_pertile``      per-(KV head, tile) scalar e4m3 key scales, per-row e4m3 query, FP32 accumulation
                           (torch emulation; compare with ``fp8_cur_fp32acc``);
    and the allocators ``r1_fl0`` (Gate 1.9 R1), ``f1_flq`` (Gate 1.11 floored R1), ``fm_fl0`` (pure marginal),
    ``l2_unit`` / ``l2_rowmax`` / ``l2_rowmean`` (L2-MR, no floor, cap 2B) and the diagnostics ``lp*_unit``,
    ``lp*_rowmax`` (p = 1.5, 3) and ``kl_rowmax``, run on exact-``lse``, FP8-``lse`` and FP8-``amax`` discovery at the
    panel budgets, all scored against the exact attention probabilities (BOS-subtracted). Writes
    ``fp8_audit.json`` and ``allocator_audit.json`` (aggregates only), plus a discovery latency bench of the
    ``*_t0`` kernels vs the frozen kernels.
``decide --out <dir>``
    Applies the pre-registered Stage 0 rules (``FP8_RULE``, ``L2_RULE`` below) and writes ``stage0_decision.json``.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

LLADA_LAYERS = (0, 4, 9, 14, 19)
DG_LAYERS = (5, 11, 17, 23, 29)
RULER32K_PICK = (("niah_multikey_3", 1), ("niah_single_3", 1), ("cwe", 1), ("vt", 1), ("qa_1", 1))
RULER4K_PICK = (("niah_multikey_3", 1), ("niah_multikey_2", 1), ("cwe", 1), ("vt", 1), ("qa_1", 1))
# (canvases, refresh event indices within a canvas: 0 = call 1, 1 = call 5) per capture panel
SNAP = {"ruler32k": ((1, 2, 3), (0, 1, 2)), "ruler4k": ((1, 2, 3, 4, 5), (0, 1)),
        "humaneval": ((1, 4, 8, 12, 16, 20, 24, 28), (0, 1)),
        "dg_graphwalks45k": ((1, 2, 4, 8, 16), (1, 5)), "dg_humaneval": ((1, 2, 3, 4, 6, 8), (1, 5))}
LIMIT = {"humaneval": 5, "dg_graphwalks45k": 3, "dg_humaneval": 5}
# audit budgets per snapshot set: LLaDA skip targets (prefix budget, as the runner) / DG GW fixed tile budgets
BUDGETS = {"llada_ruler32k": {"32k90": ("skip", 0.90), "32k95": ("skip", 0.95), "32k97": ("skip", 0.97)},
           "llada_ruler4k": {"4k95": ("skip", 0.95892), "4k97": ("skip", 0.9805)},
           "llada_humaneval": {"he35": ("skip", 0.35), "he50": ("skip", 0.50)},
           "dg_graphwalks45k": {"gw256": ("tiles", 256), "gw64": ("tiles", 64)},
           "dg_humaneval": {"dghe50": ("skip", 0.50)}}
SELECTORS = {"r1_fl0": dict(mode="r1"), "f1_flq": dict(mode="r1", floor="q"), "fm_fl0": dict(mode="marginal"),
             "l2_unit": dict(mode="l2_unit"), "l2_rowmax": dict(mode="l2_rowmax"),
             "l2_rowmean": dict(mode="l2_rowmean"), "lp1.5_unit": dict(mode="lp_unit", power=1.5),
             "lp3_unit": dict(mode="lp_unit", power=3.0), "lp1.5_rowmax": dict(mode="lp_rowmax", power=1.5),
             "lp3_rowmax": dict(mode="lp_rowmax", power=3.0), "kl_rowmax": dict(mode="kl")}
FP8_VARIANTS = ("fp8_cur", "fp8_cur_fp32acc", "fp8_t0", "fp8_nobos_t0", "fp8_pertile")
ALLOC_DISCOVERY = ("exact_lse", "fp8_lse", "fp8_amax")
L2_FORMS = ("l2_unit", "l2_rowmax", "l2_rowmean")

FP8_RULE = dict(
    text="Adopt a discovery refinement only if, on the default lse estimator pooled per model, it cuts the "
         "optional-tile log-mass RMSE vs exact BF16 by >= 20% on BOTH models OR raises top-B IoU by >= 0.02 and "
         "retained exact mass by > 0 on BOTH models, AND its measured discovery latency is <= 1.05x the frozen "
         "Gate 1.11 kernel on every benched state. fp8_nobos_t0 is compared with fp8_cur (both Hopper WGMMA); "
         "fp8_pertile (FP32-accumulated emulation) with fp8_cur_fp32acc and would need a new kernel. Prefer "
         "fp8_nobos_t0 when both qualify; otherwise keep the frozen e4fdf1e8 kernel unchanged.",
    rmse_cut=0.20, iou_gain=0.02, latency_ratio=1.05)
L2_RULE = dict(
    text="Stage 2 screens the top-2 L2-MR forms. Default pair {l2_unit, l2_rowmax}; l2_rowmean replaces the worse "
         "of the two only if Stage 0 strongly favors it: its score is lower than that member's by >= 5%. Score of "
         "a form = geometric mean over (panel budget) cells of E2(form) / min_forms E2, E2 = mean per event of "
         "sum_u R_u^2 (R_u = max_i exact omitted mass), on FP8-lse discovery (the production discovery). "
         "Amendment (before any Stage 0 result): a form must also meet the Stage 1 selector bound (<= 1.05x "
         "select_floored_r1 on every benched state) to enter Stage 2.",
    strong=0.05)


# ----------------------------------------------------------------------------- capture

def _private(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


class _Snapper:
    """Mixin: buffers snapshot records per request and writes them to ``directory`` (``snap_<req>.pt``)."""
    directory = None
    instances = []

    def _snap_init(self):
        self.snap_records, self.snap_req, self.snap_canvas, self.snap_lo, self.snap_ev = [], 0, 0, {}, {}
        _Snapper.instances.append(self)

    def snap_flush(self):
        import torch
        if self.snap_records:
            torch.save(self.snap_records, Path(self.directory) / f"snap_{self.snap_req:03d}.pt")
            self.snap_records = []

    def snap_reset(self):
        self.snap_flush()
        self.snap_req += 1
        self.snap_canvas, self.snap_lo, self.snap_ev = 0, {}, {}


def pick(rows, plan):
    chosen = []
    for task, n in plan:
        chosen += [r for r in rows if r["task"] == task][:n]
    return chosen


def capture_llada(args):
    from experiments import gate1_12_common as g12
    from experiments import gate1_12_llada_runner as r12
    from experiments import gate1_12_policy as p12
    canvases, events = SNAP[args.panel]
    snapdir = _private(args.output / "snapshots" / "private")

    class SnapPolicy112(_Snapper, p12.Policy112):
        directory = snapdir

        def __init__(self, *a, **kw):
            self._snap_init()
            super().__init__(*a, **kw)

        def reset_request(self):
            super().reset_request()
            self.snap_reset()

        def new_canvas(self):
            super().new_canvas()
            self.snap_canvas += 1
            self.snap_ev = {}

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            e = self.snap_ev.get(layer, 0)
            self.snap_ev[layer] = e + 1
            if instrument and layer in LLADA_LAYERS and self.snap_canvas in canvases and e in events:
                m0 = mandatory.start
                lo = self.snap_lo.get(layer, 0)
                self.snap_records.append(dict(
                    kind="snapshot", model="llada", layer=layer, canvas=self.snap_canvas, event=e, call=1 + 4 * e,
                    length=length, m0=m0, budget=budget, scale=float(scale), q=q.detach().to("cpu", copy=True),
                    k_lo=lo, k_new=k[:, lo:64 * m0].detach().to("cpu", copy=True) if lo < 64 * m0 else None,
                    k_tail=k[:, 64 * m0:length].detach().to("cpu", copy=True),
                    k_prefix_sum=float(k[:, :64 * m0].float().sum())))
                self.snap_lo[layer] = max(lo, 64 * m0)
            return super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)

    r12.POLICY_CLASS = SnapPolicy112

    def rows_hook(r8):
        if args.panel == "humaneval":
            return
        original = r8.ruler_rows
        plan = RULER32K_PICK if args.panel == "ruler32k" else RULER4K_PICK

        def subset(panel):
            rows, gold, capacity, input_sha, expected = original(panel)
            assert len(rows) == expected
            chosen = pick(rows, plan)
            assert len(chosen) == len(plan)
            return chosen, gold, capacity, input_sha, len(chosen)
        r8.ruler_rows = subset
    ns = argparse.Namespace(panel=args.panel, target=args.target, output=args.output / "driver", arms=[g12.DRIVER_ARM],
                            mode="screen", limit=LIMIT.get(args.panel, 0), record_masks=0,
                            stop_hours=g12.WORKER_CUTOFF_HOURS)
    r12.run(ns, rows_hook)
    for inst in _Snapper.instances:
        inst.snap_flush()
    _write_capture_receipt(args, snapdir, "llada_" + args.panel)


def capture_dg(args):
    from experiments import gate1_12_common as g12
    from experiments import gate1_12_dg_runner as r12dg
    from experiments import gate1_12_policy as p12
    key = "dg_" + args.panel
    canvases, calls = SNAP[key]
    snapdir = _private(args.output / "snapshots" / "private")

    class SnapPolicy112DG(_Snapper, p12.Policy112DG):
        directory = snapdir

        def __init__(self, *a, **kw):
            self._snap_init()
            super().__init__(*a, **kw)

        def reset_request(self):
            super().reset_request()
            self.snap_reset()

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            if call == 1:                                   # per-layer canvas counter (every canvas starts at call 1)
                self.snap_ev[layer] = self.snap_ev.get(layer, 0) + 1
            canvas = self.snap_ev.get(layer, 0)
            if instrument and layer in DG_LAYERS and canvas in canvases and call in calls:
                cache, table = self.paged(discover)
                ps = cache.shape[2]
                used = (length + ps - 1) // ps
                keys = cache[table[:used].long(), :, :, :512].transpose(0, 1).flatten(1, 2)[:, :length]
                m0 = mandatory.start
                lo = self.snap_lo.get(layer, 0)
                self.snap_records.append(dict(
                    kind="snapshot", model="dg", layer=layer, canvas=canvas, call=call, length=length, m0=m0,
                    mandatory_stop=mandatory.stop, budget=budget, scale=1.,
                    q=q.detach().contiguous().to("cpu", copy=True), k_lo=lo,
                    k_new=keys[:, lo:64 * m0].contiguous().to("cpu", copy=True) if lo < 64 * m0 else None,
                    k_tail=keys[:, 64 * m0:length].contiguous().to("cpu", copy=True),
                    k_prefix_sum=float(keys[:, :64 * m0].float().sum())))
                self.snap_lo[layer] = max(lo, 64 * m0)
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)

    r12dg.POLICY_CLASS = SnapPolicy112DG
    sys.argv = [sys.argv[0], args.panel, str(args.target), str(args.output / "driver"), "--arms", g12.DRIVER_ARM,
                "--mode", "screen", "--limit", str(LIMIT[key])]
    r12dg.run()
    for inst in _Snapper.instances:
        inst.snap_flush()
    _write_capture_receipt(args, snapdir, key)


def _write_capture_receipt(args, snapdir, label):
    from experiments import gate1_12_common as g12
    files = sorted(Path(snapdir).glob("snap_*.pt"))
    receipt = dict(status="complete", label=label, panel=args.panel, target=args.target, driver_arm=g12.DRIVER_ARM,
                   files={f.name: dict(sha256=g12.sha(f), bytes=f.stat().st_size) for f in files},
                   snapshot_dir=str(Path(snapdir).relative_to(REPO)), contents="GLOBAL-layer Q and delta-coded K "
                   "(BF16) at selected refresh events; no values, prompts, token ids or generated text")
    (args.output / "capture_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(label, "snapshot files", len(files), flush=True)


# ----------------------------------------------------------------------------- analysis helpers

def tile_reduce(logits, length, mode):
    """``[..., L]`` natural-log logits -> ``[..., T]`` per-tile ``lse`` / ``amax`` (pad with -inf)."""
    import torch
    tiles = (length + 63) // 64
    x = torch.nn.functional.pad(logits[..., :length], (0, 64 * tiles - length), value=-math.inf)
    x = x.view(*logits.shape[:-1], tiles, 64)
    return x.amax(-1) if mode == "amax" else torch.logsumexp(x, -1)


def llada_exact(q, k, scale, length):
    """Exact (FP32) LLaDA tile values ``{mode: [16, T, 32]}`` and BOS logits ``[16, 32]``."""
    import torch
    group = q.shape[0] // k.shape[0]
    d = torch.einsum("hrd,hnd->hrn", q.float(), k[:, :length].float().repeat_interleave(group, 0)) * scale
    out = {m: tile_reduce(d, length, m).transpose(1, 2).contiguous() for m in ("lse", "amax")}
    return out, d[..., 0].contiguous()


def dg_units(v, heads, n):
    """``[H, n, T]`` -> unit layout ``[H * QB, T, 128]`` (rows past ``n`` are -inf)."""
    import torch
    qb = (n + 127) // 128
    tiles = v.shape[-1]
    out = torch.full((heads, qb * 128, tiles), -math.inf, device=v.device)
    out[:, :n] = v
    return out.view(heads, qb, 128, tiles).permute(0, 1, 3, 2).reshape(heads * qb, tiles, 128).contiguous()


def dg_exact(q, k, length):
    """Exact (FP32) DG tile values ``{mode: [U, T, 128]}`` and BOS logits ``[U, 128]`` (q ``[16, n, 512]``)."""
    import torch
    heads, n, _ = q.shape
    kv = k.shape[0]
    group = heads // kv
    vals = {m: [] for m in ("lse", "amax")}
    bos = []
    for g in range(kv):
        d = torch.einsum("hrd,nd->hrn", q[g * group:(g + 1) * group].float(), k[g, :length].float())
        for m in vals:
            vals[m].append(tile_reduce(d, length, m))
        bos.append(d[..., 0])
        del d
    out = {m: dg_units(torch.cat(v, 0), heads, n) for m, v in vals.items()}
    b = torch.full((heads, ((n + 127) // 128) * 128), -math.inf, device=q.device)
    b[:, :n] = torch.cat(bos, 0)
    return out, b.view(-1, 128)


def pertile_optional(q, k, scale, m0, mode, group):
    """FP32-accumulated emulation of per-(KV head, tile) scalar e4m3 key scales + per-row e4m3 query
    -> natural-log optional tile values ``[H, R, m0]``."""
    import torch
    kv, _, dim = k.shape
    kt = k[:, :64 * m0].float().view(kv, m0, 64, dim)
    st = kt.abs().amax((2, 3), keepdim=True).clamp_min(1e-30) / 448.
    k8 = (kt / st).clamp(-448., 448.).to(torch.float8_e4m3fn).float() * st
    qf = q.float()
    sq = qf.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.
    q8 = (qf / sq).clamp(-448., 448.).to(torch.float8_e4m3fn).float() * sq
    out = []
    for g in range(kv):
        d = torch.einsum("hrd,tnd->hrtn", q8[g * group:(g + 1) * group], k8[g]) * scale
        out.append(d.amax(-1) if mode == "amax" else torch.logsumexp(d, -1))
    return torch.cat(out, 0)


class FixedFP8Keys:
    """``k10.FP8Keys`` (real ``_fp8_commit`` kernel) with preset first-build channel scales."""

    def __new__(cls, kv, capacity, dim, device, chan):
        from experiments import gate1_10_kernels as k10

        class _Fixed(k10.FP8Keys):
            def scales(self, k, upto, table=None):
                pass
        obj = _Fixed(kv, capacity, dim, device)
        obj.chan.copy_(chan)
        return obj


def paged_cache(k):
    """Contiguous ``[KV, L, 512]`` keys -> a paged ``[P, KV, 16, 1024]`` BF16 cache and identity table."""
    import torch
    kv, length, dim = k.shape
    pages = (length + 15) // 16
    cache = torch.zeros((pages, kv, 16, 1024), dtype=torch.bfloat16, device=k.device)
    flat = torch.zeros((kv, pages * 16, dim), dtype=torch.bfloat16, device=k.device)
    flat[:, :length] = k
    cache[..., :dim] = flat.view(kv, pages, 16, dim).permute(1, 0, 2, 3)
    return cache, torch.arange(pages, dtype=torch.int32, device=k.device)


def scores_all(lm, mand_cols, cap, bos_logit):
    """Every selector's ``(ids [U, cap], priorities [U, cap])`` from shared intermediates (same values as
    ``gate1_12_kernels.l2mr_scores_reference`` per mode; asserted by the tests)."""
    import torch
    from experiments import gate1_12_kernels as k12
    units, width, rows = lm.shape
    p, mand, live, key = k12.unit_probabilities(lm, mand_cols, bos_logit=bos_logit)
    order = key.contiguous().view(torch.int32).to(torch.int64) << 32
    order = order | torch.arange(width - 1, -1, -1, device=lm.device)
    order[:, mand_cols.start:mand_cols.stop] = -1
    ids = order.topk(cap, dim=1).indices
    pk = p.gather(1, ids[..., None].expand(-1, -1, rows))
    res = 1 - mand[:, None, :] - (pk.cumsum(1) - pk)
    liv = live.expand(-1, 1, -1)
    unit_res = res.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
    kv = key.gather(1, ids).double()
    g2 = pk * (2 * res - pk)
    rr = res.clamp_min(0)
    out = {}
    for name, sel in SELECTORS.items():
        mode = sel["mode"]
        if mode == "r1":
            out[name] = unit_res.float()
            continue
        if mode == "marginal":
            out[name] = kv.float()
            continue
        if mode == "l2_unit":
            s = kv * unit_res
        elif mode == "lp_unit":
            s = kv * unit_res ** (sel["power"] - 1)
        elif mode == "l2_rowmax":
            s = g2.masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
        elif mode == "l2_rowmean":
            s = (g2.masked_fill(~liv, 0).sum(-1) / liv.sum(-1).clamp_min(1)).clamp_min(0)
        elif mode == "lp_rowmax":
            pw = sel["power"]
            s = (rr ** pw - (rr - pk).clamp_min(0) ** pw).masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
        else:
            s = (torch.log(1 - (res - pk) + 1e-3) - torch.log(1 - res + 1e-3)).masked_fill(~liv, -math.inf)
            s = s.amax(-1).clamp_min(0)
        out[name] = torch.cummin(torch.nan_to_num(s, nan=0.), dim=1).values.float()
    return ids, out


def keep_metrics(keep, P, mand, live, m0, cap):
    """Allocation quality of ``keep [U, T]`` against the exact (BOS-subtracted) probabilities ``P [U, W, R]``."""
    import torch
    opt = keep[:, :m0]
    lv = live[:, 0]                                                          # [U, R]
    retained = mand + (P[:, :m0] * opt[..., None].double()).sum(1)
    omitted = (1 - retained).clamp_min(0).masked_fill(~lv, 0)
    R = omitted.amax(-1)                                                     # [U]
    ku = opt.sum(1).double()
    key = P[:, :m0].amax(-1)                                                 # [U, m0]
    top1v, top1 = key.max(1)
    needle = top1v >= 0.10
    hit = opt.gather(1, top1[:, None])[:, 0]
    opt_mass = (1 - mand).clamp_min(0).masked_fill(~lv, 0).amax(-1)
    diffuse = (opt_mass >= 0.10) & (top1v < 0.02)
    dead = opt_mass < 0.01
    tot = float(ku.sum()) or 1.
    nl = int(lv.sum()) or 1
    return dict(E2=float((R ** 2).sum()), Rmax=float(R.max()), Rmean=float(R.mean()),
                omitted_row_mean=float(omitted.sum()) / nl, retained_row_mean=float(retained.masked_fill(~lv, 0).sum()) / nl,
                needles=int(needle.sum()), needle_hits=int((hit & needle).sum()),
                units=int(keep.shape[0]), units_le1=int((ku <= 1).sum()), units_zero=int((ku == 0).sum()),
                cap_hits=int((ku >= cap).sum()) if cap else 0, diffuse_tiles=float(ku[diffuse].sum()),
                dead_tiles=float(ku[dead].sum()), tiles=tot, diffuse_units=int(diffuse.sum()), dead_units=int(dead.sum()))


def topb_iou(lm_a, lm_b, mand_cols, m0, budget, bos_logit):
    """Mean per-unit IoU of the top-``budget`` optional tiles by the unit key ``max_i p`` (live units)."""
    import torch
    from experiments import gate1_12_kernels as k12
    b = max(1, min(int(budget), m0))
    ka = k12.unit_probabilities(lm_a, mand_cols, bos_logit=bos_logit)[3][:, :m0]
    kb = k12.unit_probabilities(lm_b, mand_cols, bos_logit=bos_logit)[3][:, :m0]
    ia = torch.zeros_like(ka, dtype=torch.bool).scatter_(1, ka.topk(b, 1).indices, True)
    ib = torch.zeros_like(kb, dtype=torch.bool).scatter_(1, kb.topk(b, 1).indices, True)
    inter = (ia & ib).sum(1).double()
    union = (ia | ib).sum(1).double().clamp_min(1)
    return float((inter / union).mean())


def event_budgets(label, rec, tiles, mandatory):
    from experiments.gate1_bvsa_selectors import prefix_budget
    out = {}
    for name, (kind, value) in BUDGETS[label].items():
        if kind == "skip":
            out[name] = prefix_budget(tiles, mandatory, value)
        else:
            out[name] = min(int(value), tiles - mandatory)
    return out


# ----------------------------------------------------------------------------- analysis

class Acc:
    """Running aggregates: sums of metric dicts per key."""

    def __init__(self):
        self.d = {}

    def add(self, key, metrics):
        slot = self.d.setdefault(key, dict(events=0))
        slot["events"] += 1
        for k, v in metrics.items():
            slot[k] = slot.get(k, 0.) + v

    def table(self):
        out = {}
        for key, s in self.d.items():
            n = s["events"]
            row = dict(events=n)
            for k, v in s.items():
                if k in ("events",):
                    continue
                if k in ("needles", "needle_hits", "units", "units_le1", "units_zero", "cap_hits", "diffuse_tiles",
                         "dead_tiles", "tiles", "diffuse_units", "dead_units", "sq_sum", "count"):
                    row[k] = v
                else:
                    row[k] = v / n
            if "needles" in s:
                row["needle_recall"] = s["needle_hits"] / s["needles"] if s["needles"] else None
                row["pct_units_le1"] = s["units_le1"] / s["units"]
                row["pct_units_zero"] = s["units_zero"] / s["units"]
                row["cap_hit_rate"] = s["cap_hits"] / s["units"]
                row["diffuse_share"] = s["diffuse_tiles"] / s["tiles"] if s["tiles"] else 0.
                row["dead_share"] = s["dead_tiles"] / s["tiles"] if s["tiles"] else 0.
            if "sq_sum" in s:
                row["rmse"] = math.sqrt(s["sq_sum"] / s["count"]) if s["count"] else None
            out["|".join(map(str, key))] = row
        return out


def production_view(model, lm, mand, tiles, bos):
    """The selector input exactly as production builds it: LLaDA keeps ``[U, T, 32]`` and applies the in-kernel
    bos_subtract (uncapped ``p_bos``); DG appends the bos phantom column (``k9.bos_phantom``, ``p_bos`` capped at
    tile 0's estimated mass) counted as mandatory. Returns ``(log masses, mandatory columns, bos_logit arg)``."""
    from experiments import gate1_9_kernels as k9
    if model == "llada":
        return lm, mand, bos
    return k9.bos_phantom(lm, bos), range(mand.start, tiles + 1), None


def analyze_event(label, rec, K, state, fp8, alloc, dev):
    """One snapshot event: FP8 variants (``fp8`` Acc) and allocators (``alloc`` Acc)."""
    import torch
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_12_kernels as k12
    model = rec["model"]
    length, m0 = rec["length"], rec["m0"]
    tiles = (length + 63) // 64
    if m0 < 2:
        return False
    q = rec["q"].to(dev)
    mand = range(m0, tiles)
    layer = rec["layer"]
    if layer not in state:                                  # first-build channel scales of this request-layer
        state[layer] = dict(cur=(K[:, :64 * m0].float().abs().amax(1) / 448.).clamp_min(1e-8),
                            nobos=(K[:, 1:64 * m0].float().abs().amax(1) / 448.).clamp_min(1e-8))
    var = {}
    if model == "llada":
        scale = rec["scale"]
        ex, bos = llada_exact(q, K, scale, length)
        group = q.shape[0] // K.shape[0]
        f8 = FixedFP8Keys(K.shape[0], length + 64, 128, dev, state[layer]["cur"]).extend(K, 64 * m0)
        f8n = FixedFP8Keys(K.shape[0], length + 64, 128, dev, state[layer]["nobos"]).extend(K, 64 * m0)
        for md in ("lse", "amax"):
            cur = k11.llada_fp8_allrow_discovery(q, K, f8.buf, f8.chan, scale, m0, length, mode=md).clone()
            var[("fp8_cur", md)] = cur
            var[("fp8_cur_fp32acc", md)] = k11.llada_allrow_reference(q, K, f8.buf, f8.chan, scale, m0, length,
                                                                      mode=md)
            t0 = cur.clone()
            t0[:, 0] = ex[md][:, 0]
            var[("fp8_t0", md)] = t0
            var[("fp8_nobos_t0", md)] = k12.llada_fp8_allrow_discovery_t0(q, K, f8n.buf, f8n.chan, scale, m0, length,
                                                                          mode=md).clone()
            pt = ex[md].clone()
            pt[:, :m0] = pertile_optional(q, K, scale, m0, md, group).transpose(1, 2)
            var[("fp8_pertile", md)] = pt
        del f8, f8n
    else:
        heads, n, _ = q.shape
        ex, bos = dg_exact(q, K, length)
        cache, table = paged_cache(K)
        f8 = FixedFP8Keys(K.shape[0], length + 64, 512, dev, state[layer]["cur"]).extend(cache, 64 * m0, table)
        f8n = FixedFP8Keys(K.shape[0], length + 64, 512, dev, state[layer]["nobos"]).extend(cache, 64 * m0, table)
        units = ex["lse"].shape[0]
        out = torch.empty((units, tiles, 128), device=dev)
        for md in ("lse", "amax"):
            k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=out, mode=md)
            var[("fp8_cur", md)] = out.clone()
            var[("fp8_cur_fp32acc", md)] = k11.dg_allrow_reference(q, cache, table, f8.buf, f8.chan, m0, length,
                                                                   mode=md)
            t0 = out.clone()
            t0[:, 0] = ex[md][:, 0]
            var[("fp8_t0", md)] = t0
            k12.dg_fp8_allrow_discovery_t0(q, cache, table, f8n.buf, f8n.chan, m0, length, out=out, mode=md)
            var[("fp8_nobos_t0", md)] = out.clone()
            pt = ex[md].clone()
            pt[:, :m0] = dg_units(pertile_optional(q, K, 1., m0, md, heads // K.shape[0]), heads, n)[:, :m0]
            var[("fp8_pertile", md)] = pt
        del cache, table, f8, f8n, out
    budgets = event_budgets(label, rec, tiles, len(mand))
    view = lambda lm: production_view(model, lm, mand, tiles, bos)
    ex_lse, cols, bos_arg = view(ex["lse"])
    P, mand_p, live, _ = k12.unit_probabilities(ex_lse, cols, bos_logit=bos_arg)
    units = P.shape[0]
    lv = live[:, 0]
    nlive = max(int(lv.sum()), 1)
    p_ref = {}
    for md in ("lse", "amax"):
        e_view = view(ex[md])
        p_ref[md] = (e_view, k12.unit_probabilities(e_view[0], cols, bos_logit=bos_arg)[0][:, 0])

    def plan(B):
        quota = max(1, min(int(B), m0))
        return quota, min(m0, max(3, math.ceil(2 * B)))
    # ---- FP8 audit (variant vs exact of the same estimator; selection measured on the exact lse probabilities)
    for (name, md), v in var.items():
        ref = ex[md]
        a_, b_ = v[:, :m0], ref[:, :m0]
        ok = torch.isfinite(a_) & torch.isfinite(b_) & lv[:, None, :]
        diff = (a_ - b_)[ok].double()
        v_view = view(v)
        p0 = k12.unit_probabilities(v_view[0], cols, bos_logit=bos_arg)[0][:, 0]
        t0err = float((p0 - p_ref[md][1]).abs().masked_fill(~lv, 0).sum()) / nlive
        for bname, B in budgets.items():
            quota, cap = plan(B)
            m = dict(sq_sum=float((diff ** 2).sum()), count=int(diff.numel()),
                     iou=topb_iou(v_view[0], p_ref[md][0][0], cols, m0, B, bos_arg), tile0_abs_err=t0err)
            ids, val = scores_all(v_view[0], cols, cap, bos_arg)
            for sel in ("l2_unit", "f1_flq"):
                fl = (quota // 4) if sel == "f1_flq" else 0
                keep = k12.commit_reference(ids, val[sel], units, tiles, mand, units * quota, floor=min(fl, cap))
                km = keep_metrics(keep, P, mand_p, live, m0, cap)
                m[f"retained_{sel}"] = km["retained_row_mean"]
                m[f"E2_{sel}"] = km["E2"]
            fp8.add((label, bname, name, md), m)
    # ---- allocator audit
    disc = {"exact_lse": ex["lse"], "fp8_lse": var[("fp8_cur", "lse")], "fp8_amax": var[("fp8_cur", "amax")]}
    for dname, lm in disc.items():
        lm_view = view(lm)[0]
        for bname, B in budgets.items():
            quota, cap = plan(B)
            ids, vals = scores_all(lm_view, cols, cap, bos_arg)
            for sel, spec in SELECTORS.items():
                fl = (quota // 4) if spec.get("floor") == "q" else 0
                keep = k12.commit_reference(ids, vals[sel], units, tiles, mand, units * quota, floor=min(fl, cap))
                alloc.add((label, bname, dname, sel), keep_metrics(keep, P, mand_p, live, m0, cap))
    return True


def rebuild(rec, kbuf, dev):
    """Delta-coded keys -> full ``[KV, L, D]`` keys on ``dev`` (per-layer prefix buffer ``kbuf``)."""
    import torch
    layer, m0, length = rec["layer"], rec["m0"], rec["length"]
    if rec["k_new"] is not None:
        new = rec["k_new"].to(dev)
        lo = rec["k_lo"]
        hi = lo + new.shape[1]
        buf = kbuf.get(layer)
        if buf is None or buf.shape[1] < hi:
            grown = torch.empty((new.shape[0], hi, new.shape[2]), dtype=new.dtype, device=dev)
            if buf is not None:
                grown[:, :buf.shape[1]] = buf
            buf = kbuf[layer] = grown
        buf[:, lo:hi] = new
    buf = kbuf[layer]
    assert buf.shape[1] >= 64 * m0
    full = torch.cat((buf[:, :64 * m0], rec["k_tail"].to(dev)), 1).contiguous()
    got = float(full[:, :64 * m0].float().sum())
    want = rec.get("k_prefix_sum", got)
    exact_prefix = abs(got - want) <= 1e-3 * max(1., abs(want))
    return full, exact_prefix


def bench_t0(dev):
    """Graph-timed discovery latency of the ``*_t0`` kernels vs the frozen Gate 1.11 kernels (random tensors)."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_12_kernels as k12

    def timed(fn, reps=20, rounds=15):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        g.replay()
        torch.cuda.synchronize()
        out = []
        for _ in range(rounds):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) * 1e3 / reps)
        out.sort()
        return out[len(out) // 2]

    res = {}
    gen = torch.Generator(device=dev).manual_seed(3)
    for length, batch in ((33856, 1), (33856, 4), (33856, 8), (131072, 1), (131072, 4), (131072, 8)):
        q = torch.randn(16 * batch, 32, 128, device=dev, generator=gen).bfloat16()
        k = torch.randn(4 * batch, length, 128, device=dev, generator=gen).bfloat16()
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        f8 = k10.FP8Keys(4 * batch, length + 64, 128, dev).extend(k, 64 * m0)
        f8n = k12.FP8KeysNoBos(4 * batch, length + 64, 128, dev).extend(k, 64 * m0)
        o = torch.empty(16 * batch, tiles, 32, device=dev)
        for md in ("lse", "amax"):
            a = timed(lambda: k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, .088, m0, length, out=o, mode=md))
            b = timed(lambda: k12.llada_fp8_allrow_discovery_t0(q, k, f8n.buf, f8n.chan, .088, m0, length, out=o,
                                                                mode=md))
            res[f"llada_{length}_b{batch}_{md}"] = dict(cur_us=a, t0_us=b, ratio=b / a)
        del q, k, f8, f8n, o
    for length in (45056, 131072):
        kk = torch.randn(2, length, 512, device=dev, generator=gen).bfloat16() * .2
        cache, table = paged_cache(kk)
        q = (torch.randn(256, 16, 512, device=dev, generator=gen).bfloat16() * .2).transpose(0, 1)
        tiles = k10.tile_count(length)
        m0 = (length - 256) // 64
        f8 = k10.FP8Keys(2, length + 64, 512, dev).extend(cache, 64 * m0, table)
        f8n = k12.FP8KeysNoBos(2, length + 64, 512, dev).extend(cache, 64 * m0, table)
        o = torch.empty(32, tiles + 1, 128, device=dev)
        for md in ("lse", "amax"):
            a = timed(lambda: k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=o, mode=md))
            b = timed(lambda: k12.dg_fp8_allrow_discovery_t0(q, cache, table, f8n.buf, f8n.chan, m0, length, out=o,
                                                             mode=md))
            res[f"dg_{length}_{md}"] = dict(cur_us=a, t0_us=b, ratio=b / a)
        del kk, cache, table, q, f8, f8n, o
    return res


def analyze(args):
    from experiments import gate1_12_common as g12
    c = g12.configure()
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    dev = "cuda"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fp8, alloc = Acc(), Acc()
    inputs, started = {}, time.time()
    for item in args.inputs:
        label, path = item.split("=", 1)
        files = sorted(Path(path).glob("snap_*.pt"))
        inputs[label] = dict(dir=str(Path(path).resolve().relative_to(REPO)), files={f.name: g12.sha(f) for f in files})
        events = analyzed = prefix_mismatch = 0
        for f in files:
            c.checkpoint()
            recs = torch.load(f, weights_only=False)
            kbuf, state = {}, {}
            for rec in recs:
                K, exact_prefix = rebuild(rec, kbuf, dev)
                prefix_mismatch += not exact_prefix
                analyzed += bool(analyze_event(label, rec, K, state, fp8, alloc, dev))
                events += 1
                del K
            del recs, kbuf, state
            torch.cuda.empty_cache()
        inputs[label].update(events=events, analyzed=analyzed, prefix_checksum_mismatches=prefix_mismatch)
        print(label, "events", events, "s", round(time.time() - started), flush=True)
    latency = bench_t0(dev) if not args.skip_bench else None
    meta = dict(inputs=inputs, seconds=time.time() - started, device=torch.cuda.get_device_name(),
                torch=torch.__version__, budgets=BUDGETS, selectors=SELECTORS,
                kernel_sha256={p: g12.sha(REPO / p) for p in ("experiments/gate1_11_kernels.py",
                                                             "experiments/gate1_12_kernels.py",
                                                             "experiments/gate1_12_stage0.py")},
                exact="FP32 accumulation of the BF16 Q/K (TF32 off); BOS-subtracted exact probabilities")
    bad = [0]

    def finite(x):                                          # non-finite aggregates -> null (counted, never NaN)
        if isinstance(x, float) and not math.isfinite(x):
            bad[0] += 1
            return None
        if isinstance(x, dict):
            return {k: finite(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [finite(v) for v in x]
        return x
    fp8_doc = finite(dict(meta, variants=fp8.table(), latency=latency))
    alloc_doc = finite(dict(meta, table=alloc.table()))
    fp8_doc["nonfinite_values_nulled"] = alloc_doc["nonfinite_values_nulled"] = bad[0]
    (out / "fp8_audit.json").write_text(json.dumps(fp8_doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (out / "allocator_audit.json").write_text(json.dumps(alloc_doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print("wrote", out, flush=True)
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- decision

def _model_of(label):
    return "dg" if label.startswith("dg_") else "llada"


def decide(args):
    out = Path(args.out)
    fa = json.loads((out / "fp8_audit.json").read_text())
    aa = json.loads((out / "allocator_audit.json").read_text())
    # ---- FP8: pooled per model on the lse estimator
    pooled = {}
    for key, row in fa["variants"].items():
        label, bname, name, md = key.split("|")
        slot = pooled.setdefault((_model_of(label), name, md), dict(sq=0., n=0, iou=[], ret=[]))
        if row.get("sq_sum") is not None and row.get("count"):
            slot["sq"] += row["sq_sum"]
            slot["n"] += row["count"]
        if row.get("iou") is not None:
            slot["iou"].append(row["iou"])
        if row.get("retained_l2_unit") is not None:
            slot["ret"].append(row["retained_l2_unit"])
    summary = {}
    for (model, name, md), s in pooled.items():
        summary[f"{model}|{name}|{md}"] = dict(rmse=math.sqrt(s["sq"] / s["n"]) if s["n"] else None,
                                               iou=sum(s["iou"]) / len(s["iou"]) if s["iou"] else None,
                                               retained_l2_unit=sum(s["ret"]) / len(s["ret"]) if s["ret"] else None)

    def qualifies(cand, base, md="lse"):
        detail = {}
        ok_rmse = ok_iou = True
        for model in ("llada", "dg"):
            a, b = summary.get(f"{model}|{cand}|{md}"), summary.get(f"{model}|{base}|{md}")
            if a is None or b is None or None in (a["rmse"], b["rmse"], a["iou"], b["iou"], a["retained_l2_unit"],
                                                  b["retained_l2_unit"]) or not b["rmse"]:
                return False, dict(error=f"missing {model}")
            cut = 1 - a["rmse"] / b["rmse"]
            gain_iou = a["iou"] - b["iou"]
            gain_ret = a["retained_l2_unit"] - b["retained_l2_unit"]
            detail[model] = dict(rmse_cut=cut, iou_gain=gain_iou, retained_gain=gain_ret)
            ok_rmse &= cut >= FP8_RULE["rmse_cut"]
            ok_iou &= gain_iou >= FP8_RULE["iou_gain"] and gain_ret > 0
        return ok_rmse or ok_iou, detail
    lat = fa.get("latency") or {}
    lat_ok = bool(lat) and all(v["ratio"] <= FP8_RULE["latency_ratio"] for v in lat.values())
    t0_ok, t0_detail = qualifies("fp8_nobos_t0", "fp8_cur")
    pt_ok, pt_detail = qualifies("fp8_pertile", "fp8_cur_fp32acc")
    if t0_ok and lat_ok:
        fp8_choice = "afp8t0"
    elif pt_ok:
        fp8_choice = "pertile_needs_kernel"
    else:
        fp8_choice = "afp8"
    # ---- L2 forms: E2 ratio to the best form per (panel budget) cell on FP8-lse discovery
    cells = {}
    for key, row in aa["table"].items():
        label, bname, dname, sel = key.split("|")
        if dname == "fp8_lse" and sel in L2_FORMS and row.get("E2") is not None:
            cells.setdefault((label, bname), {})[sel] = row["E2"]
    score = {f: [] for f in L2_FORMS}
    for vals in cells.values():
        if set(vals) != set(L2_FORMS):
            continue
        best = min(vals.values())
        for f in L2_FORMS:
            score[f].append(math.log(max(vals[f], 1e-30) / max(best, 1e-30)) if best > 0 else 0.)
    gm = {f: math.exp(sum(v) / len(v)) if v else None for f, v in score.items()}
    # amendment (logged 09:06 UTC, before any Stage 0 result): a form may enter Stage 2 only if it meets the Stage 1
    # selector bound (select_l2mr <= 1.05x select_floored_r1 on every benched state, stage1_kernels selector_bench)
    bench_path = out.parents[1] / "stage1_kernels/attempt001/selector_bench.json"
    bench = json.loads(bench_path.read_text())["within"] if bench_path.exists() else {f: True for f in L2_FORMS}
    pair = ["l2_unit", "l2_rowmax"]
    worse = max(pair, key=lambda f: gm[f])
    if gm["l2_rowmean"] is not None and gm["l2_rowmean"] <= (1 - L2_RULE["strong"]) * gm[worse] \
            and bench.get("l2_rowmean", False):
        pair = [f for f in pair if f != worse] + ["l2_rowmean"]
    decision = dict(
        fp8_rule=FP8_RULE, l2_rule=L2_RULE, fp8_pooled=summary, latency=lat, latency_ok=lat_ok,
        fp8_nobos_t0=dict(qualifies=t0_ok, detail=t0_detail), fp8_pertile=dict(qualifies=pt_ok, detail=pt_detail),
        discovery_choice=fp8_choice, l2_form_scores=gm, l2_cells={"|".join(k): v for k, v in cells.items()},
        stage2_forms=pair, stage1_selector_within_1p05=bench,
        note="fp8_choice 'afp8' keeps experiments/gate1_11_kernels.py (e4fdf1e8) unchanged; 'afp8t0' adopts the "
             "Gate 1.12 *_t0 kernels (BOS-excluded channel scales + exact BF16 tile 0).")
    path = out / "stage0_decision.json"
    with path.open("x") as f:
        json.dump(decision, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(dict(discovery_choice=fp8_choice, stage2_forms=pair, l2_form_scores=gm, t0=t0_detail,
                          latency_ok=lat_ok), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("capture-llada", "capture-dg"):
        p = sub.add_parser(name)
        p.add_argument("panel")
        p.add_argument("target", type=int)
        p.add_argument("output", type=Path)
    a = sub.add_parser("analyze")
    a.add_argument("inputs", nargs="+", help="label=snapshot_private_dir (labels: keys of BUDGETS)")
    a.add_argument("--out", required=True)
    a.add_argument("--skip-bench", action="store_true")
    d = sub.add_parser("decide")
    d.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd in ("capture-llada", "capture-dg"):
        args.output = args.output.resolve()
        if args.output.exists():
            raise SystemExit(f"{args.output} exists (new attempt directory required)")
        args.output.mkdir(parents=True)
        (capture_llada if args.cmd == "capture-llada" else capture_dg)(args)
        sys.stdout.flush()
        os._exit(0)
    {"analyze": analyze, "decide": decide}[args.cmd](args)


if __name__ == "__main__":
    main()
