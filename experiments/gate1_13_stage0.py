"""Gate 1.13 Stage 0: real-tensor 3-failure-mode allocator audit (exposed development cohorts only; no raw text,
prompts or token ids leave mode-0700 ``private/`` directories).

``capture-llada <ruler32k|ruler4k|humaneval> <target> <out>`` / ``capture-dg graphwalks45k <point> <out>``
    Runs the Gate 1.11B frozen arm ``f1:2:fl=q:bos=1:disc=afp8:dm=lse`` (deterministic; its trajectories are the
    published Gate 1.11B ones) through the Gate 1.13 workers on 5 exposed items each (LLaDA RULER: 5 items over
    diverse tasks, as Gate 1.12; HumanEval and DG GraphWalks: the first 5) and, at selected refresh events (LLaDA
    layers 0/4/9/14/19, DG GLOBAL layers 5/11/17/23/29; Gate 1.12 schedule), stores the GLOBAL-layer query and the
    keys (delta-coded) into ``<out>/snapshots/private`` (Gate 1.12 ``_Snapper``). DG HumanEval is not captured (the
    inherited screen-mode verifier bug of Gate 1.12). Values are never stored. Snapshots are deleted after the Stage 2
    freeze; their SHA-256 hashes stay in ``capture_receipt.json``.
``analyze <label=snapshot_dir> ... --out <dir>``
    On the H100 (lease), per snapshot event: exact per-tile ``lse`` (FP32 accumulation of the BF16 Q/K) and the frozen
    Gate 1.11 all-row FP8 ``lse`` (``e4fdf1e8``), production BOS semantics per model; every allocator of ``SELECTORS``
    on ``exact_lse`` and ``fp8_lse`` discovery at the panel budgets, scored against the exact (BOS-subtracted)
    attention probabilities on the 3 validated failure metrics:
      (1) stability: ``Rmax`` = max_u R_u, ``Dmax`` = max_u R_u / (1 - R_u), ``Dsum`` = sum_u R_u / (1 - R_u);
      (2) active-head starvation: ``zero_active`` / ``le1_active`` = share of units with R_{u,0} > 0.10 that get 0 /
          <= 1 optional tiles, ``max_rel_erasure`` = max over those units of R_u / R_{u,0};
      (3) over-allocation waste: ``waste_below_005`` = share of kept optional tiles placed at ranks whose exact
          residual (before the tile, in the discovery order) is < 0.05; ``cap_hit_rate``; ``needle_recall``;
    plus the real-tensor max abs error of every fast-``lse`` numerics variant vs the frozen ``lse`` (Stage 1A
    adoption input). Writes ``allocator_audit.json`` and ``fast_lse_real_error.json`` (aggregates only).
``decide --out <dir>``
    Applies the pre-registered Stage 0 selection rule (``SELECTION_RULE``) and writes ``stage0_decision.json``.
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
LIMIT = {"humaneval": 5, "dg_graphwalks45k": 5}
BUDGETS = {"llada_ruler32k": {"32k95": ("skip", 0.95), "32k97": ("skip", 0.97), "32k90": ("skip", 0.90)},
           "llada_ruler4k": {"4k97": ("skip", 0.9805), "4k95": ("skip", 0.95892)},
           "llada_humaneval": {"he50": ("skip", 0.50), "he35": ("skip", 0.35)},
           "dg_graphwalks45k": {"gw256": ("tiles", 256), "gw64": ("tiles", 64)}}
FIRST_PRINCIPLES = ("r1_geo_row", "r1_geo_unit", "renorm_l1_unit", "renorm_l1_wrow", "renorm_l2_unit",
                    "renorm_l2_wrow")
DIAGNOSTIC = ("r1_rel_01", "r1_rel_02", "r1_pow_row_025", "r1_pow_row_075", "r1_pow_unit_025", "r1_pow_unit_075",
              "renorm_l15_unit", "renorm_l15_wrow", "r1_gf_005")
BASELINES = ("r1_fl0", "f1_flq", "l2_rowmax")
SELECTORS = FIRST_PRINCIPLES + DIAGNOSTIC + BASELINES
DISCOVERIES = ("exact_lse", "fp8_lse")
FAST_VARIANTS = ((0, 3), (1, 2), (1, 3), (2, 2), (2, 3), (4, 2), (4, 3))       # (split, deg)
FAMILIES = {"R1-Geo": ("r1_geo_row", "r1_geo_unit"), "Renorm-L1": ("renorm_l1_unit", "renorm_l1_wrow"),
            "Renorm-L2": ("renorm_l2_unit", "renorm_l2_wrow")}
# (cell = snapshot label | budget, metric, direction): the 3 validated failure metrics on fp8_lse discovery
PRIMARY = (("llada_ruler4k|4k97", "Dsum", "min"), ("llada_ruler4k|4k97", "Rmax", "min"),
           ("dg_graphwalks45k|gw64", "Dsum", "min"), ("dg_graphwalks45k|gw256", "Dsum", "min"),
           ("dg_graphwalks45k|gw256", "zero_active", "min"), ("dg_graphwalks45k|gw256", "max_rel_erasure", "min"),
           ("llada_ruler32k|32k95", "waste_below_005", "min"), ("llada_ruler32k|32k97", "waste_below_005", "min"),
           ("llada_ruler32k|32k95", "needle_recall", "max"))
SELECTION_RULE = dict(
    description="Pre-registered before any Stage 0 result. Metrics are the PRIMARY list (the 3 validated failure "
                "metrics: stability Dsum/Rmax on LLaDA RULER4K-97 and DG GW-45K B=64/256; active-head starvation "
                "zero_active and max_rel_erasure on DG GW-45K B=256; over-allocation waste_below_005 on LLaDA "
                "RULER32K-95/97 and needle_recall on RULER32K-95), each the per-event mean on the production "
                "fp8_lse discovery. Variant A beats B on a metric if it is better by more than 1% relative "
                "(|a-b| > 0.01 * max(|a|,|b|)); otherwise tie. (1) Per first-principles family (R1-Geo: row vs "
                "unit; Renorm-L1 and Renorm-L2: unit vs worst-row) the variant with more metric wins in the "
                "head-to-head is selected; a tie keeps the canonical variant (r1_geo_row, renorm_l1_unit, "
                "renorm_l2_unit). (2) R1-Rel (c = 0.1 vs 0.2 by the same head-to-head, tie -> 0.1) replaces the "
                "weaker of the selected Renorm-L1 / Renorm-L2 variants (fewer wins in their head-to-head; tie -> "
                "the one with the larger RULER4K-97 Dsum) ONLY if it beats the selected R1-Geo variant on every "
                "PRIMARY metric (both models). (3) Stage 2 arms = the 3 selected first-principles variants (or 2 + "
                "R1-Rel) plus r1_gf_005 strictly as the diagnostic mechanism probe.",
    margin=0.01, canonical=dict(zip(FAMILIES, ("r1_geo_row", "renorm_l1_unit", "renorm_l2_unit"))),
    selector_eligibility=(
        "Amendment pre-registered after the Stage 1B selector bench and before any Stage 0 result (D-045 criterion 1 "
        "makes the selector bound a hard GO requirement): a form is eligible only if its select_principled time is "
        "<= 1.05x select_floored_r1 on every Stage 1B state (selector_bench.json worst_ratio_vs_r1). The cost of a "
        "form depends only on its kernel mode (constants beta / c / tau / q do not change the code path), so an "
        "unbenched form takes the worst benched ratio of its mode. (1') The family head-to-head is restricted to "
        "the eligible variants; if exactly one variant is eligible it is selected; if none is, the canonical variant "
        "is kept and flagged selector_bound_violated. (2') R1-Rel can replace a Renorm form only if it is eligible. "
        "The Stage 1B 1.03x target is reported per form, not used for selection."),
    selector_bound=1.05)


def _s12():
    from experiments import gate1_12_stage0 as s12
    return s12


# ----------------------------------------------------------------------------- capture

def capture_llada(args):
    from experiments import gate1_13_common as g13
    from experiments import gate1_13_llada_runner as r13
    from experiments import gate1_13_policy as p13
    s12 = _s12()
    canvases, events = s12.SNAP[args.panel]
    snapdir = s12._private(args.output / "snapshots" / "private")

    class SnapPolicy113(s12._Snapper, p13.Policy113):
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

    r13.POLICY_CLASS = SnapPolicy113

    def rows_hook(r8):
        if args.panel == "humaneval":
            return
        original = r8.ruler_rows
        plan = s12.RULER32K_PICK if args.panel == "ruler32k" else s12.RULER4K_PICK

        def subset(panel):
            rows, gold, capacity, input_sha, expected = original(panel)
            assert len(rows) == expected
            chosen = s12.pick(rows, plan)
            assert len(chosen) == len(plan)
            return chosen, gold, capacity, input_sha, len(chosen)
        r8.ruler_rows = subset
    ns = argparse.Namespace(panel=args.panel, target=args.target, output=args.output / "driver", arms=[g13.DRIVER_ARM],
                            mode="screen", limit=LIMIT.get(args.panel, 0), record_masks=0,
                            stop_hours=g13.WORKER_CUTOFF_HOURS)
    r13.run(ns, rows_hook)
    for inst in s12._Snapper.instances:
        inst.snap_flush()
    _write_capture_receipt(args, snapdir, "llada_" + args.panel)


def capture_dg(args):
    from experiments import gate1_13_common as g13
    from experiments import gate1_13_dg_runner as r13dg
    from experiments import gate1_13_policy as p13
    s12 = _s12()
    key = "dg_" + args.panel
    if key != "dg_graphwalks45k":
        raise SystemExit("Gate 1.13 Stage 0 captures DG GraphWalks only")
    canvases, calls = s12.SNAP[key]
    snapdir = s12._private(args.output / "snapshots" / "private")

    class SnapPolicy113DG(s12._Snapper, p13.Policy113DG):
        directory = snapdir

        def __init__(self, *a, **kw):
            self._snap_init()
            super().__init__(*a, **kw)

        def reset_request(self):
            super().reset_request()
            self.snap_reset()

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            if call == 1:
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

    r13dg.POLICY_CLASS = SnapPolicy113DG
    sys.argv = [sys.argv[0], args.panel, str(args.target), str(args.output / "driver"), "--arms", g13.DRIVER_ARM,
                "--mode", "screen", "--limit", str(LIMIT[key])]
    r13dg.run()
    for inst in s12._Snapper.instances:
        inst.snap_flush()
    _write_capture_receipt(args, snapdir, key)


def _write_capture_receipt(args, snapdir, label):
    from experiments import gate1_13_common as g13
    files = sorted(Path(snapdir).glob("snap_*.pt"))
    receipt = dict(status="complete", label=label, panel=args.panel, target=args.target, driver_arm=g13.DRIVER_ARM,
                   files={f.name: dict(sha256=g13.sha(f), bytes=f.stat().st_size) for f in files},
                   snapshot_dir=str(Path(snapdir).relative_to(REPO)), contents="GLOBAL-layer Q and delta-coded K "
                   "(BF16) at selected refresh events; no values, prompts, token ids or generated text")
    (args.output / "capture_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(label, "snapshot files", len(files), flush=True)


# ----------------------------------------------------------------------------- metrics

def all_scores(lm, cols, cap, bos_logit, quota):
    """``(ids [U, cap], {selector: priorities [U, cap]}, intermediates)`` for every selector of ``SELECTORS`` from
    shared FP64 intermediates (``gate1_13_kernels.form_scores`` per form; baselines as Gates 1.9-1.12)."""
    import torch
    from experiments import gate1_13_kernels as k13
    inter = k13.principled_intermediates(lm, cols, cap, bos_logit=bos_logit)
    out = {}
    for name in FIRST_PRINCIPLES + DIAGNOSTIC:
        out[name] = k13.form_scores(inter, name, floor=k13.form_floor(name, quota))
    out["r1_fl0"] = out["f1_flq"] = k13.form_scores(inter, "r1")
    res, pk, liv = inter["res"], inter["pk"], inter["liv"]
    g = (pk * (2 * res - pk)).masked_fill(~liv, -math.inf).amax(-1).clamp_min(0)
    out["l2_rowmax"] = torch.cummin(torch.nan_to_num(g, nan=0.), dim=1).values.float()
    return inter["ids"], out, inter


def floor_of(sel, quota):
    return quota // 4 if sel == "f1_flq" else 0


def failure_metrics(keep, ids, P, mand, live, m0, cap):
    """The 3 failure metrics (+ the Gate 1.12 keep metrics) of ``keep [U, T]`` against exact ``P [U, W, R]``."""
    import torch
    opt = keep[:, :m0]
    lv = live[:, 0]                                                          # [U, R]
    retained = mand + (P[:, :m0] * opt[..., None].double()).sum(1)
    omitted = (1 - retained).clamp_min(0).masked_fill(~lv, 0)
    R = omitted.amax(-1).clamp(max=1 - 1e-9)                                 # [U]
    D = R / (1 - R)
    r0 = (1 - mand).clamp_min(0).masked_fill(~lv, 0).amax(-1)               # R_{u,0}
    ku = opt.sum(1)
    active = r0 > 0.10
    rel = torch.where(active, R / r0.clamp_min(1e-12), torch.zeros_like(R))
    chosen = keep.gather(1, ids.clamp_max(keep.shape[1] - 1)) & (ids < m0)   # [U, cap] rank-ordered kept flags
    pk = P.gather(1, ids[..., None].expand(-1, -1, P.shape[2]))              # exact p at the discovery ranks
    take = pk * chosen[..., None].double()
    before = take.cumsum(1) - take
    rex = (1 - mand[:, None, :] - before).masked_fill(~lv[:, None, :], -math.inf).amax(-1)
    waste = int((chosen & (rex < 0.05)).sum())
    kept = int(chosen.sum())
    key = P[:, :m0].amax(-1)
    top1v, top1 = key.max(1)
    needle = top1v >= 0.10
    hit = opt.gather(1, top1[:, None])[:, 0]
    n_act = int(active.sum())
    return dict(Rmax=float(R.max()), Dmax=float(D.max()), Dsum=float(D.sum()), E2=float((R ** 2).sum()),
                Rmean=float(R.mean()), active_units=n_act, zero_active_units=int((active & (ku == 0)).sum()),
                le1_active_units=int((active & (ku <= 1)).sum()),
                max_rel_erasure=float(rel.max()) if n_act else 0., waste_tiles=waste, kept_tiles=kept,
                units=int(keep.shape[0]), cap_hits=int((ku >= cap).sum()) if cap else 0,
                needles=int(needle.sum()), needle_hits=int((hit & needle).sum()),
                units_zero=int((ku == 0).sum()), units_le1=int((ku <= 1).sum()))


COUNTS = ("active_units", "zero_active_units", "le1_active_units", "waste_tiles", "kept_tiles", "units", "cap_hits",
          "needles", "needle_hits", "units_zero", "units_le1")


class Acc:
    """Running aggregates: per-event means of continuous metrics, global maxima, and pooled counts."""

    def __init__(self):
        self.d = {}

    def add(self, key, metrics):
        slot = self.d.setdefault(key, dict(events=0, sums={}, maxs={}, counts={}))
        slot["events"] += 1
        for k, v in metrics.items():
            if k in COUNTS:
                slot["counts"][k] = slot["counts"].get(k, 0) + v
            else:
                slot["sums"][k] = slot["sums"].get(k, 0.) + v
                slot["maxs"][k] = max(slot["maxs"].get(k, -math.inf), v)

    def table(self):
        out = {}
        for key, s in self.d.items():
            n = s["events"]
            c = s["counts"]
            row = dict(events=n, **{k: v / n for k, v in s["sums"].items()},
                       **{f"{k}_max": v for k, v in s["maxs"].items()}, **c)
            if "units" in c:
                row["zero_active"] = c["zero_active_units"] / c["active_units"] if c["active_units"] else 0.
                row["le1_active"] = c["le1_active_units"] / c["active_units"] if c["active_units"] else 0.
                row["waste_below_005"] = c["waste_tiles"] / c["kept_tiles"] if c["kept_tiles"] else 0.
                row["cap_hit_rate"] = c["cap_hits"] / c["units"]
                row["needle_recall"] = c["needle_hits"] / c["needles"] if c["needles"] else None
                row["pct_units_zero"] = c["units_zero"] / c["units"]
                row["pct_units_le1"] = c["units_le1"] / c["units"]
            out["|".join(map(str, key))] = row
        return out


def event_budgets(label, tiles, mandatory):
    from experiments.gate1_bvsa_selectors import prefix_budget
    out = {}
    for name, (kind, value) in BUDGETS[label].items():
        out[name] = prefix_budget(tiles, mandatory, value) if kind == "skip" else min(int(value), tiles - mandatory)
    return out


def analyze_event(label, rec, K, state, alloc, fast_err, mono, dev):
    """One snapshot event: allocators on exact / FP8 lse (``alloc``), fast-lse error (``fast_err``), monotonicity of
    the device priorities (``mono``)."""
    import torch
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    s12 = _s12()
    model = rec["model"]
    length, m0 = rec["length"], rec["m0"]
    tiles = (length + 63) // 64
    if m0 < 2:
        return False
    q = rec["q"].to(dev)
    mand = range(m0, tiles)
    layer = rec["layer"]
    if layer not in state:                                  # first-build channel scales of this request-layer
        state[layer] = (K[:, :64 * m0].float().abs().amax(1) / 448.).clamp_min(1e-8)
    if model == "llada":
        scale = rec["scale"]
        ex, bos = s12.llada_exact(q, K, scale, length)
        f8 = s12.FixedFP8Keys(K.shape[0], length + 64, 128, dev, state[layer]).extend(K, 64 * m0)
        fp8 = k11.llada_fp8_allrow_discovery(q, K, f8.buf, f8.chan, scale, m0, length, mode="lse").clone()
        fasts = {v: k13.llada_fp8_fast_lse_discovery(q, K, f8.buf, f8.chan, scale, m0, length,
                                                     numerics=dict(split=v[0], deg=v[1])).clone()
                 for v in FAST_VARIANTS}
        lv_rows = torch.ones(fp8.shape[0], 1, fp8.shape[2], dtype=torch.bool, device=dev)
        del f8
    else:
        ex, bos = s12.dg_exact(q, K, length)
        cache, table = s12.paged_cache(K)
        f8 = s12.FixedFP8Keys(K.shape[0], length + 64, 512, dev, state[layer]).extend(cache, 64 * m0, table)
        units = ex["lse"].shape[0]
        fp8 = torch.empty((units, tiles, 128), device=dev)
        k11.dg_fp8_allrow_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=fp8, mode="lse")
        fasts = {}
        for v in FAST_VARIANTS:
            o = torch.empty((units, tiles, 128), device=dev)
            k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=o,
                                          numerics=dict(split=v[0], deg=v[1]))
            fasts[v] = o
        lv_rows = torch.isfinite(fp8[:, :1])
        del cache, table, f8
    for v, o in fasts.items():                              # fast-lse vs frozen e4fdf1e8 lse (same e4m3 inputs)
        a, b = o[:, :m0], fp8[:, :m0]
        ok = torch.isfinite(a) & torch.isfinite(b) & lv_rows
        d = (a - b)[ok].double().abs()
        same_inf = bool((torch.isfinite(o) == torch.isfinite(fp8)).all())
        mand_equal = bool(torch.equal(o[:, m0:tiles], fp8[:, m0:tiles]))
        slot = fast_err.setdefault(f"{model}|split{v[0]}_deg{v[1]}", dict(max_abs=0., sq=0., n=0, events=0,
                                                                          inf_pattern_equal=True,
                                                                          mandatory_bitwise_equal=True))
        slot["max_abs"] = max(slot["max_abs"], float(d.max()) if d.numel() else 0.)
        slot["sq"] += float((d ** 2).sum())
        slot["n"] += int(d.numel())
        slot["events"] += 1
        slot["inf_pattern_equal"] &= same_inf
        slot["mandatory_bitwise_equal"] &= mand_equal
    del fasts
    budgets = event_budgets(label, tiles, len(mand))
    view = lambda lm: s12.production_view(model, lm, mand, tiles, bos)
    ex_lse, cols, bos_arg = view(ex["lse"])
    P, mand_p, live, _ = k12.unit_probabilities(ex_lse, cols, bos_logit=bos_arg)
    units = P.shape[0]
    for dname, lm in (("exact_lse", ex["lse"]), ("fp8_lse", fp8)):
        lm_view = view(lm)[0]
        for bname, B in budgets.items():
            quota = max(1, min(int(B), m0))
            cap = min(m0, max(3, math.ceil(2 * B)))
            ids, vals, _ = all_scores(lm_view, cols, cap, bos_arg, quota)
            for sel in SELECTORS:
                keep = k12.commit_reference(ids, vals[sel], units, tiles, mand, units * quota,
                                            floor=min(floor_of(sel, quota), cap))
                alloc.add((label, bname, dname, sel), failure_metrics(keep, ids, P, mand_p, live, m0, cap))
                if dname == "fp8_lse" and sel in FIRST_PRINCIPLES + DIAGNOSTIC:
                    v = vals[sel]
                    if sel == "r1_gf_005":
                        v = torch.where(v >= 2., (v.view(torch.int32) & 0x3FFFFFFF).view(torch.float32), v)
                    viol = int((v[:, 1:] > v[:, :-1] * (1 + 1e-6) + 1e-12).sum())
                    m = mono.setdefault(sel, dict(violations=0, pairs=0))
                    m["violations"] += viol
                    m["pairs"] += int(v[:, 1:].numel())
    return True


def analyze(args):
    from experiments import gate1_13_common as g13
    c = g13.configure()
    os.umask(0o077)
    c.checkpoint()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    c.bind_caches()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    s12 = _s12()
    dev = "cuda"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    alloc, fast_err, mono = Acc(), {}, {}
    inputs, started = {}, time.time()
    for item in args.inputs:
        label, path = item.split("=", 1)
        files = sorted(Path(path).glob("snap_*.pt"))
        inputs[label] = dict(dir=str(Path(path).resolve().relative_to(REPO)), files={f.name: g13.sha(f) for f in files})
        events = analyzed = prefix_mismatch = 0
        for f in files:
            c.checkpoint()
            recs = torch.load(f, weights_only=False)
            kbuf, state = {}, {}
            for rec in recs:
                K, exact_prefix = s12.rebuild(rec, kbuf, dev)
                prefix_mismatch += not exact_prefix
                analyzed += bool(analyze_event(label, rec, K, state, alloc, fast_err, mono, dev))
                events += 1
                del K
            del recs, kbuf, state
            torch.cuda.empty_cache()
        inputs[label].update(events=events, analyzed=analyzed, prefix_checksum_mismatches=prefix_mismatch)
        print(label, "events", events, "s", round(time.time() - started), flush=True)
    for v in fast_err.values():
        v["rms"] = math.sqrt(v["sq"] / v["n"]) if v["n"] else None
    meta = dict(inputs=inputs, seconds=time.time() - started, device=torch.cuda.get_device_name(),
                torch=torch.__version__, budgets=BUDGETS, selectors=list(SELECTORS),
                kernel_sha256={p: g13.sha(REPO / p) for p in ("experiments/gate1_11_kernels.py",
                                                             "experiments/gate1_13_kernels.py",
                                                             "experiments/gate1_13_stage0.py")},
                exact="FP32 accumulation of the BF16 Q/K (TF32 off); BOS-subtracted exact probabilities",
                metrics_note="per-event means; *_max = global max over events; counts pooled over events")
    bad = [0]

    def finite(x):
        if isinstance(x, float) and not math.isfinite(x):
            bad[0] += 1
            return None
        if isinstance(x, dict):
            return {k: finite(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [finite(v) for v in x]
        return x
    mono_doc = {k: dict(v, rate=v["violations"] / v["pairs"] if v["pairs"] else 0.) for k, v in mono.items()}
    alloc_doc = finite(dict(meta, table=alloc.table(), monotonicity_fp8_lse=mono_doc))
    alloc_doc["nonfinite_values_nulled"] = bad[0]
    err_doc = finite(dict(meta, variants=fast_err, threshold_nat=0.005,
                          reference="frozen e4fdf1e8 all-row FP8 lse on the same e4m3 keys / scales"))
    (out / "allocator_audit.json").write_text(json.dumps(alloc_doc, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (out / "fast_lse_real_error.json").write_text(json.dumps(err_doc, indent=1, sort_keys=True, allow_nan=False)
                                                  + "\n")
    print("wrote", out, flush=True)
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- decision

def _metric(table, cell, sel, metric, disc="fp8_lse"):
    row = table.get(f"{cell}|{disc}|{sel}")
    return None if row is None else row.get(metric)


def head_to_head(table, a, b, metrics=PRIMARY, margin=SELECTION_RULE["margin"]):
    """(wins of a, wins of b, per-metric detail) over ``metrics``."""
    wa = wb = 0
    detail = []
    for cell, metric, direction in metrics:
        x, y = _metric(table, cell, a, metric), _metric(table, cell, b, metric)
        if x is None or y is None:
            detail.append(dict(cell=cell, metric=metric, a=x, b=y, winner=None))
            continue
        big = max(abs(x), abs(y))
        better = None
        if abs(x - y) > margin * big:
            better = a if (x < y) == (direction == "min") else b
        wa += better == a
        wb += better == b
        detail.append(dict(cell=cell, metric=metric, a=x, b=y, winner=better))
    return wa, wb, detail


def selector_ratios(bench_path):
    """{form: worst Stage 1B ratio vs select_floored_r1} for every principled form (unbenched forms: the worst
    benched ratio of the same kernel mode); None when the bench is missing."""
    from experiments import gate1_13_kernels as k13
    path = Path(bench_path)
    if not path.exists():
        return None
    worst = json.loads(path.read_text())["worst_ratio_vs_r1"]
    by_mode = {}
    for f, r in worst.items():
        if f in k13.FORMS:
            m = k13.FORMS[f]["mode"]
            by_mode[m] = max(by_mode.get(m, 0.), r)
    return {f: worst.get(f, by_mode.get(spec["mode"])) for f, spec in k13.FORMS.items()}


def decide(args):
    from experiments import gate1_13_common as g13
    out = Path(args.out)
    aa = json.loads((out / "allocator_audit.json").read_text())
    table = aa["table"]
    canonical = SELECTION_RULE["canonical"]
    bench = getattr(args, "selector_bench", None) or g13.S1 / "selector_bench.json"
    ratios = selector_ratios(bench)
    if ratios is None:
        raise SystemExit(f"Stage 1B selector bench missing: {bench}")
    bound = SELECTION_RULE["selector_bound"]
    ok = {f: r is not None and r <= bound for f, r in ratios.items()}
    chosen, fam_detail = {}, {}
    for fam, (x, y) in FAMILIES.items():
        wx, wy, detail = head_to_head(table, x, y)
        flag = None
        if ok[x] and ok[y]:
            pick = x if wx > wy else y if wy > wx else canonical[fam]
        elif ok[x] or ok[y]:
            pick = x if ok[x] else y
        else:
            pick, flag = canonical[fam], "selector_bound_violated"
        chosen[fam] = pick
        fam_detail[fam] = dict(variants=[x, y], wins={x: wx, y: wy}, selected=pick, detail=detail,
                               selector_worst_ratio={x: ratios[x], y: ratios[y]},
                               selector_eligible={x: ok[x], y: ok[y]}, flag=flag)
    w1, w2, rel_detail = head_to_head(table, "r1_rel_01", "r1_rel_02")
    rel = "r1_rel_01" if w1 >= w2 else "r1_rel_02"
    wr, wg, vs_geo = head_to_head(table, rel, chosen["R1-Geo"])
    rel_beats_all = all(d["winner"] == rel for d in vs_geo) and ok[rel]
    wl1, wl2, renorm_detail = head_to_head(table, chosen["Renorm-L1"], chosen["Renorm-L2"])
    if wl1 != wl2:
        weakest = "Renorm-L1" if wl1 < wl2 else "Renorm-L2"
    else:
        d1 = _metric(table, PRIMARY[0][0], chosen["Renorm-L1"], "Dsum") or 0.
        d2 = _metric(table, PRIMARY[0][0], chosen["Renorm-L2"], "Dsum") or 0.
        weakest = "Renorm-L1" if d1 > d2 else "Renorm-L2"
    forms = [chosen["R1-Geo"], chosen["Renorm-L1"], chosen["Renorm-L2"]]
    if rel_beats_all:
        forms[1 if weakest == "Renorm-L1" else 2] = rel
    summary = {}
    for cell, metric, _ in PRIMARY:
        summary[f"{cell}|{metric}"] = {s: _metric(table, cell, s, metric) for s in SELECTORS}
    decision = dict(
        selection_rule=SELECTION_RULE, primary_metrics=[list(p) for p in PRIMARY], families=fam_detail,
        r1_rel=dict(best=rel, rel01_vs_rel02=dict(wins=[w1, w2], detail=rel_detail), selector_eligible=ok[rel],
                    selector_worst_ratio=ratios[rel],
                    vs_selected_geo=dict(wins=[wr, wg], beats_on_every_primary=rel_beats_all, detail=vs_geo)),
        selector_worst_ratio=ratios, selector_bench=str(Path(bench).resolve().relative_to(REPO)),
        selector_bench_sha256=g13.sha(bench),
        renorm_head_to_head=dict(wins={chosen["Renorm-L1"]: wl1, chosen["Renorm-L2"]: wl2}, weakest=weakest,
                                 detail=renorm_detail),
        stage2_forms=forms, mechanism_probe="r1_gf_005", primary_summary=summary,
        monotonicity_fp8_lse=aa.get("monotonicity_fp8_lse"),
        note="Stage 2 screens stage2_forms (first-principles, zero floor, zero cummin) plus r1_gf_005 strictly as the "
             "diagnostic mechanism probe (pre-registered selection_rule).")
    path = out / "stage0_decision.json"
    with path.open("x") as f:
        json.dump(decision, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(dict(stage2_forms=forms, families={k: v["selected"] for k, v in fam_detail.items()},
                          rel_replaces=rel_beats_all), indent=1))


def purge(args):
    """Delete the Stage 0 Q/K snapshots after the Stage 2 freeze, keeping SHA-256 receipts: every file must match its
    ``capture_receipt.json`` hash before deletion; ``snapshot_purge_receipt.json`` records what was deleted."""
    from datetime import datetime, timezone
    from experiments import gate1_13_common as g13
    frozen = g13.S3 / "frozen_winner_spec.json"
    if not frozen.exists():
        raise SystemExit("Stage 2 is not frozen yet: snapshots are kept")
    out = Path(args.out).resolve()
    for cap in sorted(out.glob("capture_*")):
        rec = json.loads((cap / "capture_receipt.json").read_text())
        snapdir = REPO / rec["snapshot_dir"]
        present = sorted(snapdir.glob("snap_*.pt")) if snapdir.exists() else []
        deleted = {}
        for f in present:
            want = rec["files"].get(f.name)
            got = g13.sha(f)
            if want is None or want["sha256"] != got:
                raise SystemExit(f"{f.name}: hash does not match capture_receipt.json; nothing deleted from {cap.name}")
            deleted[f.name] = dict(sha256=got, bytes=f.stat().st_size)
        for f in present:
            f.unlink()
        left = sorted(p.name for p in snapdir.iterdir()) if snapdir.exists() else []
        receipt = dict(status="purged", label=rec["label"], deleted=deleted, files_in_capture_receipt=len(rec["files"]),
                       all_receipt_files_deleted=set(deleted) == set(rec["files"]), remaining=left,
                       frozen_winner_spec_sha256=g13.sha(frozen), utc=datetime.now(timezone.utc).isoformat(),
                       rule="Stage 0 Q/K snapshots deleted after the Stage 2 freeze; SHA-256 receipts kept")
        path = cap / "snapshot_purge_receipt.json"
        with path.open("x") as f:
            json.dump(receipt, f, indent=1, sort_keys=True)
            f.write("\n")
        print(cap.name, "deleted", len(deleted), "remaining", left)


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
    d = sub.add_parser("decide")
    d.add_argument("--out", required=True)
    d = sub.add_parser("purge")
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
    {"analyze": analyze, "decide": decide, "purge": purge}[args.cmd](args)


if __name__ == "__main__":
    main()
