"""Gate 1.14 SDAR arms and denoising-attention routes (zero kernel rewrite on 32 query / 8 KV heads).

Arms (exactly the Gate 1.13 names; parsed by the read-only Gate 1.13 / 1.9 grammars):

* ``native_dense``: SDPA (``enable_gqa``) over the whole visible prefix + canvas (dense reference).
* ``allkept_fa4``: the frozen sparse consumer (``gate1_8_kernels.FoldedSparse`` + fused merge) with every tile kept.
* ``geo:2:disc=fast``: frozen ``R1-Geo + fast_lse`` (``gate1_13_policy.Arm113``; ``Policy113.refresh19``: all-row
  native-FP8 fast-lse discovery, ``select_principled(form="r1_geo_row")``, zero floor, cap 2B, exact bos_subtract).
* ``fsem:1``: same-discovery fast-lse Sub-EM @ B (``Policy113``, ``select_floored_fast`` fixed quota).
* ``em:1`` / ``em:2``: canonical Exact Mass @ B / @ 2B (``gate1_9_policy.Arm19``; exact BF16 GQA discovery,
  ``Policy19.refresh19``).

Every sparse arm refreshes at calls 1, 5, 9, ... of each canvas (r = 4, inherited from Yuhan's V31 baseline) and holds
the map in between. The per-layer budget is ``prefix_budget(tiles, 1, skip)`` (the Gates 1.9-1.13 rule; ``skip`` is
the panel's frozen budget skip). The kept map feeds ``FoldedSparse`` (one FA4 block-sparse launch + one fused
merge that folds the exact BOS-0 logit whenever tile 0 is not kept), identical for all sparse arms and the all-kept
control. Units are the 32 query heads x one Q128 block (the 32-row canvas); GQA group 4, the LLaDA2.2-mini geometry.
"""
from dataclasses import asdict
import math

import torch
import torch.nn.functional as F

from experiments.gate1_14_sdar_runtime import HKV, HQ, SCALE

CONTROL_ARMS = ("native_dense", "allkept_fa4")
STAGE3_ARMS = ("em:1", "fsem:1", "em:2", "geo:2:disc=fast")
ALLOWED = CONTROL_ARMS + STAGE3_ARMS
G18_DISC_CONFIG = "results/gate1_8_commit_sync_fast_20261205/stage1_kernels_latency/attempt001/disc_config.json"


def parse_arm(name):
    """Arm object of a Gate 1.14 sparse arm (Gate 1.13 grammar for geo / fsem, Gate 1.9 for em)."""
    from experiments import gate1_13_policy as p13
    from experiments import gate1_9_policy as p19
    if name not in STAGE3_ARMS:
        raise KeyError(f"Gate 1.14 refuses arm {name}; allowed {ALLOWED}")
    if p19.is_gate19(name):
        return p19.parse_arm19(name)
    return p13.parse_arm113(name)


def describe(name):
    if name in CONTROL_ARMS:
        return dict(name=name, control=True,
                    consumer="torch SDPA enable_gqa" if name == "native_dense" else "FoldedSparse all-kept (FA4)")
    arm = parse_arm(name)
    d = arm.describe() if hasattr(arm, "describe") else asdict(arm)
    d.update(refresh="calls 1, 5, 9, ... of each canvas (r = 4)", kv_heads=HKV, units_per_kv=HQ // HKV)
    return d


def disc_table():
    import json
    from pathlib import Path
    from experiments.gate1_14_common import REPO
    return tuple(sorted(json.loads((REPO / G18_DISC_CONFIG).read_text())["llada_discovery"],
                        key=lambda e: e["max_tiles"]))


class Accounting:
    """Per-request denoising-attention accounting (device-side accumulation; one sync at ``summary``)."""

    def __init__(self, device="cuda"):
        self.device = device
        self.reset()

    def reset(self):
        self.eligible = 0
        self.kept = torch.zeros((), dtype=torch.float64, device=self.device)
        self.kept_optional = torch.zeros((), dtype=torch.float64, device=self.device)
        self.optional = 0
        self.layer_calls = 0
        self.refresh_layer_calls = 0

    def summary(self):
        kept, kopt = float(self.kept), float(self.kept_optional)
        return dict(eligible_tiles=self.eligible, kept_tiles=kept, optional_tiles=self.optional,
                    kept_optional_tiles=kopt, denoise_layer_calls=self.layer_calls,
                    refresh_layer_calls=self.refresh_layer_calls,
                    held_layer_calls=self.layer_calls - self.refresh_layer_calls,
                    skip=1 - kept / self.eligible if self.eligible else 0.,
                    optional_skip=1 - kopt / self.optional if self.optional else 0.)


class DenseSDPA:
    """``native_dense``: torch SDPA over the full visible range (the canvas sees the whole prefix and itself)."""

    name = "native_dense"

    def __init__(self, audit=True):
        self.audit = audit
        self.acc = Accounting()

    def new_request(self):
        self.acc.reset()

    def new_canvas(self, start, end):
        self.start, self.end = start, end

    def begin_call(self, call):
        self.call = call

    def __call__(self, layer, q, k, v):
        out = F.scaled_dot_product_attention(q[None], k[None], v[None], scale=SCALE, enable_gqa=True)[0]
        if self.audit:
            tiles = (k.shape[1] + 63) // 64
            self.acc.eligible += HQ * tiles
            self.acc.kept += HQ * tiles
            self.acc.optional += HQ * (self.start // 64)
            self.acc.kept_optional += HQ * (self.start // 64)
            self.acc.layer_calls += 1
            self.acc.refresh_layer_calls += int(self.call == 1)
        return out.transpose(0, 1)                                              # [R, H, D]


class SparseRoute:
    """``allkept_fa4`` or one Gate 1.13 / 1.9 sparse arm through ``FoldedSparse`` (splits = 1)."""

    def __init__(self, name, skip, *, audit=True, record_masks=0, splits=1):
        from experiments.gate1_8_kernels import discovery_launch, llada_gqa_exact_discovery
        from experiments.gate1_bvsa_selectors import prefix_budget
        self.name, self.skip, self.audit, self.splits = name, skip, audit, splits
        self.discovery, self.prefix_budget = llada_gqa_exact_discovery, prefix_budget
        self.table = disc_table()
        self.launch = lambda tiles: discovery_launch(self.table, tiles)
        self.allkept = name == "allkept_fa4"
        self.policy = None
        if not self.allkept:
            from experiments import gate1_13_policy as p13
            from experiments import gate1_9_policy as p19
            arm = parse_arm(name)
            cls = p19.Policy19 if isinstance(arm, p19.Arm19) else p13.Policy113
            self.policy = cls(arm, kv_heads=HKV, record_masks=record_masks)
            self.arm = arm
        self.acc = Accounting()
        self.consumers, self.kcount, self.kopt = {}, {}, {}
        self.buffers = {}
        self.refresh_kinds = {}

    def buffer(self, name, shape):
        size = math.prod(shape)
        storage = self.buffers.get(name)
        if storage is None or storage.numel() < size:
            storage = self.buffers[name] = torch.empty(size, device="cuda", dtype=torch.float32)
        return storage[:size].view(shape)

    def new_request(self):
        self.acc.reset()
        if self.policy is not None:
            self.policy.reset_request()
        self.consumers.clear()

    def new_canvas(self, start, end):
        self.start, self.end = start, end
        if self.policy is not None:
            self.policy.new_canvas()
        self.consumers.clear()

    def begin_call(self, call):
        self.call = call

    def _consumer(self, keep, tiles, device):
        from experiments.gate1_8_kernels import FoldedSparse
        c = FoldedSparse(HQ, tiles, self.splits, SCALE, device)
        c.pack(keep.contiguous())
        return c

    def __call__(self, layer, q, k, v):
        length = k.shape[1]
        tiles = (length + 63) // 64
        m0 = self.start // 64
        must = range(m0, tiles)
        assert len(must) == 1 and length == self.end, (length, self.start, self.end)
        refreshed = False
        if self.allkept:
            if layer not in self.consumers:
                keep = torch.ones((HQ, tiles), dtype=torch.bool, device=q.device)
                self.consumers[layer] = self._consumer(keep, tiles, q.device)
                self.kcount[layer], self.kopt[layer] = HQ * tiles, HQ * m0
                refreshed = True
        else:
            kind = self.policy.event(layer, self.call)
            if kind is not None:
                budget = self.prefix_budget(tiles, 1, self.skip)
                cfg = self.launch(tiles)
                discover = lambda: self.discovery(q, k, SCALE, out=self.buffer("lm", (HQ, tiles, 32)), **cfg)
                keep = self.policy.refresh19(layer, q, k, length, must, budget, SCALE, discover=discover,
                                             pool_discover=None, instrument=self.audit)
                self.consumers[layer] = self._consumer(keep, tiles, q.device)
                if self.audit:
                    self.kcount[layer] = keep.sum(dtype=torch.float64)
                    self.kopt[layer] = keep[:, :m0].sum(dtype=torch.float64)
                refreshed = True
        out = self.consumers[layer](q, k, v)                                    # [R, H, D]
        if self.audit:
            self.acc.eligible += HQ * tiles
            self.acc.optional += HQ * m0
            self.acc.kept += self.kcount[layer]
            self.acc.kept_optional += self.kopt[layer]
            self.acc.layer_calls += 1
            self.acc.refresh_layer_calls += int(refreshed)
        return out

    def policy_summary(self):
        if self.policy is None:
            return dict(events=dict(full=0))
        return self.policy.stats.summary()


def make_route(name, skip, *, audit=True, record_masks=0):
    if name == "native_dense":
        return DenseSDPA(audit=audit)
    return SparseRoute(name, skip, audit=audit, record_masks=record_masks)
