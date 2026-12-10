"""Gate 1.8 commit-synchronized sparse-attention policies (LLaDA and DiffusionGemma).

A policy turns refresh-time exact discovery log-masses into a Q128 x KV64
support map and merges every call's kept FA4 partition with the exact BOS-0
logit. There is no omitted-tail compensation (retired, D-033): ``none`` is
the exact BOS-0 fold only and ``plain`` is pure pruning (Exact Mass).

Per-canvas event schedule (call ``c`` of a canvas, 1-indexed):

  c = 1               full exact discovery; ``carry`` arms instead reuse the
                      previous canvas's final support plus the newly
                      committed tiles (no discovery) when one exists
  c = 2               commit-synchronized refresh ``rc2``:
                        full   full exact discovery (Gate 1.7 W1)
                        pool   exact discovery over a per-KV-head candidate
                               pool of M tiles saved at the c = 1 refresh
                        drift  full discovery for the top-p most drifted KV
                               heads only; the others keep their c = 1 maps
                        carry  full exact discovery (the one per canvas)
                        off    held
  c = 5, 9, 13, ...   full exact discovery (the inherited r = 4 cycle)

Selection is the frozen Wave rule (worst-row cumulative exact mass, epsilon,
cap ``min(optional, max(3, ceil(cap * B)))``) or uniform Exact Mass.
"""
from dataclasses import asdict, dataclass, field
import math

import torch

from experiments import gate1_7_dllm_kernels as g
from experiments.gate1_bvsa_selectors import Selector

POOL_FLOOR = 12
RC2_MODES = ("off", "full", "pool", "drift", "carry")


@dataclass(frozen=True)
class Arm:
    name: str
    select: str = "wave"           # wave | uniform
    tail: str = "none"             # none (exact BOS-0 only) | plain (pure pruning)
    eps: float | None = None       # wave tolerance (None -> the panel's epsilon)
    cap: float = 2.0               # k_max = min(optional, max(3, ceil(cap * B)))
    budget: float = 1.0            # uniform quota multiplier of B
    fixed_budget: int | None = None
    rc2: str = "off"               # off | full | pool | drift | carry
    pool: float = 4.0              # candidate pool per KV head: M = min(optional, max(12, ceil(pool * B)))
    drift_p: float = 0.5           # fraction of KV heads refreshed by rc2-drift

    def event(self, call, carried):
        """Event kind at call ``call`` of a canvas: full | pool | drift | carry | None (held)."""
        if call == 1:
            return "carry" if self.rc2 == "carry" and carried else "full"
        if call == 2 and self.rc2 != "off":
            return "full" if self.rc2 in ("full", "carry") else self.rc2
        return "full" if (call - 1) % 4 == 0 else None

    def is_refresh(self, call):
        """Whether call ``call`` is a non-held event (independent of carry availability)."""
        return call == 1 or (call == 2 and self.rc2 != "off") or (call - 1) % 4 == 0

    @property
    def needs_tail(self):
        return self.tail != "plain"

    def describe(self):
        return asdict(self)


def parse_arm(name):
    """``wave:<eps|frozen>:<cap>[:rc2=<mode>][:pool=<m>][:p=<frac>]`` or ``uniform:<B>`` /
    ``uniformx:<mult>`` (Exact Mass, pure pruning, r = 4)."""
    parts = name.split(":")
    extra = {}
    for p in parts[1:]:
        if "=" in p:
            key, value = p.split("=", 1)
            if key == "rc2":
                if value not in RC2_MODES:
                    raise KeyError(f"Unknown rc2 mode {value}")
                extra["rc2"] = value
            elif key == "pool":
                extra["pool"] = float(value)
            elif key == "p":
                extra["drift_p"] = float(value)
            else:
                raise KeyError(f"Unknown arm option {key}")
    head = [p for p in parts if "=" not in p]
    if head[0] == "wave":
        eps = None if head[1] == "frozen" else float(head[1])
        return Arm(name, select="wave", eps=eps, cap=float(head[2]), **extra)
    if head[0] == "uniform":
        return Arm(name, select="uniform", tail="plain", fixed_budget=int(head[1]), **extra)
    if head[0] == "uniformx":
        return Arm(name, select="uniform", tail="plain", budget=float(head[1]), **extra)
    raise KeyError(f"Unknown Gate 1.8 arm {name}")


def pool_size(arm, budget, optional):
    return min(optional, max(POOL_FLOOR, math.ceil(arm.pool * budget - 1e-9)))


def group_pool(scores, kv_heads, mandatory, size):
    """Per-KV-head candidate pool from Wave rank keys.

    ``scores`` [units, T] int64 Wave rank keys (``-1`` at mandatory tiles).
    Returns int32 ``[kv_heads, size + len(mandatory)]``: the ``size``
    optional tiles with the largest group-max key, then the mandatory tiles.
    """
    units, tiles = scores.shape
    best = scores.view(kv_heads, units // kv_heads, tiles).amax(1)
    top = best.topk(size, dim=1, sorted=True).indices
    must = torch.arange(mandatory.start, mandatory.stop, device=scores.device).expand(kv_heads, -1)
    return torch.cat((top, must), 1).to(torch.int32).contiguous()


def unit_pool(pool_idx, units):
    return pool_idx.long().repeat_interleave(units // pool_idx.shape[0], 0)


@dataclass
class Stats:
    """Score-blind per-request diagnostics."""

    events: dict = field(default_factory=lambda: dict(full=0, pool=0, drift=0, carry=0))
    optional: list = field(default_factory=list)      # per event: (min, mean, max, cap, cap_hits, units)
    diag: list = field(default_factory=list)          # Stage 2A records

    @property
    def refreshes(self):
        return sum(self.events.values())

    def summary(self):
        out = dict(refreshes=self.refreshes, events=dict(self.events))
        if self.optional:
            t = torch.tensor([o[:3] for o in self.optional], dtype=torch.float64)
            hits = sum(o[4] for o in self.optional)
            units = sum(o[5] for o in self.optional)
            out.update(optional_min=float(t[:, 0].min()), optional_mean=float(t[:, 1].mean()),
                       optional_unit_max_mean=float(t[:, 2].mean()), optional_max=float(t[:, 2].max()),
                       cap_hit_unit_rate=hits / max(units, 1),
                       cap_hit_refresh_rate=sum(o[4] > 0 for o in self.optional) / len(self.optional))
        return out


def _probs(log_mass):
    total = log_mass.logsumexp(1, keepdim=True)
    live = torch.isfinite(total)
    return torch.where(live, (log_mass - total.masked_fill(~live, 0)).exp(), torch.zeros_like(log_mass))


class Policy:
    """Per-request policy state. ``kv_heads``: KV heads of the layer (LLaDA 4, DG 2)."""

    def __init__(self, arm, *, kv_heads, record_masks=0, diagnose=False, pool_mults=(2, 4, 8, 16), fused=False):
        self.arm = arm
        self.kv_heads = kv_heads
        # fused=True: ``gate1_8_kernels.select_fused`` (Wave keep maps bit identical to
        # ``wave_select_v2``, unit-tested; Exact Mass by the same keys with lower-tile ties)
        self.fused = fused
        self.record_masks = record_masks
        self.diagnose = diagnose
        self.pool_mults = pool_mults
        self.work = {}
        self.reset_request()

    def reset_request(self):
        self.cycle = {}          # layer -> dict(keep=...) for the current canvas
        self.last = {}           # layer -> latest keep of the current canvas
        self.carried = {}        # layer -> final keep of the previous canvas
        self.pools = {}          # layer -> int32 [HK, M + mandatory]
        self.q1 = {}             # layer -> c = 1 query (drift arms, diagnostics)
        self.diag1 = {}          # layer -> c = 1 diagnostic state
        self.stats = Stats()
        self.masks = []

    def new_canvas(self):
        self.carried = dict(self.last)
        self.cycle.clear()
        self.last.clear()
        self.pools.clear()
        self.q1.clear()
        self.diag1.clear()

    def event(self, layer, call):
        return self.arm.event(call, layer in self.carried)

    # ------------------------------------------------------------------ selection
    def _cap(self, budget, optional):
        return min(optional, max(3, math.ceil(self.arm.cap * budget)))

    def _wave(self, log_mass, mandatory, eps, cap):
        if self.fused:
            from experiments import gate1_8_kernels as k8
            work = k8.SelectWorkspace(log_mass, max(cap, 1))
            keep = k8.select_fused(log_mass, mandatory, eps, cap, workspace=work)
        else:
            work = g.WaveWorkspaceV2.allocate(log_mass, cap)
            keep = g.wave_select_v2(log_mass, mandatory, eps, cap, workspace=work)
        if not log_mass.is_cuda and cap:
            # the CPU selector does not fill the rank keys; mirror ``_rank_v2``
            keys = g._order_keys(_probs(log_mass).amax(-1), log_mass.shape[1])
            keys[:, mandatory.start:mandatory.stop] = -1
            work.scores.copy_(keys)
        return keep, work

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        """Run one event and return ``keep [units, T]``.

        ``discover()`` -> ``[units, T, R]`` exact FP32 log-masses;
        ``pool_discover(pool_idx)`` -> ``[units, M', R]`` over ``pool_idx [HK, M']``;
        ``group_discover(groups)`` -> ``[units, T, R]`` buffer whose rows of the KV heads in
        ``groups`` (int32 device tensor) hold fresh log-masses.
        """
        arm = self.arm
        heads, rows, _ = q.shape
        tiles = g.tile_count(length)
        qb = g.tile_count(rows, g.Q_TILE)
        units = heads * qb
        optional = tiles - len(mandatory)
        eps = arm.eps if arm.eps is not None else eps
        cap = self._cap(budget, optional) if arm.select == "wave" else None
        log_mass = None
        if kind == "carry":
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            prev = self.carried[layer]
            width = min(prev.shape[1], tiles)
            keep[:, :width] = prev[:, :width]
            keep[:, mandatory.start:mandatory.stop] = True
        elif kind == "pool" and layer in self.pools and optional > 0:
            pool_idx = self.pools[layer]
            size = pool_idx.shape[1] - len(mandatory)
            lm = pool_discover(pool_idx)
            keep_c, _ = self._wave(lm, range(size, pool_idx.shape[1]), eps, min(cap, size))
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep.scatter_(1, unit_pool(pool_idx, units), keep_c)
        elif kind == "drift" and layer in self.q1 and optional > 0:
            q1 = self.q1[layer]
            drift = ((q.float() - q1).norm(dim=-1) / q1.norm(dim=-1).clamp_min(1e-6)).mean(-1)      # [H]
            per_group = drift.view(self.kv_heads, -1).mean(1)
            n_sel = max(1, math.ceil(arm.drift_p * self.kv_heads - 1e-9))
            groups = per_group.topk(n_sel).indices.to(torch.int32)
            lm = group_discover(groups)
            per = units // self.kv_heads
            sel = lm.view(self.kv_heads, per, tiles, -1).index_select(0, groups.long()).reshape(n_sel * per, tiles, -1)
            keep_sel, _ = self._wave(sel.contiguous(), mandatory, eps, cap)
            keep = self.last[layer].clone()
            keep.view(self.kv_heads, per, tiles).index_copy_(0, groups.long(), keep_sel.view(n_sel, per, tiles))
        else:
            kind = "full"
            if arm.select == "uniform":
                quota = min(optional, arm.fixed_budget if arm.fixed_budget is not None else
                            math.ceil(arm.budget * budget - 1e-9))
                cap = quota
                if quota >= optional:
                    keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
                else:
                    log_mass = discover()
                    if self.fused:
                        from experiments import gate1_8_kernels as k8
                        keep = k8.select_fused(log_mass, mandatory, 0., quota, fixed=quota)
                    else:
                        keep = Selector("exact_mass_b").select(log_mass, mandatory, quota)
            else:
                log_mass = discover()
                keep, work = self._wave(log_mass, mandatory, eps, cap)
                if arm.rc2 == "pool" and cap > 0:
                    self.pools[layer] = group_pool(work.scores, self.kv_heads, mandatory,
                                                   pool_size(arm, budget, optional))
                if self.diagnose and instrument and cap > 0 and call in (1, 2):
                    self._diagnose_full(layer, call, q, log_mass, keep, work, mandatory, budget, optional, eps, cap)
            if arm.rc2 == "drift" or self.diagnose:
                if layer not in self.q1:
                    self.q1[layer] = q.float().clone()
        self.cycle[layer] = dict(keep=keep, kind=kind)
        self.last[layer] = keep
        if instrument:
            self.stats.events[kind] += 1
            counts = keep[:, :mandatory.start].sum(1).float() if mandatory.start else \
                keep.new_zeros(units, dtype=torch.float)
            self.stats.optional.append((float(counts.min()), float(counts.mean()), float(counts.max()), cap or 0,
                                        int((counts >= cap).sum()) if cap else 0, units))
            if self.record_masks and len(self.masks) < self.record_masks:
                self.masks.append(dict(layer=layer, length=length, m0=mandatory.start, budget=budget, cap=cap,
                                       kind=kind, keep=keep.cpu().clone()))
        return keep

    def merge(self, layer, q, cache, kept_value, kept_lse, scale):
        """Exact BOS-0 fold into the kept partition (Gate 1.7 ``bos_merge_v2`` with no tail)."""
        key = (tuple(q.shape), q.dtype, cache.heads)
        work = self.work.get(key)
        if work is None:
            work = self.work[key] = g.no_tail(g.TailWorkspaceV2.allocate(q, cache.heads, 1))
        return g.bos_merge_v2(q, cache, self.cycle[layer]["keep"], kept_value, kept_lse, scale, work, tail=False)

    # ------------------------------------------------------------------ Stage 2A diagnostics
    def _diagnose_full(self, layer, call, q, log_mass, keep, work, mandatory, budget, optional, eps, cap):
        """Audit-only Call-1 -> Call-2 recall, per-head drift and carry overlap (score-blind)."""
        probs = _probs(log_mass)                                       # [units, T, R]
        units, tiles, _ = log_mass.shape
        m0 = mandatory.start
        record = dict(layer=layer, tiles=tiles, budget=budget, cap=cap, optional=optional)
        if call == 1:
            # Call 1 of the canvas: save pools and the query; measure carried-support overlap.
            pools = {}
            for mult in self.pool_mults:
                size = min(optional, max(POOL_FLOOR, math.ceil(mult * budget - 1e-9)))
                pools[mult] = group_pool(work.scores, self.kv_heads, mandatory, size)
            self.diag1[layer] = dict(pools=pools, keep=keep.clone(), q=q.float().clone())
            if layer in self.carried:
                prev = self.carried[layer]
                carried = torch.zeros_like(keep)
                width = min(prev.shape[1], tiles)
                carried[:, :width] = prev[:, :width]
                carried[:, m0:mandatory.stop] = True
                opt_now = keep[:, :m0]
                inter = (opt_now & carried[:, :m0]).sum()
                mass_c = (probs * carried[..., None]).sum(1)              # [units, R]
                mass_k = (probs * keep[..., None]).sum(1)
                record.update(call=1, carry=dict(
                    kept_optional=int(opt_now.sum()), carried_optional=int(carried[:, :m0].sum()),
                    overlap=int(inter), carried_mass_mean=float(mass_c.mean()),
                    carried_mass_worst=float(mass_c.min()), wave_mass_mean=float(mass_k.mean())))
                self.stats.diag.append(record)
            return
        # Call 2 (rc2 full refresh): recall of Call-1 pools on Call-2 truth, Call-2 support vs Call 1.
        d1 = self.diag1.get(layer)
        if d1 is None:
            return
        q1 = d1["q"]
        drift = ((q.float() - q1).norm(dim=-1) / q1.norm(dim=-1).clamp_min(1e-6)).mean(-1)           # [H]
        opt2 = keep[:, :m0]
        record.update(call=2, drift=[float(x) for x in drift],
                      kept_optional=int(opt2.sum()),
                      c1_support_recall=int((opt2 & d1["keep"][:, :m0]).sum()),
                      c1_kept_optional=int(d1["keep"][:, :m0].sum()),
                      c1_support_mass_mean=float((probs * d1["keep"][..., None]).sum(1).mean()),
                      c1_support_mass_worst=float((probs * d1["keep"][..., None]).sum(1).min()))
        pools = {}
        for mult, pool_idx in d1["pools"].items():
            idx = unit_pool(pool_idx, units)
            member = torch.zeros_like(keep).scatter_(1, idx, True)
            mass = (probs * member[..., None]).sum(1)                     # [units, R]
            size = pool_idx.shape[1] - len(mandatory)
            lm_c = log_mass.gather(1, idx[..., None].expand(-1, -1, log_mass.shape[-1])).contiguous()
            keep_c, _ = self._wave(lm_c, range(size, pool_idx.shape[1]), eps, min(cap, size))
            keep_p = torch.zeros_like(keep).scatter_(1, idx, keep_c)
            pools[str(mult)] = dict(size=size, tile_recall=int((opt2 & member[:, :m0]).sum()),
                                    mass_mean=float(mass.mean()), mass_worst=float(mass.min()),
                                    pool_wave_optional=int(keep_p[:, :m0].sum()),
                                    pool_wave_overlap=int((keep_p[:, :m0] & opt2).sum()),
                                    pool_wave_identical_units=int((keep_p == keep).all(1).sum()),
                                    pool_wave_mass_mean=float((probs * keep_p[..., None]).sum(1).mean()),
                                    full_wave_mass_mean=float((probs * keep[..., None]).sum(1).mean()))
        record["pools"] = pools
        self.stats.diag.append(record)
