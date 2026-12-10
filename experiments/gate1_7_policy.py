"""Gate 1.7 arm policies shared by the LLaDA and DiffusionGemma runners.

A policy turns refresh-time discovery log-masses into a Q128 x KV64 support
map plus a static omitted-tail summary, and merges every call's kept FA4
partition with that tail and the exact BOS-0 logit. The model runners own
discovery, FA4 packing and the native sampler; they call ``refresh`` on
refresh calls (every r=4 calls of a canvas) and ``merge`` on every call.

Selection families:
  wave     frozen Wave-JTC rule (worst-row cumulative mass, eps, cap)
  uniform  Exact Mass: per-unit top-B by worst-row mass
  budget   zero-calibration exact budget: global top-(U*B) (unit, tile)
           pairs by a dimensionless score, at most cap per unit
Tails: jensen, exact_lse, estra_var, none (BOS-0 only), flashblock (exact
residual oracle), plain (no LSE, no merge, no BOS: pure pruning).
"""
from dataclasses import asdict, dataclass, field
import math

import torch

from experiments import gate1_7_dllm_kernels as g
from experiments.gate1_bvsa_selectors import Selector


@dataclass(frozen=True)
class Arm:
    name: str
    select: str = "wave"           # wave | uniform | budget
    tail: str = "jensen"           # jensen | exact_lse | estra_var | none | flashblock | plain
    eps: float | None = None       # wave tolerance (None -> frozen cell value)
    cap: float = 2.0               # k_max = min(optional, max(3, ceil(cap * B_ref)))
    budget: float = 1.0            # uniform/budget optional quota multiplier of B_ref
    score: str = "mass"            # budget score: mass | a0 | a1 | a2
    aggregate: str = "max"         # row aggregation for budget scores
    committed_weight: float | None = None   # Idea B1: None = all rows drive selection; 0 = only [MASK] rows
    fixed_budget: int | None = None          # explicit uniform optional budget (B_lat)
    refresh_at: tuple = ()                   # Idea B3: extra refresh calls within a canvas (e.g. (2,))

    def is_refresh(self, call_in_canvas):
        """r=4 cycle (calls 1, 5, 9, ...) plus any commit-synchronized extra refresh calls."""
        return (call_in_canvas - 1) % 4 == 0 or call_in_canvas in self.refresh_at

    @property
    def needs_tail(self):
        return self.tail != "plain"

    def describe(self):
        return asdict(self)


ARMS = {a.name: a for a in (
    # Stage 1 attribution / prior-art arms (frozen eps and cap)
    Arm("wave_static_bos0_v2", tail="jensen"),
    Arm("wave_qk_bos0", tail="none"),
    Arm("wave_exact_lse_tail_bos0", tail="exact_lse"),
    Arm("wave_estra_var_tail_bos0", tail="estra_var"),
    Arm("flashblock_exact_res_bos0", tail="flashblock"),
    Arm("exact_mass_b_r4", select="uniform", tail="plain"),
    Arm("exact_mass_2b_r4", select="uniform", tail="plain", budget=2.0),
)}


def register(arm):
    ARMS[arm.name] = arm
    return arm


def parse_arm(name):
    """Named arm, or a structured exploration name.

    ``budget:<score>:<cap>:<tail>[:agg][:cw<w>][:rc<k>]`` e.g. ``budget:a0:2:jensen``;
    ``:rc2`` adds a commit-synchronized refresh at call 2 of every canvas (Idea B3);
    ``uniform:<B>:<tail>`` for a fixed uniform budget; ``uniformx:<m>:<tail>`` for ceil(m * B_ref);
    ``wave:<eps>:<cap>:<tail>[:cw<w>]``.
    """
    if name in ARMS:
        return ARMS[name]
    parts = name.split(":")
    extra = {}
    for p in parts[1:]:
        if p.startswith("cw"):
            extra["committed_weight"] = float(p[2:])
        if p.startswith("rc"):
            extra["refresh_at"] = tuple(int(x) for x in p[2:].split("+"))
    parts = [p for p in parts if not p.startswith(("cw", "rc"))]
    if parts[0] == "budget":
        score, cap, tail = parts[1], float(parts[2]), parts[3]
        agg = parts[4] if len(parts) > 4 else "max"
        return register(Arm(name, select="budget", tail=tail, cap=cap, score=score, aggregate=agg, **extra))
    if parts[0] == "uniform":
        return register(Arm(name, select="uniform", tail=parts[2], fixed_budget=int(parts[1]), **extra))
    if parts[0] == "uniformx":
        # Exact Mass at ceil(m * B_ref) optional tiles per unit (e.g. latency-matched B_lat = m * B)
        return register(Arm(name, select="uniform", tail=parts[2], budget=float(parts[1]), **extra))
    if parts[0] == "wave":
        eps = None if parts[1] == "frozen" else float(parts[1])
        return register(Arm(name, select="wave", eps=eps, cap=float(parts[2]), tail=parts[3], **extra))
    raise KeyError(f"Unknown Gate 1.7 arm {name}")


@dataclass
class Stats:
    """Score-blind per-request diagnostics (refresh-level)."""

    refreshes: int = 0
    optional: list = field(default_factory=list)      # per refresh: (min, mean, max, cap, cap_hits, units)
    committed_rows: list = field(default_factory=list)  # per refresh: (call_in_canvas, committed rows, rows)

    def summary(self):
        if not self.optional:
            return dict(refreshes=self.refreshes)
        t = torch.tensor([o[:3] for o in self.optional], dtype=torch.float64)
        hits = sum(o[4] for o in self.optional)
        units = sum(o[5] for o in self.optional)
        out = dict(refreshes=self.refreshes, optional_min=float(t[:, 0].min()), optional_mean=float(t[:, 1].mean()),
                   optional_unit_max_mean=float(t[:, 2].mean()), optional_max=float(t[:, 2].max()),
                   max_over_mean_mean=float((t[:, 2] / t[:, 1].clamp_min(1e-9)).mean()),
                   cap_hit_unit_rate=hits / max(units, 1),
                   cap_hit_refresh_rate=sum(o[4] > 0 for o in self.optional) / len(self.optional))
        if self.committed_rows:
            c = self.committed_rows
            later = [x for x in c if x[0] > 1]
            out.update(refresh_after_first_call_fraction=len(later) / len(c),
                       committed_row_fraction_later=(sum(x[1] for x in later) / max(sum(x[2] for x in later), 1)))
        return out


class Policy:
    def __init__(self, arm, *, kv_heads, capacity_tiles, scale_name="model", record_masks=0):
        self.arm = arm
        self.kv_heads = kv_heads
        self.capacity = capacity_tiles
        self.staging = g.Staging()
        self.committed = {}
        self.cycle = {}
        self.stats = Stats()
        self.record_masks = record_masks
        self.masks = []
        self.timing = None
        # Latency benchmark only: run the arm's full selection, then substitute a
        # recorded real keep map so FA4/tail/merge cost reflects real support.
        self.force_keep = None

    # lifecycle -----------------------------------------------------------
    def reset_request(self):
        self.committed.clear()
        self.cycle.clear()
        self.stats = Stats()
        self.masks = []

    def new_canvas(self):
        self.cycle.clear()

    # selection -----------------------------------------------------------
    def _cap(self, budget, optional):
        return min(optional, max(3, math.ceil(self.arm.cap * budget)))

    def _scores(self, log_mass, q, meta, cache, mandatory, scale, l0, work, heads, rows):
        """[units, T] budget-selection scores; also leaves q.k_bar in work.logits."""
        kind = self.arm.score
        probs = g.row_probabilities(log_mass, l0, heads, rows)
        if kind == "mass":
            errors = probs
        else:
            grouped = self.staging.grouped(q, self.kv_heads)
            g._matmul_f32(grouped, meta.key.transpose(1, 2), out=work.logits)
            a = work.logits.view(heads, rows, -1) * scale + meta.count.float().log()
            r = log_mass.shape[-1]
            a = g.unit_layout(a, heads, rows, r)
            lm = log_mass.clone()
            lm[:, 0] = g.unit_layout(l0.view(heads, rows, 1), heads, rows, r)[:, 0]
            gamma = g.clamped_gamma(a, lm)
            group = heads // self.kv_heads
            per_unit = lambda x: x.repeat_interleave(group * (log_mass.shape[0] // heads), 0)
            extra = {}
            if kind in ("a1", "a2"):
                extra["v_norm"] = per_unit(meta.v_norm)
                extra["v_rad"] = per_unit(meta.v_rad)
                extra["v_std"] = per_unit(meta.v_std)
            if kind == "a2":
                # zero-read directional deviation ||o_coarse - v_bar_j|| with o_coarse = sum_j p_ij v_bar_j
                p_rows = g.per_row_log_mass(probs.clamp_min(1e-38).log(), heads, rows).exp()
                p_rows = p_rows.reshape(self.kv_heads, group * rows, -1)
                vbar = meta.value.float()
                coarse = torch.bmm(p_rows, vbar)                                   # [kv, G*rows, D]
                dot = torch.bmm(coarse, vbar.transpose(1, 2))                      # [kv, G*rows, T]
                vn2 = vbar.square().sum(-1)[:, None, :]
                d2 = (coarse.square().sum(-1, keepdim=True) - 2 * dot + vn2).clamp_min(0)
                extra["distance"] = g.unit_layout(d2.sqrt().view(heads, rows, -1), heads, rows, r)
            errors = g.compensability_errors(kind, probs, gamma, **extra)
        return g.unit_scores(errors, mandatory, aggregate=self.arm.aggregate)

    def refresh(self, layer, q, cache, length, mandatory, budget, scale, discover, *, eps=None,
                committed_rows=None, call_in_canvas=1, instrument=True):
        """Return (keep, entry). ``discover()`` yields [H*QB, T, R] FP32 log-masses."""
        arm = self.arm
        heads, rows, dim = q.shape
        tiles = g.tile_count(length)
        optional = tiles - len(mandatory)
        units = heads * g.tile_count(rows, g.Q_TILE)
        quota = min(optional, arm.fixed_budget if arm.fixed_budget is not None else
                    math.ceil(arm.budget * budget - 1e-9))
        log_mass = None
        if arm.select == "uniform" and quota >= optional:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
        else:
            log_mass = discover()
        meta = None
        if arm.tail in ("jensen", "exact_lse", "estra_var") or arm.score in ("a0", "a1", "a2"):
            if layer not in self.committed:
                self.committed[layer] = g.CommittedV2(cache, self.capacity, key_variance=arm.tail == "estra_var")
            meta = self.committed[layer].extend(cache, length, mandatory.start, tiles)
        work = g.TailWorkspaceV2.allocate(q, self.kv_heads, tiles) if arm.needs_tail else None
        l0 = None
        needs_l0 = arm.tail in ("exact_lse", "estra_var") or (arm.select == "budget" and arm.score != "mass") \
            or arm.select == "budget"
        if log_mass is not None and needs_l0:
            l0 = g.tile0_nobos_log_mass(self.staging.grouped(q, self.kv_heads), cache, scale, length)
        logits_ready = False
        select_mass = log_mass
        if log_mass is not None and arm.committed_weight is not None and committed_rows is not None:
            # Idea B1: committed rows (weight 0) do not drive selection; [MASK] rows do.
            # Sync-free: if no [MASK] row remains, every row drives selection.
            masked = ~committed_rows                                    # [rows] bool
            drive = masked | ~masked.any()
            live = g.unit_layout(drive.float().view(1, rows, 1).expand(heads, rows, 1),
                                 heads, rows, log_mass.shape[-1])[:, 0] > 0   # [units, R]
            select_mass = log_mass.masked_fill(~live[:, None, :], -math.inf).contiguous()
        if arm.select == "wave":
            cap = self._cap(budget, optional)
            keep = g.wave_select_v2(select_mass, mandatory, arm.eps if arm.eps is not None else eps, cap)
        elif arm.select == "uniform":
            if log_mass is not None:
                keep = Selector("exact_mass_b").select(select_mass, mandatory, quota)
            cap = quota
        else:
            cap = self._cap(budget, optional)
            scores = self._scores(select_mass, q, meta, cache, mandatory, scale, l0, work, heads, rows)
            logits_ready = arm.score != "mass"
            keep = g.budget_select(scores, mandatory, units * min(budget, optional), cap)
        if self.force_keep is not None:
            keep = self.force_keep
        # diagnostics (score-blind; audit passes only, never in clean timed replays)
        if instrument:
            self.stats.refreshes += 1
            counts = keep[:, :mandatory.start].sum(1) if mandatory.start else keep.new_zeros(units, dtype=torch.long)
            counts = counts.float()
            self.stats.optional.append((float(counts.min()), float(counts.mean()), float(counts.max()), cap,
                                        int((counts >= cap).sum()) if cap else 0, units))
            if committed_rows is not None:
                self.stats.committed_rows.append((call_in_canvas, int(committed_rows.sum()), rows))
        if instrument and self.record_masks and len(self.masks) < self.record_masks:
            self.masks.append(dict(layer=layer, length=length, m0=mandatory.start, budget=budget, cap=cap,
                                   keep=keep.cpu().clone()))
        # tail
        if work is not None:
            if arm.tail == "none":
                g.no_tail(work)
            elif arm.tail == "flashblock":
                g.exact_omitted_residual(q, cache, keep, scale, length, work)
            else:
                g.tail_summary_v2(q, meta, keep, scale, work, self.staging, mode=arm.tail, log_mass=log_mass,
                                  l0=l0, logits_ready=logits_ready and arm.tail != "exact_lse")
        entry = dict(keep=keep, work=work)
        self.cycle[layer] = entry
        return keep, entry

    def merge(self, layer, q, cache, kept_value, kept_lse, scale):
        entry = self.cycle[layer]
        return g.bos_merge_v2(q, cache, entry["keep"], kept_value, kept_lse, scale, entry["work"],
                              tail=self.arm.tail not in ("none",))
