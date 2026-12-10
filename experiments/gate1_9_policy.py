"""Gate 1.9 residual-mass budget policies (R1 / R2 / Exact Mass) with exact or sub-linear (A5) discovery.

Selection (zero offline epsilon):

* ``r1``: per layer, the global top-``K`` residuals ``R_{u,r} = max_i (1 - p_mand,i - sum_{m<r} p_{i,pi(m)})``
  with ``K = U * ceil(b * B)`` (``U = 16`` units, ``B`` the panel's prefix budget). Equivalent to the Wave
  rule with an exact per-layer epsilon* (``gate1_9_kernels.residual_select``, unit-tested).
* ``r2``: online cross-layer dual control. A per-request threshold ``lambda`` on the same residuals keeps
  every candidate with ``R > lambda`` (prefix-closed per unit, cap respected); after each layer
  ``lambda <- lambda * exp(eta * (kept_cum - target_cum) / target_cum)`` so the per-step total tracks
  ``20 * K``. ``lambda`` is initialized at the first refresh of a request as layer 0's R1 threshold.
* ``em``: Exact Mass (top-``ceil(b * B)`` tiles per unit by the Wave rank key).

Discovery: ``exact`` (Gate 1.8 GQA exp2 discovery over all tiles) or ``sub`` (A5: A1-FP8 Q-probe amax
coarse rows -> row-normalized top-``M`` pool per KV head, ``M = min(optional, max(32, ceil(pool * B)))``
-> exact discovery on the pool). ``bos`` (bos_subtract) moves token 0's exact probability from tile 0 into
the mandatory mass for ranking/residuals; the consumer's exact BOS-0 fold is unchanged.

Event schedule (call ``c`` of a canvas): ``c = 1, 5, 9, ...`` (r = 4) plus ``c = 2`` with ``rc2=full``.
"""
from dataclasses import asdict, dataclass
import math

import torch

from experiments import gate1_8_policy as p8
from experiments import gate1_9_kernels as k9

SUB_FLOOR = 32
FAST_SELECT = False     # parallel normalise / rank + sort tail for identity-column R1 / EM (set at the Stage 2 freeze)


@dataclass(frozen=True)
class Arm19:
    name: str
    select: str = "r1"            # r1 | r2 | em
    disc: str = "exact"           # exact | sub
    cap: float = 2.0              # k_max = min(optional, max(3, ceil(cap * B))) (r1 / r2)
    budget: float = 1.0           # b: K = U * ceil(b * B) (r1 / r2) or the per-unit quota ceil(b * B) (em)
    pool: float = 4.0             # sub: M = min(optional, max(32, ceil(pool * B)))
    bos: bool = False             # bos_subtract
    rc2: str = "off"              # off (r = 4) | full (+ c = 2)
    eta: float = 0.5              # r2 dual step
    probe: int = 8                # sub: probe query rows per head
    eps: float | None = None      # unused (zero offline epsilon); kept for the inherited harness
    tail: str = "none"            # exact BOS-0 fold in the consumer
    tiles: int = 0                # em: fixed per-unit quota in tiles (``n=<tiles>``; 0 = use ``budget``)

    def event(self, call, carried=False):
        return "full" if self.is_refresh(call) else None

    def is_refresh(self, call):
        return call == 1 or (call == 2 and self.rc2 == "full") or (call - 1) % 4 == 0

    @property
    def needs_tail(self):
        return True

    def describe(self):
        return dict(asdict(self), gate="1.9", epsilon_used=False)


def parse_arm19(name):
    """``r1:<cap>`` / ``r2:<cap>`` / ``em:<b>`` with options ``disc=exact|sub``, ``pool=<m>``, ``bos=0|1``,
    ``rc2=off|full``, ``b=<budget multiplier>``, ``eta=<r2 step>``, ``probe=<rows>``, ``n=<tiles>`` (em: a
    fixed per-unit tile quota, as the Gate 1.8 ``uniform:<tiles>`` latency-matched arms)."""
    parts = name.split(":")
    extra = {}
    for p in parts[1:]:
        if "=" not in p:
            continue
        key, value = p.split("=", 1)
        if key == "disc":
            if value not in ("exact", "sub"):
                raise KeyError(f"Unknown discovery {value}")
            extra["disc"] = value
        elif key == "pool":
            extra["pool"] = float(value)
        elif key == "bos":
            extra["bos"] = bool(int(value))
        elif key == "rc2":
            if value not in ("off", "full"):
                raise KeyError(f"Unknown rc2 mode {value}")
            extra["rc2"] = value
        elif key == "b":
            extra["budget"] = float(value)
        elif key == "eta":
            extra["eta"] = float(value)
        elif key == "probe":
            extra["probe"] = int(value)
        elif key == "n":
            extra["tiles"] = int(value)
        else:
            raise KeyError(f"Unknown Gate 1.9 arm option {key}")
    head = [p for p in parts if "=" not in p]
    if head[0] in ("r1", "r2"):
        return Arm19(name, select=head[0], cap=float(head[1]), **extra)
    if head[0] == "em":
        return Arm19(name, select="em", budget=float(head[1]), **extra)
    raise KeyError(f"Unknown Gate 1.9 arm {name}")


def is_gate19(name):
    return name.split(":")[0] in ("r1", "r2", "em")


def sub_pool_size(arm, budget, optional):
    return min(optional, max(SUB_FLOOR, math.ceil(arm.pool * budget - 1e-9)))


class Policy19(p8.Policy):
    """Per-request Gate 1.9 policy state (LLaDA layout: 16 heads x 32 rows, 4 KV heads)."""

    def __init__(self, arm, *, kv_heads=4, record_masks=0):
        self._cur, self._prev = [], []
        super().__init__(arm, kv_heads=kv_heads, record_masks=record_masks, diagnose=False, fused=True)

    # masks survive one reset so a full-mode clean replay does not discard the audit pass's maps
    @property
    def masks(self):
        return self._cur or self._prev

    @masks.setter
    def masks(self, value):
        self._prev = self._cur
        self._cur = value

    def reset_request(self):
        super().reset_request()
        self.stats.events["sub"] = 0
        self.fp8 = {}             # layer -> [buffer, channel scale, filled tokens]
        self.lam = None           # r2 dual threshold (device scalar)
        self.r2_cum = None        # r2 [kept, target] cumulative (device)
        self.r2_log = []

    def event(self, layer, call):
        return self.arm.event(call)

    def _work(self, key, factory):
        work = self.work.get(key)
        if work is None:
            work = self.work[key] = factory()
        return work

    def _fp8(self, layer, k, upto):
        """FP8 key copy of the committed prefix ``[0, upto)`` (incremental per commit; scales fixed at the
        request's first build)."""
        state = self.fp8.get(layer)
        if state is None:
            buf = torch.empty((k.shape[0], k.shape[1] + 2048, k.shape[2]), dtype=torch.float8_e4m3fn,
                              device=k.device)
            _, scale = k9.fp8_keys(k[:, :upto], out=buf)
            state = self.fp8[layer] = [buf, scale, upto]
        elif upto > state[2]:
            buf, scale, filled = state
            if upto > buf.shape[1]:
                grown = torch.empty((buf.shape[0], k.shape[1] + 2048, buf.shape[2]), dtype=buf.dtype,
                                    device=buf.device)
                grown[:, :filled] = buf[:, :filled]
                state[0] = buf = grown
            seg = buf[:, filled:upto]
            seg.copy_((k[:, filled:upto].float() / scale[:, None, :]).clamp(-448., 448.).to(torch.float8_e4m3fn))
            state[2] = upto
        return state[0], state[1]

    def _r2_commit(self, work, total, cap, tiles, mandatory, units, pool_idx):
        """Threshold commit on the R1 residuals of ``work`` (kernel A output); updates the dual state."""
        res = work.rmat[:, :cap]                                     # [U, cap], -1 where invalid
        flat = res.flatten()
        valid = (flat >= 0).sum()
        if self.lam is None:
            kth = torch.sort(flat, descending=True).values
            idx = (torch.minimum(valid, torch.tensor(max(total, 1), device=flat.device)) - 1).clamp_min(0)
            self.lam = kth[idx].clamp_min(1e-6) * (1 - 1e-6)
            self.r2_cum = torch.zeros(2, device=flat.device, dtype=torch.float64)
        kept = (res > self.lam) & (res >= 0)
        keep = torch.zeros((units, tiles), dtype=torch.bool, device=res.device)
        keep[:, mandatory.start:mandatory.stop] = True
        cols = work.ids[:, :cap].long()
        if pool_idx is not None:
            g = pool_idx.long().repeat_interleave(units // pool_idx.shape[0], 0)
            cols = g.gather(1, cols.clamp(0, g.shape[1] - 1))
        keep.scatter_(1, torch.where(kept, cols, torch.full_like(cols, mandatory.start)), True)
        n = kept.sum()
        self.r2_cum[0] += n
        self.r2_cum[1] += min(total, int(units * cap))
        err = (self.r2_cum[0] - self.r2_cum[1]) / self.r2_cum[1].clamp_min(1.)
        self.lam = (self.lam * torch.exp(self.arm.eta * err)).clamp(1e-6, 1.).float()
        return keep

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover,
                  instrument=True):
        arm = self.arm
        units = q.shape[0]
        tiles = k9.tile_count(length)
        m0 = mandatory.start
        optional = m0
        quota = min(optional, arm.tiles if arm.select == "em" and arm.tiles else math.ceil(arm.budget * budget - 1e-9))
        cap = min(optional, max(3, math.ceil(arm.cap * budget))) if arm.select != "em" else quota
        total = units * quota
        kind = "full"
        if optional == 0:
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep[:, mandatory.start:mandatory.stop] = True
            cap = 0
        else:
            pool_idx = None
            size = sub_pool_size(arm, budget, optional) if arm.disc == "sub" else optional
            if arm.disc == "sub" and size < optional:
                kind = "sub"
                k8buf, chan = self._fp8(layer, k, 64 * m0)
                rows = self._work(("rows", tiles, arm.probe), lambda: torch.empty(
                    (self.kv_heads, tiles, 4 * arm.probe), device=q.device).transpose(1, 2))   # tile-major
                k9.coarse_scores(q, k, k8buf, scale, m0, out=rows, S=64, mode="amax", probe=arm.probe,
                                 chan_scale=chan, rowout=True)
                pool_idx = torch.empty((self.kv_heads, size + 1), device=q.device, dtype=torch.int32)
                k9.topm_rownorm(rows, m0, size, tiles=tiles, out=pool_idx)
                log_mass = pool_discover(pool_idx)
                cols = range(size, size + 1)
            else:
                log_mass = discover()
                cols = mandatory
            capc = min(cap, size)
            work = k9.ResidualWorkspace(units, log_mass.shape[1], log_mass.shape[2], capc, tiles, q.device)
            common = dict(tiles=tiles, mandatory_tiles=mandatory, pool_idx=pool_idx, units_per_group=4,
                          bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=4, workspace=work, fast=FAST_SELECT)
            if arm.select == "em":
                keep = k9.residual_select(log_mass, cols, capc, 0, fixed=quota, **common)
            elif arm.select == "r1":
                keep = k9.residual_select(log_mass, cols, capc, total, **common)
            else:
                if log_mass.is_cuda:
                    k9.residual_select(log_mass, cols, capc, 0, **common)   # kernel A fills work.rmat / ids
                else:                                                         # CPU reference (tests)
                    col_tiles = None if pool_idx is None else pool_idx.long().repeat_interleave(4, 0)
                    bos_logit = None
                    if arm.bos:
                        k0 = k[:, 0].float().repeat_interleave(4, 0)
                        bos_logit = scale * (q.float() * k0[:, None, :]).sum(-1)
                    ids, res = k9.residual_scores_reference(log_mass, cols, capc, col_tiles=col_tiles,
                                                            bos_logit=bos_logit)
                    work.rmat[:, :capc] = res
                    work.ids[:, :capc] = ids.int()
                keep = self._r2_commit(work, total, capc, tiles, mandatory, units, pool_idx)
            keep = keep.clone()
        self.cycle[layer] = dict(keep=keep, kind=kind)
        self.last[layer] = keep
        if instrument:
            self.stats.events[kind] += 1
            counts = keep[:, :m0].sum(1).float() if m0 else keep.new_zeros(units, dtype=torch.float)
            self.stats.optional.append((float(counts.min()), float(counts.mean()), float(counts.max()), cap or 0,
                                        int((counts >= cap).sum()) if cap else 0, units))
            if arm.select == "r2" and self.lam is not None:
                self.r2_log.append(float(self.lam))
            if self.record_masks and len(self._cur) < self.record_masks:
                self._cur.append(dict(layer=layer, length=length, m0=m0, budget=budget, cap=cap, kind=kind,
                                      keep=keep.cpu().clone()))
        return keep


class Policy19DG(p8.Policy):
    """DiffusionGemma Gate 1.9 policy (exact GQA discovery; units = 16 heads x Q128 tiles, 2 KV heads).

    Implements the Gate 1.8 ``Policy.refresh`` interface so the read-only Gate 1.8 DG runtime drives it.
    ``bos`` (bos_subtract for ranking; the consumer's exact BOS-0 fold is unchanged) reads token 0's keys from
    the paged cache and page table captured by the runtime's ``discover`` closure and ranks through
    ``k9.bos_phantom``; ``disc=sub`` is not available on DG.
    """

    def __init__(self, arm, *, kv_heads=2, record_masks=0, diagnose=False, pool_mults=(), fused=True):
        if arm.disc != "exact":
            raise ValueError("DiffusionGemma Gate 1.9 arms use exact discovery")
        self._cur, self._prev = [], []
        super().__init__(arm, kv_heads=kv_heads, record_masks=record_masks, diagnose=False, fused=True)

    masks = Policy19.masks

    def reset_request(self):
        super().reset_request()
        self.lam = None
        self.r2_cum = None
        self.r2_log = []

    def event(self, layer, call):
        return self.arm.event(call)

    _r2_commit = Policy19._r2_commit

    def bos_keys(self, discover):
        """Token 0's keys ``[KV, 512]`` from the runtime's paged cache ``[page, KV head, page token, 512+]``."""
        cells = dict(zip(discover.__code__.co_freevars, (c.cell_contents for c in discover.__closure__ or ())))
        cache, table = cells["cache"], cells["table"]
        return cache[table[0].long(), :, 0, :512]

    def bos_logits(self, q, discover):
        """Exact BOS logits per (unit, row), DG units = head x Q128 block; scale 1 (asserted by the runtime)."""
        heads, rows = q.shape[:2]
        k0 = self.bos_keys(discover).float()
        logit = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(heads // k0.shape[0], 0))
        blocks = (rows + 127) // 128
        out = torch.full((heads, blocks * 128), -float("inf"), device=q.device)
        out[:, :rows] = logit
        return out.view(heads * blocks, 128)

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k9.tile_count(length)
        optional = mandatory.start
        quota = min(optional, arm.tiles if arm.select == "em" and arm.tiles else math.ceil(arm.budget * budget - 1e-9))
        cap = min(optional, max(3, math.ceil(arm.cap * budget))) if arm.select != "em" else quota
        total = units * quota
        if optional == 0 or quota >= optional and arm.select == "em":
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            if optional == 0:
                cap = 0
        else:
            log_mass = discover()
            cols = mandatory
            if arm.bos:
                log_mass = k9.bos_phantom(log_mass, self.bos_logits(q, discover))
                cols = range(mandatory.start, tiles + 1)
            work = k9.ResidualWorkspace(units, log_mass.shape[1], log_mass.shape[2], cap, tiles, q.device)
            common = dict(tiles=tiles, mandatory_tiles=mandatory, units_per_group=units // self.kv_heads,
                          workspace=work, fast=FAST_SELECT)
            if arm.select == "em":
                keep = k9.residual_select(log_mass, cols, cap, 0, fixed=quota, **common)
            elif arm.select == "r1":
                keep = k9.residual_select(log_mass, cols, cap, total, **common)
            else:
                if log_mass.is_cuda:
                    k9.residual_select(log_mass, cols, cap, 0, **common)
                else:
                    ids, res = k9.residual_scores_reference(log_mass, cols, cap)
                    work.rmat[:, :cap] = res
                    work.ids[:, :cap] = ids.int()
                keep = self._r2_commit(work, total, cap, tiles, mandatory, units, None)
            keep = keep.clone()
        self.cycle[layer] = dict(keep=keep, kind="full")
        self.last[layer] = keep
        if instrument:
            self.stats.events["full"] += 1
            m0 = mandatory.start
            counts = keep[:, :m0].sum(1).float() if m0 else keep.new_zeros(units, dtype=torch.float)
            self.stats.optional.append((float(counts.min()), float(counts.mean()), float(counts.max()), cap or 0,
                                        int((counts >= cap).sum()) if cap else 0, units))
            if arm.select == "r2" and self.lam is not None:
                self.r2_log.append(float(self.lam))
            if self.record_masks and len(self._cur) < self.record_masks:
                self._cur.append(dict(layer=layer, length=length, m0=m0, budget=budget, cap=cap, kind="full",
                                      keep=keep.cpu().clone()))
        return keep
