"""Gate 1.10 policies: floored R1 + bos_subtract with exact or one-stage native-FP8 Q_probe discovery.

Arms (zero offline epsilon; the per-layer budget ``B`` comes from the panel's prefix budget):

* ``f1:<cap>``: floored R1. Per layer, every unit first keeps its top ``floor`` ranked optional tiles, then the
  global top residuals ``R_{u,r} = max_i (1 - p_mand,i - sum_{m<r} p_{i,pi(m)})`` fill the exact budget
  ``K = U * ceil(b * B)`` (cap ``ceil(cap * B)`` per unit). ``fl=q`` floor(B / 4) (default), ``fl=m``
  max(1, B // 4) for B >= 2, ``fl=<int>``, ``fl=0`` (plain R1, Gate 1.9).
* ``fm:<cap>``: floored marginal top-K (same candidates ranked by the individual tile key ``p_{u,(r)}``).
* ``sem:<b>``: same-discovery Exact Mass (top ``ceil(b * B)`` per unit, or ``n=<tiles>``), the Sub-EM control.

Options: ``disc=exact|fp8`` (Gate 1.8 exact GQA discovery over all 32 rows, or the Gate 1.10 one-stage FP8
Q_probe discovery), ``qp=<rows per unit>`` (LLaDA default 8, DG default 32), ``dm=lse|amax``, ``bos=0|1``,
``b=<budget multiplier>``, ``n=<tiles>`` (sem). Refresh at calls 1, 5, 9, ... of each canvas (r = 4).
The live consumer is the inherited one (exact BOS-0 fold); only the support policy differs between arms.
"""
from dataclasses import asdict, dataclass
import math

import torch

from experiments import gate1_9_policy as p19
from experiments import gate1_10_kernels as k10


@dataclass(frozen=True)
class Arm110:
    name: str
    select: str = "f1"            # f1 | fm | sem
    disc: str = "exact"           # exact | fp8
    cap: float = 2.0
    budget: float = 1.0
    floor: str = "q"              # q | m | <int>
    bos: bool = True
    probe: int = 0                # rows per unit (0: model default)
    dmode: str = "lse"            # lse | amax (fp8 discovery)
    tiles: int = 0                # sem: fixed per-unit quota
    eps: float | None = None      # unused (zero offline epsilon); kept for the inherited harness
    tail: str = "none"
    rc2: str = "off"

    def event(self, call, carried=False):
        return "full" if self.is_refresh(call) else None

    def is_refresh(self, call):
        return call == 1 or (call - 1) % 4 == 0

    @property
    def needs_tail(self):
        return True

    @property
    def rank(self):
        return "marginal" if self.select == "fm" else "residual"

    def describe(self):
        return dict(asdict(self), gate="1.10", epsilon_used=False, rank=self.rank)


def parse_arm110(name):
    parts = name.split(":")
    extra = {}
    for p in parts[1:]:
        if "=" not in p:
            continue
        key, value = p.split("=", 1)
        if key == "disc":
            if value not in ("exact", "fp8"):
                raise KeyError(f"Unknown discovery {value}")
            extra["disc"] = value
        elif key == "qp":
            extra["probe"] = int(value)
        elif key == "dm":
            if value not in ("lse", "amax"):
                raise KeyError(f"Unknown discovery mode {value}")
            extra["dmode"] = value
        elif key == "fl":
            if value not in ("q", "m") and not value.isdigit():
                raise KeyError(f"Unknown floor {value}")
            extra["floor"] = value
        elif key == "bos":
            extra["bos"] = bool(int(value))
        elif key == "b":
            extra["budget"] = float(value)
        elif key == "n":
            extra["tiles"] = int(value)
        else:
            raise KeyError(f"Unknown Gate 1.10 arm option {key}")
    head = [p for p in parts if "=" not in p]
    if head[0] in ("f1", "fm"):
        return Arm110(name, select=head[0], cap=float(head[1]), **extra)
    if head[0] == "sem":
        return Arm110(name, select="sem", budget=float(head[1]), **extra)
    raise KeyError(f"Unknown Gate 1.10 arm {name}")


def is_gate110(name):
    return name.split(":")[0] in ("f1", "fm", "sem")


def plan(arm, budget, optional):
    """(quota, cap, floor) of one refresh: exact per-unit budget, per-unit cap and floor."""
    quota = min(optional, arm.tiles if arm.select == "sem" and arm.tiles else math.ceil(arm.budget * budget - 1e-9))
    if arm.select == "sem":
        return quota, quota, 0
    cap = min(optional, max(3, math.ceil(arm.cap * budget)))
    return quota, cap, min(cap, k10.floor_count(quota, arm.floor if not str(arm.floor).isdigit() else int(arm.floor)))


def _record(policy, layer, length, m0, budget, cap, keep, kind, units, instrument, floor):
    policy.cycle[layer] = dict(keep=keep, kind=kind)
    policy.last[layer] = keep
    if instrument:
        policy.stats.events[kind] += 1
        counts = keep[:, :m0].sum(1).float() if m0 else keep.new_zeros(units, dtype=torch.float)
        policy.stats.optional.append((float(counts.min()), float(counts.mean()), float(counts.max()), cap or 0,
                                      int((counts >= cap).sum()) if cap else 0, units))
        if policy.record_masks and len(policy._cur) < policy.record_masks:
            policy._cur.append(dict(layer=layer, length=length, m0=m0, budget=budget, cap=cap, floor=floor,
                                    kind=kind, keep=keep.cpu().clone()))


class Policy110(p19.Policy19):
    """LLaDA2.2-mini Gate 1.10 policy (16 heads x 32 rows, 4 KV heads)."""

    def reset_request(self):
        super().reset_request()
        self.f8 = {}

    def fp8keys(self, layer, k, upto):
        state = self.f8.get(layer)
        if state is None or upto > state.buf.shape[1]:
            old = state
            state = k10.FP8Keys(k.shape[0], k.shape[1] + 2048, k.shape[2], k.device)
            if old is not None:                         # keep the request's scales and filled prefix
                state.chan.copy_(old.chan)
                state.buf[:, :old.filled].copy_(old.buf[:, :old.filled])
                state.filled = old.filled
            self.f8[layer] = state
        return state.extend(k, upto)

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        units = q.shape[0]
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        quota, cap, floor = plan(arm, budget, m0)
        if m0 == 0:
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep[:, mandatory.start:mandatory.stop] = True
            cap = 0
        else:
            qsel = q
            if arm.disc == "fp8":
                probe = arm.probe or 8
                idx = k10.probe_index(q.shape[1], probe)
                step = idx[1] - idx[0] if probe > 1 else 1
                assert idx == [idx[0] + step * i for i in range(probe)]
                f8 = self.fp8keys(layer, k, 64 * m0)
                work = self._work(("qp", tiles, probe), lambda: k10.QProbeWork(
                    k.shape[0], units // k.shape[0], idx, 1, probe, tiles, q.shape[-1], q.device))
                log_mass = k10.fp8_qprobe_discovery(q, k, f8.buf, f8.chan, scale, m0, length, work=work,
                                                    group=units // k.shape[0], mode=arm.dmode)
                qsel = q[:, idx[0]::step]
            else:
                log_mass = discover()
            work = k10.FloorWorkspace(units, tiles, log_mass.shape[2], cap, tiles, q.device)
            keep = k10.select_floored_r1(
                log_mass, mandatory, cap, 0 if arm.select == "sem" else units * quota, floor=floor, tiles=tiles,
                mandatory_tiles=mandatory, bos=arm.bos, q=qsel, k=k, scale=scale, units_per_kv=units // k.shape[0],
                fixed=quota if arm.select == "sem" else None, rank=arm.rank, workspace=work).clone()
        _record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep


class Policy110DG(p19.Policy19DG):
    """DiffusionGemma Gate 1.10 policy (units = 16 heads x Q128 blocks, 2 KV heads, D = 512, scale 1)."""

    def __init__(self, arm, *, kv_heads=2, record_masks=0, diagnose=False, pool_mults=(), fused=True):
        self._cur, self._prev = [], []
        # the class after Policy19DG in the MRO is the real Gate 1.8 Policy (``p8.Policy`` itself is replaced by a
        # factory function once a Gate 1.9 / 1.10 DG runner is configured)
        super(p19.Policy19DG, self).__init__(arm, kv_heads=kv_heads, record_masks=record_masks, diagnose=False,
                                             fused=True)

    def reset_request(self):
        super().reset_request()
        self.f8 = {}

    @staticmethod
    def paged(discover):
        cells = dict(zip(discover.__code__.co_freevars, (c.cell_contents for c in discover.__closure__ or ())))
        return cells["cache"], cells["table"]

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        heads, rows = q.shape[:2]
        qb = (rows + 127) // 128
        units = heads * qb
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        quota, cap, floor = plan(arm, budget, m0)
        if m0 == 0 or (quota >= m0 and arm.select == "sem"):
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            cap = 0 if m0 == 0 else cap
        else:
            cache, table = self.paged(discover)
            k0 = cache[table[0].long(), :, 0, :512].float()                       # [KV, 512] token 0
            if arm.disc == "fp8":
                probe = arm.probe or 32
                state = self.f8.get(layer)
                if state is None or 64 * m0 > state.buf.shape[1]:
                    state = self.f8[layer] = k10.FP8Keys(cache.shape[1], 64 * m0 + 4096, 512, q.device)
                state.extend(cache, 64 * m0, table)
                key = ("qp", rows, tiles, probe)
                rowidx = k10.unit_probe_rows(rows, probe, 128)
                work = self.work.get(key)
                if work is None:
                    work = self.work[key] = k10.QProbeWork(cache.shape[1], heads // cache.shape[1], rowidx, qb, probe,
                                                           tiles, 512, q.device)
                log_mass = k10.fp8_qprobe_discovery(q, cache, state.buf, state.chan, 1., m0, length, work=work,
                                                    group=heads // cache.shape[1], mode=arm.dmode, table=table,
                                                    qh=q.stride(0), qr=q.stride(1))
                qp = q[:, rowidx]                                                  # [H, QB * probe, 512]
                bos_logit = torch.einsum("hrd,hd->hr", qp.float(), k0.repeat_interleave(heads // k0.shape[0], 0))
                bos_logit = bos_logit.reshape(units, probe)
            else:
                log_mass = discover()
                bos_logit = self.bos_logits(q, discover)
            cols = mandatory
            if arm.bos:
                log_mass = p19.k9.bos_phantom(log_mass, bos_logit)
                cols = range(mandatory.start, tiles + 1)
            work = k10.FloorWorkspace(units, log_mass.shape[1], log_mass.shape[2], cap, tiles, q.device)
            keep = k10.select_floored_r1(
                log_mass, cols, cap, 0 if arm.select == "sem" else units * quota, floor=floor, tiles=tiles,
                mandatory_tiles=mandatory, fixed=quota if arm.select == "sem" else None, rank=arm.rank,
                workspace=work).clone()
        _record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep
