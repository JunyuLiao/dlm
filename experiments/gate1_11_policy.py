"""Gate 1.11 policies: floored R1 / floored marginal + bos_subtract with single-launch all-row native-FP8 discovery.

Arms (zero offline epsilon; the per-layer budget ``B`` comes from the panel's prefix budget; ``cap = 2B``):

* ``f1:<cap>``: floored R1 (Gate 1.10): every unit first keeps its top ``floor`` ranked optional tiles, then the
  global top residuals ``R_{u,r} = max_i (1 - p_mand,i - sum_{m<r} p_{i,pi(m)})`` fill the exact budget
  ``K = U * ceil(B)`` (cap per unit). ``fl=q`` floor(B / 4).
* ``fm:<cap>``: floored marginal: the same candidates ranked by the individual tile key ``p_{u,(r)} = max_i
  p_{i,(r)}``; the Gate 1.11 lean selector (no residual pass).
* ``sem:<b>``: same-discovery Exact Mass (top ``ceil(b * B)`` per unit, or ``n=<tiles>``), the Sub-EM control.

``disc=afp8`` is the Gate 1.11 discovery: ALL query rows (LLaDA 32 per head, DiffusionGemma 128 per Q128 unit),
e4m3 keys with fixed first-build per-(KV head, channel) scales, in-CTA per-row query quantization, one launch,
per-tile ``dm=amax|lse``, exact BF16 mandatory tiles. ``disc=exact|fp8`` keep the Gate 1.10 meaning (exact BF16
GQA discovery / Gate 1.10 Q_probe FP8) and run through the Gate 1.10 policy. Refresh at calls 1, 5, 9, ... of
each canvas (r = 4). The live consumer is the inherited one (exact BOS-0 fold); only the support policy differs.
"""
from dataclasses import asdict, dataclass
import math

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11


@dataclass(frozen=True)
class Arm111(p10.Arm110):
    def describe(self):
        return dict(asdict(self), gate="1.11", epsilon_used=False, rank=self.rank,
                    discovery=("all-row native FP8 e4m3, single launch" if self.disc == "afp8" else self.disc))


def parse_arm111(name):
    """Gate 1.10 grammar plus ``disc=afp8`` (all-row FP8)."""
    if "disc=afp8" not in name.split(":"):
        return p10.parse_arm110(name)
    base = p10.parse_arm110(name.replace("disc=afp8", "disc=fp8"))
    fields = {k: v for k, v in asdict(base).items()}
    fields.update(disc="afp8", name=name)
    if base.probe:
        raise KeyError("disc=afp8 uses every query row (no qp=)")
    return Arm111(**fields)


def is_gate111(name):
    return p10.is_gate110(name)


plan = p10.plan


class Policy111(p10.Policy110):
    """LLaDA2.2-mini Gate 1.11 policy (16 heads x 32 rows, 4 KV heads)."""

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if arm.disc != "afp8":
            return super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)
        units = q.shape[0]
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        quota, cap, floor = plan(arm, budget, m0)
        if m0 == 0:
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep[:, mandatory.start:mandatory.stop] = True
            cap = 0
        else:
            f8 = self.fp8keys(layer, k, 64 * m0)
            lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
            log_mass = k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm,
                                                      mode=arm.dmode)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k11.select_floored_fast(
                log_mass, mandatory, cap, 0 if arm.select == "sem" else units * quota, floor=floor, tiles=tiles,
                mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=units // k.shape[0],
                fixed=quota if arm.select == "sem" else None, rank=arm.rank, workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep


class Policy111DG(p10.Policy110DG):
    """DiffusionGemma Gate 1.11 policy (units = 16 heads x Q128 blocks, 2 KV heads, D = 512, scale 1)."""

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        if arm.disc != "afp8":
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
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
            state = self.f8.get(layer)
            if state is None or 64 * m0 > state.buf.shape[1]:
                old = state
                state = k10.FP8Keys(cache.shape[1], 64 * m0 + 4096, 512, q.device)
                if old is not None:                         # keep the request's scales and filled prefix
                    state.chan.copy_(old.chan)
                    state.buf[:, :old.filled].copy_(old.buf[:, :old.filled])
                    state.filled = old.filled
                self.f8[layer] = state
            state.extend(cache, 64 * m0, table)
            width = tiles + 1 if arm.bos else tiles
            ext = self.work.get(("afp8_ext", units, width))
            if ext is None:
                ext = self.work[("afp8_ext", units, width)] = torch.empty((units, width, 128), device=q.device)
            k11.dg_fp8_allrow_discovery(q, cache, table, state.buf, state.chan, m0, length, out=ext,
                                        mode=arm.dmode, qh=q.stride(0), qr=q.stride(1))
            cols = mandatory
            if arm.bos:
                k11.bos_phantom_inplace(ext, tiles, self.bos_logits(q, discover))
                cols = range(mandatory.start, tiles + 1)
            work = k10.FloorWorkspace(units, width, 128, cap, tiles, q.device)
            keep = k11.select_floored_fast(
                ext, cols, cap, 0 if arm.select == "sem" else units * quota, floor=floor, tiles=tiles,
                mandatory_tiles=mandatory, fixed=quota if arm.select == "sem" else None, rank=arm.rank,
                workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep
