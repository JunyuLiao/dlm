"""Gate 1.12 policies: parameter-free convex l2 marginal-residual allocation (L2-MR) with all-row native-FP8
discovery, one unified rule for LLaDA2.2-mini and DiffusionGemma-26B-A4B.

Arms (zero offline epsilon, **no floor**, cap ``2B``, exact ``bos_subtract``, refresh r = 4; the per-layer budget
``B`` comes from the panel's prefix budget exactly as in Gates 1.9-1.11B):

* ``l2u:<cap>``  ``l2_unit``    priority ``p_{u,(r)} R_{u,r}``;
* ``l2x:<cap>``  ``l2_rowmax``  priority ``max_i p_{i,pi(r)} (2 R_{i,r} - p_{i,pi(r)})`` (cummin envelope);
* ``l2m:<cap>``  ``l2_rowmean`` priority ``mean_i p_{i,pi(r)} (2 R_{i,r} - p_{i,pi(r)})`` (cummin envelope).

The global top ``K = U * ceil(b * B)`` priorities per request-layer are kept (cap ``ceil(cap * B)`` per unit);
see ``gate1_12_kernels.select_l2mr``. Options: ``dm=lse|amax`` (all-row FP8 per-tile estimator), ``disc=afp8``
(frozen Gate 1.11 all-row native-FP8 WGMMA discovery, default), ``disc=afp8t0`` (Stage 0 candidate: BOS-excluded
channel scales + exact BF16 tile 0), ``disc=exact`` (exact BF16 discovery, ``dm=lse`` only; diagnostic),
``bos=0|1`` (default 1), ``b=<budget multiplier>``, ``fl=<int>`` (default 0; a positive floor is only the
pre-logged Stage 2 refinement diagnostic). Every other name is parsed by the Gate 1.11 grammar (``f1``, ``fm``,
``sem`` with ``disc=afp8``) and runs through the Gate 1.11 policies unchanged. The live consumer is the inherited
one (exact BOS-0 fold); only the support policy differs between arms.
"""
from dataclasses import asdict, dataclass

import torch

from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_11_policy as p11
from experiments import gate1_12_kernels as k12

SELECT_MODES = {"l2u": "l2_unit", "l2x": "l2_rowmax", "l2m": "l2_rowmean"}
DISCOVERY = ("afp8", "afp8t0", "exact")


@dataclass(frozen=True)
class Arm112(p11.Arm111):
    @property
    def rank(self):
        return SELECT_MODES[self.select] if self.select in SELECT_MODES else super().rank

    @property
    def is_l2(self):
        return self.select in SELECT_MODES

    def describe(self):
        disc = {"afp8": "all-row native FP8 e4m3, single launch (frozen Gate 1.11 kernel)",
                "afp8t0": "all-row native FP8 e4m3, BOS-excluded channel scales + exact BF16 tile 0",
                "exact": "exact BF16 GQA discovery"}[self.disc]
        return dict(asdict(self), gate="1.12", epsilon_used=False, rank=self.rank, discovery=disc,
                    query_subsampling=False, floor_used=int(self.floor) if str(self.floor).isdigit() else self.floor)


def parse_arm112(name):
    """``l2u|l2x|l2m:<cap>[:dm=lse|amax][:disc=afp8|afp8t0|exact][:bos=0|1][:b=<mult>][:fl=<int>]``; any other name
    -> ``gate1_11_policy.parse_arm111`` (Gate 1.11 / 1.10 grammar)."""
    parts = name.split(":")
    if parts[0] not in SELECT_MODES:
        return p11.parse_arm111(name)
    extra = dict(floor="0", disc="afp8")
    for p in parts[1:]:
        if "=" not in p:
            continue
        key, value = p.split("=", 1)
        if key == "disc":
            if value not in DISCOVERY:
                raise KeyError(f"Unknown discovery {value}")
            extra["disc"] = value
        elif key == "dm":
            if value not in ("lse", "amax"):
                raise KeyError(f"Unknown discovery mode {value}")
            extra["dmode"] = value
        elif key == "bos":
            extra["bos"] = bool(int(value))
        elif key == "b":
            extra["budget"] = float(value)
        elif key == "fl":
            if not value.isdigit():
                raise KeyError(f"L2-MR floor must be an integer, got {value}")
            extra["floor"] = value
        else:
            raise KeyError(f"Unknown Gate 1.12 arm option {key}")
    head = [p for p in parts if "=" not in p]
    if len(head) != 2:
        raise KeyError(f"Gate 1.12 arm needs <select>:<cap>, got {name}")
    arm = Arm112(name, select=parts[0], cap=float(head[1]), **extra)
    if arm.disc == "exact" and arm.dmode != "lse":
        raise KeyError("disc=exact is the exact BF16 lse discovery (dm=lse)")
    return arm


def is_gate112(name):
    return name.split(":")[0] in SELECT_MODES or p11.is_gate111(name)


plan = p10.plan


class Policy112(p11.Policy111):
    """LLaDA2.2-mini Gate 1.12 policy (16 heads x 32 rows, 4 KV heads)."""

    def reset_request(self):
        super().reset_request()
        self.f8t0 = {}

    def fp8keys_t0(self, layer, k, upto):
        state = self.f8t0.get(layer)
        if state is None or upto > state.buf.shape[1]:
            old = state
            state = k12.FP8KeysNoBos(k.shape[0], k.shape[1] + 2048, k.shape[2], k.device)
            if old is not None:                         # keep the request's scales and filled prefix
                state.chan.copy_(old.chan)
                state.buf[:, :old.filled].copy_(old.buf[:, :old.filled])
                state.filled = old.filled
            self.f8t0[layer] = state
        return state.extend(k, upto)

    def l2_discovery(self, layer, q, k, length, m0, scale, discover):
        arm = self.arm
        units, tiles = q.shape[0], k10.tile_count(length)
        if arm.disc == "exact":
            return discover()
        lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
        if arm.disc == "afp8":
            f8 = self.fp8keys(layer, k, 64 * m0)
            return k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm, mode=arm.dmode)
        f8 = self.fp8keys_t0(layer, k, 64 * m0)
        return k12.llada_fp8_allrow_discovery_t0(q, k, f8.buf, f8.chan, scale, m0, length, out=lm, mode=arm.dmode)

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if not getattr(arm, "is_l2", False):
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
            log_mass = self.l2_discovery(layer, q, k, length, m0, scale, discover)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k12.select_l2mr(log_mass, mandatory, cap, units * quota, mode=arm.rank, tiles=tiles,
                                   mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                   units_per_kv=units // k.shape[0], workspace=work, floor=floor).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep


class Policy112DG(p11.Policy111DG):
    """DiffusionGemma Gate 1.12 policy (units = 16 heads x Q128 blocks, 2 KV heads, D = 512, scale 1)."""

    def reset_request(self):
        super().reset_request()
        self.f8t0 = {}

    def fp8_state(self, layer, cache, table, m0, device, t0):
        store = self.f8t0 if t0 else self.f8
        cls = k12.FP8KeysNoBos if t0 else k10.FP8Keys
        state = store.get(layer)
        if state is None or 64 * m0 > state.buf.shape[1]:
            old = state
            state = cls(cache.shape[1], 64 * m0 + 4096, 512, device)
            if old is not None:                             # keep the request's scales and filled prefix
                state.chan.copy_(old.chan)
                state.buf[:, :old.filled].copy_(old.buf[:, :old.filled])
                state.filled = old.filled
            store[layer] = state
        return state.extend(cache, 64 * m0, table)

    def l2_discovery(self, layer, q, length, mandatory, discover):
        """(log masses ``[U, W, 128]``, mandatory columns) incl. the bos phantom column when ``bos``."""
        arm = self.arm
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        if arm.disc == "exact":
            lm = discover()
            if arm.bos:
                return k9.bos_phantom(lm, self.bos_logits(q, discover)), range(m0, tiles + 1)
            return lm, mandatory
        cache, table = self.paged(discover)
        state = self.fp8_state(layer, cache, table, m0, q.device, arm.disc == "afp8t0")
        width = tiles + 1 if arm.bos else tiles
        ext = self.work.get(("l2_ext", units, width))
        if ext is None:
            ext = self.work[("l2_ext", units, width)] = torch.empty((units, width, 128), device=q.device)
        disc = k12.dg_fp8_allrow_discovery_t0 if arm.disc == "afp8t0" else k11.dg_fp8_allrow_discovery
        disc(q, cache, table, state.buf, state.chan, m0, length, out=ext, mode=arm.dmode, qh=q.stride(0),
             qr=q.stride(1))
        if arm.bos:
            k11.bos_phantom_inplace(ext, tiles, self.bos_logits(q, discover))
            return ext, range(m0, tiles + 1)
        return ext, mandatory

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        if not getattr(arm, "is_l2", False):
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        quota, cap, floor = plan(arm, budget, m0)
        if m0 == 0:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            cap = 0
        else:
            log_mass, cols = self.l2_discovery(layer, q, length, mandatory, discover)
            work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
            keep = k12.select_l2mr(log_mass, cols, cap, units * quota, mode=arm.rank, tiles=tiles,
                                   mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep
