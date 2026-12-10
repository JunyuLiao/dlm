"""Gate 1.13 policies: first-principles zero-floor, zero-cummin allocation with all-row native-FP8 discovery (frozen
Gate 1.11 ``e4fdf1e8`` kernel, or the Gate 1.13 fast ``lse`` kernel), one unified rule for LLaDA2.2-mini and
DiffusionGemma-26B-A4B.

Arms (zero offline epsilon, cap ``2B``, exact ``bos_subtract``, refresh r = 4, all query rows; the per-layer budget
``B`` comes from the panel's prefix budget exactly as in Gates 1.9-1.12; the global top ``K = U * ceil(b * B)``
priorities per request-layer are kept, cap ``ceil(cap * B)`` per unit, see ``gate1_13_kernels.select_principled``):

* ``geo:<cap>``  ``r1_geo_row``  ``max_i R_{i,r} / sqrt(max(R_{i,0}, 1e-6))``  (zero floor, zero parameters)
* ``geou:<cap>`` ``r1_geo_unit`` ``R_{u,r} / sqrt(max(R_{u,0}, 1e-6))``
* ``rl1:<cap>`` / ``rl1w:<cap>`` ``renorm_l1_unit`` / ``renorm_l1_wrow``  (exact l1 output-distortion barrier)
* ``rl2:<cap>`` / ``rl2w:<cap>`` ``renorm_l2_unit`` / ``renorm_l2_wrow``  (exact squared-l2 output error)
* ``rl15[w]``, ``pw25`` / ``pw75`` (row), ``pwu25`` / ``pwu75`` (unit): pre-logged Wave 2 refinement points only
* ``rel1`` / ``rel2``: ``R1-Rel(0.1 / 0.2)`` diagnostics
* ``gf:<cap>``   ``r1_gf_005``: R1 with the floor(B / 4) floor applied only where ``R_{u,r} > 0.05`` (diagnostic
  mechanism probe; never the paper algorithm unless every first-principles arm fails Stage 2)
* ``fsem:<b>[:n=<tiles>]``: the same-discovery Exact Mass control (top ``ceil(b * B)`` per unit or ``n``) on the
  Gate 1.13 fast ``lse`` discovery (the ``sem:...:disc=afp8`` controls run through the Gate 1.11 policies).

Options: ``dm=lse|amax`` (all-row FP8 per-tile estimator, default ``lse``), ``disc=afp8`` (frozen Gate 1.11 kernel,
default) or ``disc=fast`` (Gate 1.13 fast ``lse`` kernel; ``dm=lse`` only), ``bos=0|1`` (default 1),
``b=<budget multiplier>``. Every other name is parsed by the Gate 1.12 grammar (``l2u|l2x|l2m``, ``f1``, ``fm``,
``sem``) and runs through the Gate 1.12 / 1.11 policies unchanged. The live consumer is the inherited one (exact
BOS-0 fold); only the support policy differs between arms.
"""
from dataclasses import asdict, dataclass, replace

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_policy as p12
from experiments import gate1_13_kernels as k13

FORM_OF = {"geo": "r1_geo_row", "geou": "r1_geo_unit", "rl1": "renorm_l1_unit", "rl1w": "renorm_l1_wrow",
           "rl2": "renorm_l2_unit", "rl2w": "renorm_l2_wrow", "rl15": "renorm_l15_unit", "rl15w": "renorm_l15_wrow",
           "pw25": "r1_pow_row_025", "pw75": "r1_pow_row_075", "pwu25": "r1_pow_unit_025",
           "pwu75": "r1_pow_unit_075", "rel1": "r1_rel_01", "rel2": "r1_rel_02", "gf": "r1_gf_005"}
SHORT_OF = {v: k for k, v in FORM_OF.items()}
FIRST_PRINCIPLES = {"geo", "geou", "rl1", "rl1w", "rl2", "rl2w", "rl15", "rl15w", "pw25", "pw75", "pwu25", "pwu75"}
DISCOVERY = ("afp8", "fast")


@dataclass(frozen=True)
class Arm113(p12.Arm112):
    @property
    def rank(self):
        if self.select in FORM_OF:
            return FORM_OF[self.select]
        if self.select == "fsem":
            return "residual"
        return super().rank

    @property
    def is_l2(self):
        return False

    @property
    def is_principled(self):
        return self.select in FORM_OF

    @property
    def is_fsem(self):
        return self.select == "fsem"

    @property
    def first_principles(self):
        return self.select in FIRST_PRINCIPLES

    def describe(self):
        disc = {"afp8": "all-row native FP8 e4m3, single launch (frozen Gate 1.11 kernel e4fdf1e8)",
                "fast": "all-row native FP8 e4m3, single launch, Gate 1.13 fast lse (lg2.approx + FMA-poly exp2)"}
        return dict(asdict(self), gate="1.13", epsilon_used=False, rank=self.rank,
                    discovery=disc.get(self.disc, self.disc), query_subsampling=False, cummin_used=False,
                    first_principles=self.first_principles,
                    floor_used=("floor(B/4) where R > 0.05" if self.select == "gf" else
                                0 if self.is_principled else self.floor))


def parse_arm113(name):
    """``<form>:<cap>[:dm=lse|amax][:disc=afp8|fast][:bos=0|1][:b=<mult>]`` (``<form>`` in ``FORM_OF``) or
    ``fsem:<b>[:n=<tiles>][:bos=0|1]``; any other name -> ``gate1_12_policy.parse_arm112``."""
    parts = name.split(":")
    head = parts[0]
    if head not in FORM_OF and head != "fsem":
        return p12.parse_arm112(name)
    extra = dict(floor="q" if head == "gf" else "0", disc="fast" if head == "fsem" else "afp8")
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
        elif key == "n" and head == "fsem":
            extra["tiles"] = int(value)
        else:
            raise KeyError(f"Unknown Gate 1.13 arm option {key}")
    pos = [p for p in parts if "=" not in p]
    if len(pos) != 2:
        raise KeyError(f"Gate 1.13 arm needs <form>:<cap> or fsem:<b>, got {name}")
    if head == "fsem":
        arm = Arm113(name, select="fsem", budget=float(pos[1]), **extra)
    else:
        arm = Arm113(name, select=head, cap=float(pos[1]), **extra)
    if arm.disc == "fast" and arm.dmode != "lse":
        raise KeyError("disc=fast is the fast lse discovery (dm=lse)")
    return arm


def is_gate113(name):
    head = name.split(":")[0]
    return head in FORM_OF or head == "fsem" or p12.is_gate112(name)


def plan(arm, budget, optional):
    """(quota, cap, floor): ``fsem`` plans as Sub-EM; principled forms carry floor 0 except ``gf`` (floor(B/4))."""
    if getattr(arm, "select", None) == "fsem":
        return p10.plan(replace(arm, select="sem"), budget, optional)
    return p10.plan(arm, budget, optional)


class Policy113(p12.Policy112):
    """LLaDA2.2-mini Gate 1.13 policy (16 heads x 32 rows, 4 KV heads)."""

    def principled_discovery(self, layer, q, k, length, m0, scale):
        arm = self.arm
        units, tiles = q.shape[0], k10.tile_count(length)
        f8 = self.fp8keys(layer, k, 64 * m0)
        lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
        if arm.disc == "fast":
            if q.is_cuda:
                k13.require_adoption()
            return k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm)
        return k11.llada_fp8_allrow_discovery(q, k, f8.buf, f8.chan, scale, m0, length, out=lm, mode=arm.dmode)

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if not (getattr(arm, "is_principled", False) or getattr(arm, "is_fsem", False)):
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
            log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            if arm.is_fsem:
                keep = k11.select_floored_fast(log_mass, mandatory, cap, 0, floor=0, tiles=tiles,
                                               mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                               units_per_kv=units // k.shape[0], fixed=quota, rank="residual",
                                               workspace=work).clone()
            else:
                keep = k13.select_principled(log_mass, mandatory, cap, units * quota, form=arm.rank, tiles=tiles,
                                             mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                             units_per_kv=units // k.shape[0], workspace=work,
                                             floor=floor).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep


class Policy113DG(p12.Policy112DG):
    """DiffusionGemma Gate 1.13 policy (units = 16 heads x Q128 blocks, 2 KV heads, D = 512, scale 1)."""

    def principled_discovery(self, layer, q, length, mandatory, discover):
        """(log masses ``[U, W, 128]``, mandatory columns) incl. the bos phantom column when ``bos``."""
        arm = self.arm
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        cache, table = self.paged(discover)
        state = self.fp8_state(layer, cache, table, m0, q.device, False)
        width = tiles + 1 if arm.bos else tiles
        ext = self.work.get(("p13_ext", units, width))
        if ext is None:
            ext = self.work[("p13_ext", units, width)] = torch.empty((units, width, 128), device=q.device)
        if arm.disc == "fast":
            if q.is_cuda:
                k13.require_adoption()
            k13.dg_fp8_fast_lse_discovery(q, cache, table, state.buf, state.chan, m0, length, out=ext,
                                          qh=q.stride(0), qr=q.stride(1))
        else:
            k11.dg_fp8_allrow_discovery(q, cache, table, state.buf, state.chan, m0, length, out=ext,
                                        mode=arm.dmode, qh=q.stride(0), qr=q.stride(1))
        if arm.bos:
            k11.bos_phantom_inplace(ext, tiles, self.bos_logits(q, discover))
            return ext, range(m0, tiles + 1)
        return ext, mandatory

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        if not (getattr(arm, "is_principled", False) or getattr(arm, "is_fsem", False)):
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        quota, cap, floor = plan(arm, budget, m0)
        if m0 == 0 or (arm.is_fsem and quota >= m0):
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            cap = 0 if m0 == 0 else cap
        else:
            log_mass, cols = self.principled_discovery(layer, q, length, mandatory, discover)
            work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
            if arm.is_fsem:
                keep = k11.select_floored_fast(log_mass, cols, cap, 0, floor=0, tiles=tiles,
                                               mandatory_tiles=mandatory, fixed=quota, rank="residual",
                                               workspace=work).clone()
            else:
                keep = k13.select_principled(log_mass, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                             mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
        return keep
