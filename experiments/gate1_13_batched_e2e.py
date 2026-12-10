"""Gate 1.13 Stage 4 full 20-layer CUDA-graphed batched LLaDA2.2-mini decode step: the frozen Gate 1.11 engine
(``gate1_11_batched_e2e``, imported read-only; itself on the Gate 1.10 engine) with the frozen Gate 1.13 winner on
refresh steps.

In this process only (no file is modified):
* ``gate1_11_policy.parse_arm111`` / ``plan`` -> the Gate 1.13 grammar / plan (principled forms: zero floor except
  ``r1_gf_005``, cap 2B); the engine's assertion ``disc == "afp8"`` sees the arm with ``disc`` set to ``afp8``;
* ``gate1_11_kernels.select_floored_fast(..., rank=<principled form>)`` -> ``gate1_13_kernels.select_principled``
  (every other rank, ``fixed`` Exact Mass and the canonical EM@2B chain are untouched);
* with ``disc=fast`` only: ``gate1_11_kernels.llada_fp8_allrow_discovery`` -> the adopted Gate 1.13 fast ``lse``
  discovery (``mode`` must be ``lse``).
The study / lease / cutoff globals point at Gate 1.13. ``gate113_e2e_receipt.json`` records the routing and the
Gate 1.13 source hashes next to the engine's ``batched_e2e_verify.json``.

Usage (host execution through ``scripts/gpu_reservation.py exec``)::

    gate1_13_batched_e2e.py <output> --arm geo:2:dm=lse --skip 0.95 --winner-leaf <leaf> --skip-parity \
        --configs 1x32768 4x32768 8x32768 4x65536 8x65536 1x131072 4x131072
"""
import dataclasses
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
SOURCES = ("experiments/gate1_13_batched_e2e.py", "experiments/gate1_13_kernels.py", "experiments/gate1_13_policy.py",
           "experiments/gate1_13_common.py", "experiments/gate1_11_batched_e2e.py",
           "experiments/gate1_10_batched_e2e.py", "experiments/gate1_11_kernels.py", "experiments/gate1_10_kernels.py",
           "experiments/gate1_8_kernels.py")


def install(arm_name):
    """Route the Gate 1.11 engine's method chain to the Gate 1.13 winner (this process only)."""
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_11_policy as p11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    arm = p13.parse_arm113(arm_name)
    if not getattr(arm, "is_principled", False):
        raise SystemExit(f"Gate 1.13 E2E times the frozen principled winner only; refused {arm_name}")
    if arm.disc not in ("afp8", "fast") or arm.dmode != "lse":
        raise SystemExit("Gate 1.13 E2E needs all-row FP8 lse discovery")
    fast = arm.disc == "fast"
    if fast:
        k13.require_adoption()
    original_select = k11.select_floored_fast
    original_disc = k11.llada_fp8_allrow_discovery
    forms = set(k13.FORMS)

    def select_any(log_mass, mandatory_cols, cap, total, *, rank="residual", fixed=None, floor=0, **kw):
        if rank in forms and fixed is None:
            kw.pop("commit_sort", None)
            return k13.select_principled(log_mass, mandatory_cols, cap, total, form=rank, floor=floor, **kw)
        return original_select(log_mass, mandatory_cols, cap, total, rank=rank, fixed=fixed, floor=floor, **kw)

    def disc_fast(q, k, k8, chan, scale, m0, length, *, out=None, mode="amax", cfg=None):
        if mode != "lse":
            return original_disc(q, k, k8, chan, scale, m0, length, out=out, mode=mode, cfg=cfg)
        return k13.llada_fp8_fast_lse_discovery(q, k, k8, chan, scale, m0, length, out=out)

    original_parse = p11.parse_arm111

    def parse_any(name):
        # Gate 1.13 heads parse with the Gate 1.13 grammar; every other name (EM / Sub-EM / f1 ...) goes to the
        # original Gate 1.11 parser (the Gate 1.12 fallback would re-enter this patched function).
        if name.split(":")[0] not in p13.FORM_OF:
            return original_parse(name)
        a = p13.parse_arm113(name)
        return dataclasses.replace(a, disc="afp8") if a.disc == "fast" else a
    k11.select_floored_fast = select_any
    p11.parse_arm111 = parse_any
    p11.plan = p13.plan
    if fast:
        k11.llada_fp8_allrow_discovery = disc_fast
    return arm, dict(
        arm=arm_name, rank=arm.rank, dmode=arm.dmode, disc=arm.disc, floor=arm.floor, cap=arm.cap,
        fast_lse=dict(adopted=bool(k13.ADOPTION and k13.ADOPTION.get("adopted")), numerics=dict(k13.FAST_NUMERICS))
        if fast else None,
        routing={"gate1_11_policy.parse_arm111": "gate1_13_policy.parse_arm113",
                 "gate1_11_policy.plan": "gate1_13_policy.plan",
                 "gate1_11_kernels.select_floored_fast[rank in principled forms, fixed is None]":
                     "gate1_13_kernels.select_principled",
                 **({"gate1_11_kernels.llada_fp8_allrow_discovery[mode=lse]":
                     "gate1_13_kernels.llada_fp8_fast_lse_discovery"} if fast else {})})


def main():
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--skip", type=float, default=0.95)
    known, _ = parser.parse_known_args(sys.argv[1:])
    if known.skip not in (0.90, 0.95):
        raise SystemExit("Gate 1.13 E2E runs at 95% and 90% physical skip")
    from experiments import gate1_13_common as g13
    c = g13.configure()
    g13.preimport()
    arm, routing = install(known.arm)
    out = known.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(routing, skip=known.skip, argv=sys.argv[1:], status="started",
                   source_sha256={p: c.sha(REPO / p) for p in SOURCES})
    (out / "gate113_e2e_receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    from experiments import gate1_11_batched_e2e as e2e
    e2e.main()                                             # writes batched_e2e_verify.json and exits the process


if __name__ == "__main__":
    main()
