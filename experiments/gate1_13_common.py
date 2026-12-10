"""Gate 1.13 shared paths, lease clock and the read-only re-pointing of ``gate1_11_common`` (D-045).

Gate 1.13 screens first-principles zero-floor, zero-cummin allocators (``R1-Geo``, ``Renorm-L1``, ``Renorm-L2``; the
diagnostic mechanism probe ``r1_gf_005``) and an optional fast Hopper ``lse`` discovery across LLaDA2.2-mini and
DiffusionGemma-26B-A4B. All outputs live under ``results/gate1_13_principled_alloc_fast_lse_20261208/``. The frozen
Gate 1.11 code (``experiments/gate1_11_kernels.py`` sha256 ``e4fdf1e8...``) and the Gate 1.7-1.12 modules are imported
unchanged; ``configure()`` re-points the module-level globals of ``experiments.gate1_11_common`` (``STUDY``,
``LEASE``, ``FIRST_LEASE``, ``PRIVATE_CACHE``, stage directories, cutoff and cap) at this study, exactly as Gates
1.11B / 1.12 did, so the lease clock, cutoff, cache binding and outputs of every reused function follow Gate 1.13.
Workers stop at the strict 11.5 GPU-hour cutoff from the lease start (or once ``release_requested.json`` exists);
the lease is released and verified before 12.0 GPU-hours.
"""
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208"
LEASE = STUDY / "reservation/attempt001"
PRIVATE_CACHE = STUDY / "private_cache"
WORKER_CUTOFF_HOURS = 11.5
HARD_CAP_HOURS = 12.0
S0 = STUDY / "stage0_forensic/attempt001"
S1 = STUDY / "stage1_kernels/attempt001"
S2 = STUDY / "stage2_screen/attempt001"
S3 = STUDY / "stage3_full_verify/attempt001"
S4 = STUDY / "stage4_latency_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
G111_KERNEL = REPO / "experiments/gate1_11_kernels.py"
G111_KERNEL_SHA256 = "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668"
G111 = REPO / "results/gate1_11_finalize_fp8_allrow_20261207"
G111B = REPO / "results/gate1_11b_verify_f1_lse_20261208"
G112 = REPO / "results/gate1_12_l2mr_lossless_20261208"
G19 = REPO / "results/gate1_9_sublinear_rmass_20261206"

# Exposed development cohorts only (Gate 2 reserves stay sealed; no third model).
LLADA_PANELS = {("humaneval", 35), ("humaneval", 50), ("ruler32k", 90), ("ruler32k", 95), ("ruler32k", 97),
                ("ruler4k", 95), ("ruler4k", 97)}
DG_PANELS = {("graphwalks45k", 64), ("graphwalks45k", 256), ("humaneval", 50)}
# Gate 1.11B frozen arm: the Stage 0 snapshot driver (its trajectories are the published Gate 1.11B ones)
DRIVER_ARM = "f1:2:fl=q:bos=1:disc=afp8:dm=lse"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_g111_kernel():
    got = sha(G111_KERNEL)
    if got != G111_KERNEL_SHA256:
        raise AssertionError(f"experiments/gate1_11_kernels.py sha256 {got} != frozen {G111_KERNEL_SHA256}")
    return got


def configure(study=None):
    """Re-point ``experiments.gate1_11_common`` at Gate 1.13 (or ``study`` for CPU tests). Returns the module."""
    from experiments import gate1_11_common as c
    assert_g111_kernel()
    root = Path(study) if study is not None else STUDY
    lease = root / "reservation/attempt001"
    c.STUDY, c.LEASE, c.FIRST_LEASE = root, lease, lease
    c.PRIVATE_CACHE = root / "private_cache"
    c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    c.S1 = root / "stage1_kernels/attempt001"
    c.S2 = root / "stage2_screen/attempt001"
    c.S3 = root / "stage3_full_verify/attempt001"
    c.S35 = root / "stage4_latency_e2e/attempt001"
    c.FINAL = root / "final_report/attempt001"
    c.gate113 = True
    adoption = root / "stage1_kernels/attempt001/fast_lse_adoption.json"
    if adoption.exists():
        from experiments import gate1_13_kernels as k13
        k13.install_adoption(adoption)
    return c


def preimport():
    """Bind every Gate 1.8-1.13 module before an inherited harness swaps the ``experiments`` package."""
    import experiments.gate1_5b_jdtc_kernels  # noqa: F401
    import experiments.gate1_7_dllm_kernels  # noqa: F401
    import experiments.gate1_8_kernels  # noqa: F401
    import experiments.gate1_8_policy  # noqa: F401
    import experiments.gate1_9_kernels  # noqa: F401
    import experiments.gate1_9_policy  # noqa: F401
    import experiments.gate1_10_kernels  # noqa: F401
    import experiments.gate1_10_policy  # noqa: F401
    import experiments.gate1_11_common  # noqa: F401
    import experiments.gate1_11_kernels  # noqa: F401
    import experiments.gate1_11_policy  # noqa: F401
    import experiments.gate1_12_common  # noqa: F401
    import experiments.gate1_12_kernels  # noqa: F401
    import experiments.gate1_12_policy  # noqa: F401
    import experiments.gate1_13_common  # noqa: F401
    import experiments.gate1_13_kernels  # noqa: F401
    import experiments.gate1_13_policy  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
