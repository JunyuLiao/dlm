"""Gate 1.11B shared paths and the read-only re-pointing of ``gate1_11_common`` (D-041 single-arm verification).

Gate 1.11B verifies one pre-registered arm, ``f1:2:fl=q:bos=1:disc=afp8:dm=lse``, with the frozen Gate 1.11 code
(``experiments/gate1_11_kernels.py`` sha256 ``e4fdf1e8...``) imported unchanged. No Gate 1.11 file is edited:
importing this module re-points the module-level globals of ``experiments.gate1_11_common`` (``STUDY``, ``LEASE``,
``FIRST_LEASE``, ``PRIVATE_CACHE``, the stage directories, ``WORKER_CUTOFF_HOURS = 3.2``, ``HARD_CAP_HOURS = 3.5``)
at ``results/gate1_11b_verify_f1_lse_20261208/``. Every Gate 1.11 function reads those globals at call time, so
lease clock, cutoff, cache binding and outputs follow the new study. ``configure()`` is idempotent and asserts the
frozen kernel hash.
"""
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KERNEL_FILE = REPO / "experiments/gate1_11_kernels.py"
KERNEL_SHA256 = "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668"
STUDY = REPO / "results/gate1_11b_verify_f1_lse_20261208"
LEASE = STUDY / "reservation/attempt001"
PRIVATE_CACHE = STUDY / "private_cache"
WORKER_CUTOFF_HOURS = 3.2
HARD_CAP_HOURS = 3.5
S0 = STUDY / "stage0_kernel_hygiene/attempt001"
S1 = STUDY / "stage1_verify_accuracy/attempt001"
S2 = STUDY / "stage2_latency_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
G111 = REPO / "results/gate1_11_finalize_fp8_allrow_20261207"

ARM = "f1:2:fl=q:bos=1:disc=afp8:dm=lse"
CONTROL = "sem:1:disc=afp8:dm=lse"
LEAF = ARM.replace(":", "_").replace("=", "-")              # f1_2_fl-q_bos-1_disc-afp8_dm-lse
CONTROL_LEAF = CONTROL.replace(":", "_").replace("=", "-")  # sem_1_disc-afp8_dm-lse

# Exposed development cohorts only (Gate 2 reserves stay sealed; no third model).
LLADA_PANELS = {("humaneval", 50), ("ruler32k", 95), ("ruler32k", 97), ("ruler4k", 95), ("ruler4k", 97)}
DG_PANELS = {("graphwalks45k", 64), ("graphwalks45k", 256), ("humaneval", 50)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_kernel():
    got = sha(KERNEL_FILE)
    if got != KERNEL_SHA256:
        raise AssertionError(f"experiments/gate1_11_kernels.py sha256 {got} != frozen {KERNEL_SHA256}")
    return got


def allowed_arm(name):
    """Only the pre-registered arm and its same-discovery FP8-LSE Sub-EM control (``:n=<tiles>`` for B_lat)."""
    if name in (ARM, CONTROL):
        return True
    prefix = CONTROL + ":n="
    return name.startswith(prefix) and name[len(prefix):].isdigit() and int(name[len(prefix):]) > 0


def check_arms(names):
    bad = [n for n in names if not allowed_arm(n)]
    if bad:
        raise SystemExit(f"Gate 1.11B runs only {ARM} and {CONTROL}[:n=<tiles>]; refused {bad}")


def configure(study=None):
    """Re-point ``experiments.gate1_11_common`` at Gate 1.11B (or ``study`` for CPU tests). Returns the module."""
    from experiments import gate1_11_common as c
    assert_kernel()
    root = Path(study) if study is not None else STUDY
    lease = root / "reservation/attempt001"
    c.STUDY, c.LEASE, c.FIRST_LEASE = root, lease, lease
    c.PRIVATE_CACHE = root / "private_cache"
    c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    # No Gate 1.11 stage directory stays reachable through the shared module.
    c.S1 = root / "stage1_verify_accuracy/attempt001"
    c.S2 = c.S35 = root / "stage2_latency_e2e/attempt001"
    c.S3 = c.S1
    c.FINAL = root / "final_report/attempt001"
    c.gate111b = True
    return c


def preimport():
    """Bind every Gate 1.11 / 1.11B module before an inherited harness swaps the ``experiments`` package."""
    import experiments.gate1_11_common  # noqa: F401
    import experiments.gate1_11_kernels  # noqa: F401
    import experiments.gate1_11_policy  # noqa: F401
    import experiments.gate1_11b_common  # noqa: F401
