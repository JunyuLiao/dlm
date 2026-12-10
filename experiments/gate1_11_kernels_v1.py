"""Gate 1.11 all-row FP8 discovery kernels, revision v1 (frozen reference; not used by any policy).

v1 is the revision that ran the Stage 1 kernel tests try003 (``kernel_tests_try003_staged_unpipelined.txt``) and
Stage 2 job 100 (DG GW-45K B = 256, fm / amax). Reconstructed by exact reverse edits of the v2 source in
``gate1_11_kernels.py``: every tensor stride is ``do_not_specialize`` (which left the key stream without cp.async
pipelining) and the mandatory loops are plain ``range``; the bodies are otherwise the v1 bodies (DG: four chained
128-channel FP8 dots per key tile). ``tests/test_gate1_11_kernels.py`` launches these through the v2 wrappers with
the v1 default configs and asserts bitwise-equal outputs.
"""
import triton
import triton.language as tl

V1_DG_CFG = dict(tpp=64, tpi=2, warps=8, stages=2, rows=16)         # v1 DG_TABLE entry (<= 1024 tiles)
V1_DG_CFG_LONG = dict(tpp=128, tpi=2, warps=8, stages=3, rows=16)   # v1 DG_CFG (> 1024 tiles)


@triton.jit(do_not_specialize=["L", "M0", "T", "TPP", "NCH", "QH", "QR", "KH", "KT", "K8H", "K8T", "CS", "OH",
                               "SCALE2"])
def _llada_allrow_v1(Q, K, K8, Chan, Out, Scr, L, M0, T, TPP, NCH, QH, QR, KH, KT, K8H, K8T, CS, OH, SCALE2,
                  GROUP: tl.constexpr, R: tl.constexpr, D: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    kvh = tl.program_id(0)
    chunk = tl.program_id(1)
    rows = tl.arange(0, GROUP * R)
    head = kvh * GROUP + rows // R
    row = rows % R
    dim = tl.arange(0, D)
    q = tl.load(Q + head.to(tl.int64)[:, None] * QH + row[:, None] * QR + dim[None, :])
    obase = head.to(tl.int64) * OH + row
    if chunk == NCH:
        # mandatory tiles [M0, T): exact BF16 keys, same mode
        kb = K + kvh.to(tl.int64) * KH
        for t in range(M0, T):
            keys = t * 64 + tl.arange(0, 64)
            valid = keys < L
            k = tl.load(kb + keys.to(tl.int64)[:, None] * KT + dim[None, :], valid[:, None], 0.)
            d = tl.where(valid[None, :], tl.dot(q, tl.trans(k)), -float("inf"))
            m = tl.max(d, 1)
            if MODE == 0:
                v = m * SCALE2
            else:
                ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
                v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * R, v * 0.6931471805599453)
    else:
        # in-CTA per-row e4m3 quantization of the channel-scaled query rows; the e4m3 rows are staged through a
        # per-KV-head scratch (every chunk CTA of the head writes identical bytes) so the WGMMA A operand is read
        # from shared memory instead of occupying registers
        qs = q.to(tl.float32) * tl.load(Chan + kvh * CS + dim)[None, :]
        s = tl.maximum(tl.max(tl.abs(qs), 1), 1e-30) / 448.
        sp = Scr + kvh.to(tl.int64) * (GROUP * R * D) + rows[:, None] * D + dim[None, :]
        tl.store(sp, tl.minimum(tl.maximum(tl.math.div_rn(qs, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8 = tl.load(sp)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            k8 = tl.load(k8b + keys.to(tl.int64)[:, None] * K8T + dim[None, :], (keys < stop * 64)[:, None], 0.)
            sc = tl.reshape(tl.dot(q8, tl.trans(k8)), [GROUP * R, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]                     # post-max rescale (rsc > 0)
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * R, v * 0.6931471805599453, (tid < stop)[None, :])


@triton.jit(do_not_specialize=["N", "L", "M0", "T", "TPP", "NCH", "QB", "QH", "QR", "KS0", "KS1", "KS2", "PS",
                               "K8H", "K8T", "CS", "OU", "OT", "SCALE2"])
def _dg_allrow_v1(Q, K, Table, K8, Chan, Out, Scr, N, L, M0, T, TPP, NCH, QB, QH, QR, KS0, KS1, KS2, PS, K8H, K8T, CS,
               OU, OT, SCALE2, GROUP: tl.constexpr, R: tl.constexpr, TPI: tl.constexpr, MODE: tl.constexpr):
    """D = 512 in four 128-channel chunks; 128 rows = (128 / R) heads x R rows of one Q128 block."""
    rb = tl.program_id(0)
    kvh = tl.program_id(1)
    chunk = tl.program_id(2)
    HB: tl.constexpr = 128 // R
    SUB: tl.constexpr = 128 // R
    hg = rb // (QB * SUB)
    rem = rb % (QB * SUB)
    qtile = rem // SUB
    sub = rem % SUB
    g = tl.arange(0, 128)
    row = sub * R + g % R
    tok = qtile * 128 + row
    head = kvh * GROUP + hg * HB + g // R
    rlive = tok < N
    qoff = head.to(tl.int64) * QH + tok.to(tl.int64) * QR
    obase = (head * QB + qtile).to(tl.int64) * OU + row
    c0 = tl.arange(0, 128)
    if chunk == NCH:
        for t in range(M0, T):
            keys = t * 64 + tl.arange(0, 64)
            kv = keys < L
            page = tl.load(Table + keys // PS, kv, 0)
            koff = page.to(tl.int64) * KS0 + kvh * KS1 + (keys % PS).to(tl.int64) * KS2
            acc = tl.zeros((128, 64), tl.float32)
            for c in tl.static_range(4):
                dc = c * 128 + c0
                qb = tl.load(Q + qoff[:, None] + dc[None, :], rlive[:, None], 0.)
                kb = tl.load(K + koff[:, None] + dc[None, :], kv[:, None], 0.)
                acc = tl.dot(qb, tl.trans(kb), acc)
            d = tl.where(kv[None, :] & rlive[:, None], acc, -float("inf"))
            m = tl.max(d, 1)
            if MODE == 0:
                v = m * SCALE2
            else:
                ms = tl.where(m > -float("inf"), m * SCALE2, 0.)
                v = ms + tl.math.log2(tl.sum(tl.math.exp2(d * SCALE2 - ms[:, None]), 1))
            tl.store(Out + obase + t * OT, v * 0.6931471805599453)
    else:
        # per-row e4m3 quantization (channel scales absorbed), staged through a per-(KV head, row block) scratch so
        # the four 128-channel A operands are read from shared memory
        cb = Chan + kvh * CS
        amax = tl.zeros((128,), tl.float32)
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
        s = tl.maximum(amax, 1e-30) / 448.
        sp = Scr + (kvh * tl.num_programs(0) + rb).to(tl.int64) * (128 * 512) + g[:, None] * 512 + c0[None, :]
        for c in tl.static_range(4):
            x = tl.load(Q + qoff[:, None] + (c * 128 + c0)[None, :], rlive[:, None], 0.).to(tl.float32) \
                * tl.load(cb + c * 128 + c0)[None, :]
            tl.store(sp + c * 128,
                     tl.minimum(tl.maximum(tl.math.div_rn(x, s[:, None]), -448.), 448.).to(K8.dtype.element_ty))
        tl.debug_barrier()
        q8a = tl.load(sp)
        q8b = tl.load(sp + 128)
        q8c = tl.load(sp + 256)
        q8d = tl.load(sp + 384)
        rsc = s * SCALE2
        k8b = K8 + kvh.to(tl.int64) * K8H
        lane = tl.arange(0, TPI * 64)
        start = chunk * TPP
        stop = tl.minimum(start + TPP, M0)
        for t0 in range(start, stop, TPI):
            keys = t0 * 64 + lane
            live = (keys < stop * 64)[:, None]
            kp = k8b + keys.to(tl.int64)[:, None] * K8T + c0[None, :]
            sc = tl.dot(q8a, tl.trans(tl.load(kp, live, 0.)))
            sc = tl.dot(q8b, tl.trans(tl.load(kp + 128, live, 0.)), sc)
            sc = tl.dot(q8c, tl.trans(tl.load(kp + 256, live, 0.)), sc)
            sc = tl.dot(q8d, tl.trans(tl.load(kp + 384, live, 0.)), sc)
            sc = tl.reshape(sc, [128, TPI, 64])
            m = tl.max(sc, 2) * rsc[:, None]                     # post-max rescale (rsc > 0)
            if MODE == 0:
                v = m
            else:
                v = m + tl.math.log2(tl.sum(tl.math.exp2(sc * rsc[:, None, None] - m[:, :, None]), 2))
            v = tl.where(rlive[:, None], v, -float("inf"))
            tid = t0 + tl.arange(0, TPI)
            tl.store(Out + obase[:, None] + tid[None, :] * OT, v * 0.6931471805599453, (tid < stop)[None, :])
