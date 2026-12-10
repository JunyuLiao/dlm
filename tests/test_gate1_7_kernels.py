"""Gate 1.7 kernel hygiene, parity and zero-recompile tests."""
import dataclasses
import math

import pytest
import torch

from experiments import gate1_7_dllm_kernels as g
from experiments.gate1_5b_jdtc_kernels import KVCache

CUDA = torch.cuda.is_available()
cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")


def make(heads=16, kv=4, rows=32, dim=128, length=700, dtype=torch.float32, device="cpu", seed=0):
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn(kv, length, dim, generator=gen) * .6
    v = torch.randn(kv, length, dim, generator=gen)
    k[:, 0] *= 4                                       # sharp BOS sink
    q = torch.randn(heads, rows, dim, generator=gen) * .6
    return (q.to(device, dtype), KVCache(k.to(device, dtype), v.to(device, dtype)))


def keep_map(units, tiles, mandatory, gen, density=.3):
    keep = torch.rand(units, tiles, generator=gen) < density
    keep[:, mandatory.start:mandatory.stop] = True
    return keep


def reference_metadata(k, v, length):
    tiles = g.tile_count(length)
    out = []
    for t in range(tiles):
        idx = [i for i in range(t * 64, min(length, (t + 1) * 64)) if i != 0]
        if not idx:
            out.append(None)
            continue
        kk, vv = k[:, idx].double(), v[:, idx].double()
        mk, mv = kk.mean(1), vv.mean(1)
        dev = (vv - mv[:, None]).square().sum(-1)
        out.append(dict(n=len(idx), mk=mk, mv=mv, norm=mv.norm(dim=-1), std=dev.mean(1).sqrt(),
                        rad=dev.amax(1).sqrt(), var=(kk - mk[:, None]).square().mean(1)))
    return out


# ---------------------------------------------------------------- hygiene

def test_static_workspace_has_no_drift_state():
    names = {f.name for f in dataclasses.fields(g.TailWorkspaceV2)}
    assert "anchor" not in names and "mean_k" not in names
    import inspect
    for fn in (g.tail_summary_v2, g.bos_merge_v2):
        assert "drift" not in inspect.signature(fn).parameters


def test_dynamic_geometry_is_not_constexpr():
    dynamic = {"FIRST", "LENGTH", "TILES", "ROWS", "M0", "M1", "CAP", "T", "R", "QB"}
    for kernel in (g._update_tiles_v2, g._tail_weights, g._merge_v2, g._normalize_v2, g._rank_v2,
                   g._prefix_v2, g._init_v2, g._scatter_v2):
        constexpr = {p.name for p in kernel.params if p.is_constexpr}
        bad = constexpr & dynamic - ({"R"} if kernel is g._tail_weights else set())
        assert not bad, (kernel.fn.__name__, bad)
        for p in kernel.params:
            if p.name in dynamic and not p.is_constexpr:
                assert p.do_not_specialize, (kernel.fn.__name__, p.name)


# ---------------------------------------------------------------- metadata

@pytest.mark.parametrize("length", [1, 64, 65, 700])
def test_metadata_cpu_matches_fp64_and_excludes_bos(length):
    q, cache = make(length=max(length, 1))
    tiles = g.tile_count(length)
    meta = g.TileMetadataV2.allocate(cache, tiles + 2, key_variance=True)
    g.update_tile_metadata_v2(cache, meta, length=length)
    ref = reference_metadata(cache.key, cache.value, length)
    for t, r in enumerate(ref):
        if r is None:
            assert meta.count[t] == 0 and float(meta.v_rad[:, t].abs().max()) == 0
            continue
        assert int(meta.count[t]) == r["n"] == (63 if t == 0 and length >= 64 else r["n"])
        for name, x in (("mk", meta.key[:, t]), ("mv", meta.value[:, t]), ("norm", meta.v_norm[:, t]),
                        ("std", meta.v_std[:, t]), ("rad", meta.v_rad[:, t]), ("var", meta.k_var[:, t])):
            assert torch.allclose(x.double(), r[name], atol=1e-5, rtol=1e-5), name


def test_metadata_incremental_extent():
    q, cache = make(length=640)
    committed = g.CommittedV2(cache, 16, key_variance=True)
    committed.extend(cache, 640, 3, 10)
    view = committed.extend(cache, 640, 9, 10)
    full = g.TileMetadataV2.allocate(cache, 16, key_variance=True)
    g.update_tile_metadata_v2(cache, full, length=640, stop=9)
    assert view.key.shape[1] == 10
    assert torch.equal(view.v_std[:, :9], full.v_std[:, :9]) and int(view.count[9]) == 0
    with pytest.raises(ValueError):
        committed.extend(cache, 640, 5, 10)


# ---------------------------------------------------------------- tail

def _tail_inputs(mode, seed=1, rows=32, heads=16, kv=4, dim=128, length=700):
    q, cache = make(heads, kv, rows, dim, length, seed=seed)
    tiles = g.tile_count(length)
    must = range(tiles - 1, tiles)
    gen = torch.Generator().manual_seed(seed)
    keep = keep_map(heads * g.tile_count(rows, 128), tiles, must, gen)
    keep[0, 0] = False
    meta = g.TileMetadataV2.allocate(cache, tiles, key_variance=True)
    g.update_tile_metadata_v2(cache, meta, length=length, stop=must.start)
    scale = dim ** -.5
    x = torch.einsum("hrd,htd->hrt", q.double(), cache.key.double().repeat_interleave(heads // kv, 0)) * scale
    x = torch.nn.functional.pad(x, (0, tiles * 64 - length), value=-math.inf).unflatten(-1, (tiles, 64))
    lm = x.logsumexp(-1)                                            # [H, rows, T] with BOS
    log_mass = g.unit_layout(lm.float(), heads, rows, min(rows, 128) if rows <= 128 else 128)
    staging = g.Staging()
    grouped = staging.grouped(q, kv)
    l0 = g.tile0_nobos_log_mass(grouped, cache, scale, length)
    assert torch.allclose(l0.double(), x[..., 0, 1:].logsumexp(-1).reshape(-1), atol=1e-5)
    work = g.TailWorkspaceV2.allocate(q, kv, tiles)
    return q, cache, keep, meta, scale, work, staging, log_mass, l0, x, tiles


@pytest.mark.parametrize("mode", ["jensen", "exact_lse", "estra_var"])
def test_tail_modes_match_fp64(mode):
    q, cache, keep, meta, scale, work, staging, log_mass, l0, x, tiles = _tail_inputs(mode)
    g.tail_summary_v2(q, meta, keep, scale, work, staging, mode=mode, log_mass=log_mass, l0=l0)
    heads, rows, _ = q.shape
    omitted = g.unit_rows(~keep, heads, rows) & (meta.count > 0)
    kbar = meta.key.double().repeat_interleave(heads // cache.heads, 0)
    vbar = meta.value.double().repeat_interleave(heads // cache.heads, 0)
    a = torch.einsum("hrd,htd->hrt", q.double(), kbar) * scale + meta.count.double().log()
    exact = x.logsumexp(-1)
    exact[..., 0] = x[..., 0, 1:].logsumexp(-1)
    if mode == "jensen":
        logits = a
    elif mode == "exact_lse":
        logits = exact
    else:
        var = torch.einsum("hrd,htd->hrt", (q.double() * scale).square(),
                           meta.k_var.double().repeat_interleave(heads // cache.heads, 0))
        logits = torch.minimum(a + .5 * var, exact)
        assert bool((logits <= exact + 1e-9).all())
    logits = logits.masked_fill(~omitted, -math.inf)
    z = logits.logsumexp(-1)
    w = (logits - z[..., None]).softmax(-1).nan_to_num(0.)
    u = torch.einsum("hrt,htd->hrd", w, vbar)
    live = torch.isfinite(z)
    assert torch.equal(torch.isfinite(work.log_z), live)
    assert torch.allclose(work.log_z[live].double(), z[live], atol=1e-4)
    assert torch.allclose(work.mean_v[live].double(), u[live], atol=2e-2)
    if mode == "jensen":                         # Jensen: mean-key tile normalizer never exceeds exact
        assert bool((a.masked_fill(~omitted, -math.inf) <= exact + 1e-6).all())


def test_flashblock_residual_plus_bos_reconstructs_dense_attention():
    q, cache, keep, meta, scale, work, staging, log_mass, l0, x, tiles = _tail_inputs("jensen", seed=3)
    heads, rows, dim = q.shape
    length = cache.key.shape[1]
    g.exact_omitted_residual(q, cache, keep, scale, length, work, chunk_tiles=3)
    tok_keep = g.unit_rows(keep, heads, rows).repeat_interleave(64, -1)[..., :length]
    raw = torch.einsum("hrd,hnd->hrn", q.double(), cache.key.double().repeat_interleave(heads // cache.heads, 0)) * scale
    vfull = cache.value.double().repeat_interleave(heads // cache.heads, 0)
    kept_raw = raw.masked_fill(~tok_keep, -math.inf)
    kept_lse = kept_raw.logsumexp(-1)
    kept = torch.einsum("hrn,hnd->hrd", kept_raw.softmax(-1), vfull)
    out = g.bos_merge_v2(q, cache, keep, kept.float(), kept_lse.float(), scale, work)
    dense = torch.einsum("hrn,hnd->hrd", raw.softmax(-1), vfull)
    assert torch.allclose(out.double(), dense, atol=1e-4)


def test_merge_bos_only_and_noop_paths():
    q, cache, keep, meta, scale, work, staging, log_mass, l0, x, tiles = _tail_inputs("jensen", seed=4)
    heads, rows, dim = q.shape
    kept = torch.randn(heads, rows, dim)
    lse = torch.randn(heads, rows)
    g.no_tail(work)
    keep2 = keep.clone()
    keep2[:, 0] = True
    out = g.bos_merge_v2(q, cache, keep2, kept, lse, scale, work, tail=False).clone()
    assert torch.equal(out, kept)                                   # nothing omitted -> exact no-op
    keep2[:, 0] = False
    out = g.bos_merge_v2(q, cache, keep2, kept, lse, scale, work, tail=False)
    k0 = cache.key[:, 0].repeat_interleave(heads // cache.heads, 0)
    v0 = cache.value[:, 0].repeat_interleave(heads // cache.heads, 0)
    b = scale * (q * k0[:, None]).sum(-1)
    alpha = torch.sigmoid(b - lse)
    assert torch.allclose(out, kept + alpha[..., None] * (v0[:, None] - kept), atol=1e-5)
    assert out.isfinite().all()


def test_clamped_gamma_is_reverse_kl_and_bounded():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(200, 63, generator=gen, dtype=torch.float64) * 3
    a = x.mean(-1) + math.log(63)
    lm = x.logsumexp(-1)
    gamma = g.clamped_gamma(a, lm)
    w = x.softmax(-1)
    kl = (math.log(1 / 63) - w.log()).mean(-1)
    assert torch.allclose(gamma, (-kl).exp(), atol=1e-12)
    assert bool((g.clamped_gamma(a + 1e-3, a) <= 1).all())             # finite-precision overshoot clamps
    assert float(g.clamped_gamma(torch.tensor([-math.inf]), torch.tensor([-math.inf]))) == 0


# ---------------------------------------------------------------- selection

def test_wave_v2_cpu_matches_frozen_selector():
    from experiments.gate1_6_wave_selector import wave_clipped_select
    gen = torch.Generator().manual_seed(6)
    for trial in range(150):
        units, tiles, rows = 4, int(torch.randint(3, 40, (1,), generator=gen)), 8
        lm = torch.randn(units, tiles, rows, generator=gen) * 3
        lm[:, :, -2:] = -math.inf                                   # padding rows
        if trial % 5 == 0:
            lm[1] = -math.inf                                        # fully padded unit
        if trial % 7 == 0:
            lm[:, 1] = lm[:, 2]                                      # exact ties
        must = range(tiles - 1, tiles)
        for eps in (0., .05, .5, .875, 1.):
            for cap in (0, 1, 3, 100):
                a = g.wave_select_v2(lm, must, eps, cap)
                b = wave_clipped_select(lm, must, eps, cap)
                assert torch.equal(a, b)


def test_budget_select_exact_count_cap_ties_and_signed_zero():
    gen = torch.Generator().manual_seed(7)
    units, tiles = 16, 40
    must = range(38, 40)
    s = torch.rand(units, tiles, generator=gen)
    s[3] = 0.
    s[4] = -0.
    s[5, :10] = .5
    s[6, 0] = float("nan")
    for cap, total in ((4, 32), (8, 32), (2, 32), (38, 1000), (0, 5), (5, 0)):
        keep = g.budget_select(s, must, total, cap)
        opt = keep[:, :38].sum(1)
        assert bool(keep[:, 38:].all())
        assert int(opt.sum()) == min(total, units * min(cap, 38)) and int(opt.max()) <= cap
    keep = g.budget_select(s, must, 32, 8)
    again = g.budget_select(s.clone(), must, 32, 8)
    assert torch.equal(keep, again)
    # A unit with -0.0 scores ranks exactly like +0.0 (lower unit wins the tie).
    z = torch.zeros(2, 5)
    z[1] = -0.
    keep = g.budget_select(z, range(4, 5), 1, 1)
    assert keep[0, 0] and not keep[1, :4].any()


def test_compensability_scores_shapes_and_limits():
    gen = torch.Generator().manual_seed(8)
    p = torch.rand(4, 10, 8, generator=gen)
    p /= p.sum(1, keepdim=True)
    gamma = torch.ones_like(p)
    vn, vr = torch.rand(4, 10, generator=gen), torch.zeros(4, 10)
    assert torch.equal(g.compensability_errors("a0", p, gamma), torch.zeros_like(p))
    assert torch.allclose(g.compensability_errors("a1", p, gamma, v_norm=vn, v_rad=vr), torch.zeros_like(p))
    e = g.compensability_errors("a2", p, gamma * .5, v_norm=vn, v_std=vr + .1, distance=torch.ones_like(p))
    assert e.shape == p.shape and bool((e >= 0).all())
    s = g.unit_scores(e, range(9, 10))
    assert s.shape == (4, 10) and float(s[:, 9].abs().max()) == 0


# ---------------------------------------------------------------- CUDA parity

def _cuda_case(paged, seed=11, length=4000, rows=32, heads=16, kv=4, dim=128):
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn(kv, length, dim, generator=gen) * .6
    v = torch.randn(kv, length, dim, generator=gen)
    k[:, 0] *= 4
    if rows > 32:
        base = torch.randn(rows, heads, dim, generator=gen) * .6
        q = base.cuda().bfloat16().transpose(0, 1)                     # non-contiguous like DG
    else:
        q = (torch.randn(heads, rows, dim, generator=gen) * .6).cuda().bfloat16()
    if paged:
        ps = 64
        pages = g.tile_count(length, ps)
        perm = torch.randperm(pages + 3, generator=gen)[:pages]
        store = torch.zeros(pages + 3, ps, kv, 2 * dim)
        for t in range(length):
            store[perm[t // ps], t % ps, :, :dim] = k[:, t]
            store[perm[t // ps], t % ps, :, dim:] = v[:, t]
        store = store.cuda().bfloat16()
        cache = KVCache(store[..., :dim], store[..., dim:], perm.int().cuda())
        flat = KVCache(k.bfloat16(), v.bfloat16())
    else:
        cache = KVCache(k.cuda().bfloat16(), v.cuda().bfloat16())
        flat = KVCache(k.bfloat16(), v.bfloat16())
    return q, cache, flat


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("paged,dim", [(False, 128), (True, 512)])
def test_cuda_metadata_matches_cpu(paged, dim):
    kv = 4 if dim == 128 else 2
    q, cache, flat = _cuda_case(paged, length=1000, dim=dim, kv=kv)
    meta = g.TileMetadataV2.allocate(cache, 20, key_variance=True)
    ref = g.TileMetadataV2.allocate(flat, 20, key_variance=True)
    g.update_tile_metadata_v2(cache, meta, length=1000, first=0, stop=7)
    g.update_tile_metadata_v2(cache, meta, length=1000, first=7, stop=16)
    g.update_tile_metadata_v2(flat, ref, length=1000, stop=16)
    assert torch.equal(meta.count.cpu(), ref.count)
    for name in ("v_norm", "v_std", "v_rad", "k_var"):
        err = (getattr(meta, name).cpu() - getattr(ref, name)).abs().max()
        assert float(err) < 1e-3, (name, float(err))
    assert float((meta.key.float().cpu() - ref.key.float()).abs().max()) < 1e-2


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("geometry", ["llada", "dg"])
@pytest.mark.parametrize("mode", ["jensen", "exact_lse", "estra_var", "none", "flashblock"])
def test_cuda_tail_and_merge_match_cpu(geometry, mode):
    heads, kv, rows, dim, paged = (16, 4, 32, 128, False) if geometry == "llada" else (16, 2, 200, 512, True)
    length = 3000
    q, cache, flat = _cuda_case(paged, length=length, rows=rows, heads=heads, kv=kv, dim=dim)
    tiles = g.tile_count(length)
    qb = g.tile_count(rows, 128)
    must = range(tiles - 2, tiles)
    gen = torch.Generator().manual_seed(12)
    keep = keep_map(heads * qb, tiles, must, gen)
    keep[::3, 0] = False
    keep[1::3, 0] = True
    r = 32 if rows <= 32 else 128
    out = {}
    for side, c, qq, kk in (("gpu", cache, q, keep.cuda()), ("cpu", flat, q.cpu(), keep)):
        meta = g.TileMetadataV2.allocate(c, tiles, key_variance=True)
        g.update_tile_metadata_v2(c, meta, length=length, stop=must.start)
        x = torch.einsum("hrd,htd->hrt", qq.float(), _gather_all(c, length).repeat_interleave(heads // kv, 0)) / dim ** .5
        x = torch.nn.functional.pad(x, (0, tiles * 64 - length), value=-math.inf).unflatten(-1, (tiles, 64))
        lm = g.unit_layout(x.logsumexp(-1), heads, rows, r).contiguous()
        staging = g.Staging()
        l0 = g.tile0_nobos_log_mass(staging.grouped(qq, kv), c, dim ** -.5, length)
        work = g.TailWorkspaceV2.allocate(qq, kv, tiles)
        if mode == "none":
            g.no_tail(work)
        elif mode == "flashblock":
            g.exact_omitted_residual(qq, c, kk, dim ** -.5, length, work)
        else:
            g.tail_summary_v2(qq, meta, kk, dim ** -.5, work, staging, mode=mode, log_mass=lm, l0=l0)
        kept = torch.randn(heads, rows, dim, generator=torch.Generator().manual_seed(3)).to(qq.device, qq.dtype)
        lse = torch.randn(heads, rows, generator=torch.Generator().manual_seed(4)).to(qq.device)
        res = g.bos_merge_v2(qq, c, kk, kept, lse, dim ** -.5, work, tail=mode != "none")
        out[side] = (work.log_z.cpu(), res.float().cpu())
    z_gpu, z_cpu = out["gpu"][0], out["cpu"][0]
    assert torch.equal(torch.isfinite(z_gpu), torch.isfinite(z_cpu))
    live = torch.isfinite(z_cpu)
    if live.any():
        assert float((z_gpu[live] - z_cpu[live]).abs().max()) < 2e-2
    assert float((out["gpu"][1] - out["cpu"][1]).abs().max()) < 6e-2


def _gather_all(cache, length):
    return g._gather_tokens(cache.key, cache, torch.arange(length, device=cache.key.device)).float()


@cuda
@pytest.mark.cuda
def test_cuda_wave_v2_matches_cpu_with_padding_blocks():
    gen = torch.Generator().manual_seed(13)
    for trial in range(30):
        units, tiles, rows = 32, int(torch.randint(4, 900, (1,), generator=gen)), 128
        lm = torch.randn(units, tiles, rows, generator=gen) * 4
        lm[1::2, :, 72:] = -math.inf                       # second Q128 block partially padded
        lm[3] = -math.inf                                  # all-padding Q128 block
        must = range(tiles - 2, tiles)
        for eps, cap in ((.5, 3), (.875, 17), (0., 64), (1., 5), (.3, 0)):
            assert torch.equal(g.wave_select_v2(lm.cuda(), must, eps, cap).cpu(),
                               g.wave_select_v2(lm, must, eps, cap))


class Compiles:
    def __enter__(self):
        import triton.runtime.jit as jit
        self.jit, self.count = jit, 0
        self.old = jit.JITFunction._do_compile
        outer = self

        def counted(instance, *a, **kw):
            outer.count += 1
            return outer.old(instance, *a, **kw)
        jit.JITFunction._do_compile = counted
        return self

    def __exit__(self, *exc):
        self.jit.JITFunction._do_compile = self.old


def _one_refresh(length, m0, cap, rows=32, heads=16, kv=4, dim=128, seed=0):
    """Run every Gate 1.7 kernel once at one geometry (all tensors fresh)."""
    q, cache, _ = _cuda_case(False, seed=seed, length=length, rows=rows, heads=heads, kv=kv, dim=dim)
    tiles = g.tile_count(length)
    must = range(m0, tiles)
    capacity = 1024
    committed = g.CommittedV2(cache, capacity, key_variance=True)
    meta = committed.extend(cache, length, m0, tiles)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    lm = torch.randn(heads, tiles, rows, device="cuda", generator=gen)
    keep = g.wave_select_v2(lm, must, .5, cap)
    staging = g.Staging()
    work = g.TailWorkspaceV2.allocate(q, kv, tiles)
    l0 = g.tile0_nobos_log_mass(staging.grouped(q, kv), cache, dim ** -.5, length)
    for mode in ("jensen", "exact_lse", "estra_var"):
        g.tail_summary_v2(q, meta, keep, dim ** -.5, work, staging, mode=mode, log_mass=lm, l0=l0)
    kept = torch.randn_like(q)
    lse = torch.randn(heads, rows, device="cuda")
    g.bos_merge_v2(q, cache, keep, kept, lse, dim ** -.5, work)
    g.bos_merge_v2(q, cache, keep, kept, lse, dim ** -.5, work, tail=False)
    torch.cuda.synchronize()


@cuda
@pytest.mark.cuda
def test_cuda_zero_recompile_across_unseen_lengths():
    # Warm one power-of-two bucket: 513..1024 tiles, cap in 129..256.
    _one_refresh(40000, 600, 200)
    with Compiles() as c:
        for length, m0, cap in ((33000, 515, 130), (52000, 800, 256), (60001, 937, 177),
                                (45678, 700, 211), (36000, 562, 141)):
            _one_refresh(length, m0, cap, seed=length)
    assert c.count == 0, f"{c.count} new Triton compilations on unseen geometries"


@cuda
@pytest.mark.cuda
@pytest.mark.parametrize("geometry", ["dg_paged32", "llada_flat"])
def test_cuda_static_tail_matches_frozen_runtime_layout(geometry):
    """v2 Jensen tail + BOS merge equals the frozen drift=False path in the live layouts."""
    from experiments.gate1_5b_jdtc_kernels import (TailWorkspace, TileMetadata, bf16_tail_summary,
                                                   fused_drift_bos_merge, update_tile_metadata)
    gen = torch.Generator().manual_seed(5)
    if geometry == "dg_paged32":
        n, heads, kv, dim, length, scale = 256, 16, 2, 512, 2981, 1.
        padded = math.ceil(length / 32) * 32
        k = torch.randn(padded, kv, dim, generator=gen) * .05
        v = torch.randn(padded, kv, dim, generator=gen)
        k[0] *= 8
        logical = torch.cat((k, v), -1).reshape(-1, 32, kv, 2 * dim)
        perm = torch.randperm(logical.shape[0] + 5, generator=gen)[:logical.shape[0]]
        store = torch.zeros(logical.shape[0] + 5, 32, kv, 2 * dim)
        store[perm] = logical
        store = store.cuda().bfloat16()
        cache = KVCache(store[..., :dim], store[..., dim:], perm.int().cuda())
        q = (torch.randn(n, heads, dim, generator=gen) * .5).cuda().bfloat16().transpose(0, 1)
        canvas = 4
    else:
        n, heads, kv, dim, length, scale = 32, 16, 4, 128, 3008, 128 ** -.5
        k = torch.randn(kv, length, dim, generator=gen)
        v = torch.randn(kv, length, dim, generator=gen)
        cache = KVCache(k.cuda().bfloat16(), v.cuda().bfloat16())
        q = torch.randn(heads, n, dim, generator=gen).cuda().bfloat16()
        canvas = 1
    tiles = g.tile_count(length)
    must = range(tiles - canvas, tiles)
    qb = g.tile_count(n, 128)
    keep = keep_map(heads * qb, tiles, must, gen)
    keep[::2, 0] = False
    keep = keep.cuda()
    kept = torch.randn(heads, n, dim, generator=gen).cuda().bfloat16()
    lse = torch.randn(heads, n, generator=gen).cuda() + 3
    # frozen path, exactly as the Gate 1.6B runtime: Committed(kv, 2048) prefix views
    store_f = TileMetadata.allocate(cache, 2048)
    update_tile_metadata(cache, store_f, length=length, first=0, stop=must.start)
    meta_f = TileMetadata(store_f.key[:, :tiles], store_f.value[:, :tiles], store_f.count[:tiles], None, None)
    wf = TailWorkspace.allocate(q, kv, tiles)
    bf16_tail_summary(q, meta_f, keep, scale, wf, drift=False)
    out_f = fused_drift_bos_merge(q, cache, keep, kept, lse, scale, wf, drift=False).float().clone()
    # v2 path, exactly as Policy.refresh/merge
    meta = g.CommittedV2(cache, 2048).extend(cache, length, must.start, tiles)
    w = g.TailWorkspaceV2.allocate(q, kv, tiles)
    g.tail_summary_v2(q, meta, keep, scale, w, g.Staging(), mode="jensen")
    out = g.bos_merge_v2(q, cache, keep, kept, lse, scale, w).float()
    assert torch.equal(meta.count, meta_f.count)
    assert float((meta.key.float() - meta_f.key.float()).abs().max()) < 1e-2
    assert float((meta.value.float() - meta_f.value.float()).abs().max()) < 1e-2
    live = torch.isfinite(wf.log_z)
    assert torch.equal(live, torch.isfinite(w.log_z))
    assert float((wf.log_z[live] - w.log_z[live]).abs().max()) < 1e-2
    assert float((wf.mean_v.float() - w.mean_v.float()).abs().max()) < 2e-2
    assert float((out - out_f).abs().max()) < 2e-2
