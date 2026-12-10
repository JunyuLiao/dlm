"""Gate 1.7 Stage 0: exact v2-vs-frozen differences in the live DG layout (diagnostic print + JSON)."""
import json
import math
import sys

import torch

from experiments import gate1_7_dllm_kernels as g
from experiments.gate1_5b_jdtc_kernels import (KVCache, TailWorkspace, TileMetadata, bf16_tail_summary,
                                               fused_drift_bos_merge, update_tile_metadata)
from experiments.gate1_6_wave_selector import wave_clipped_select


def tail_case(seed, length):
    gen = torch.Generator().manual_seed(seed)
    n, heads, kv, dim = 256, 16, 2, 512
    padded = math.ceil(length / 32) * 32
    k = torch.randn(padded, kv, dim, generator=gen) * .05
    v = torch.randn(padded, kv, dim, generator=gen)
    logical = torch.cat((k, v), -1).reshape(-1, 32, kv, 2 * dim)
    perm = torch.randperm(logical.shape[0], generator=gen)
    store = torch.zeros_like(logical)
    store[perm] = logical
    store = store.cuda().bfloat16()
    cache = KVCache(store[..., :dim], store[..., dim:], perm.int().cuda())
    q = (torch.randn(n, heads, dim, generator=gen) * .5).cuda().bfloat16().transpose(0, 1)
    tiles = g.tile_count(length)
    must = range(tiles - 4, tiles)
    keep = torch.rand(heads * 2, tiles, generator=gen) < .1
    keep[:, must.start:] = True
    keep = keep.cuda()
    kept = torch.randn(heads, n, dim, generator=gen).cuda().bfloat16()
    lse = (torch.randn(heads, n, generator=gen) + 3).cuda()
    store_f = TileMetadata.allocate(cache, 2048)
    update_tile_metadata(cache, store_f, length=length, stop=must.start)
    meta_f = TileMetadata(store_f.key[:, :tiles], store_f.value[:, :tiles], store_f.count[:tiles], None, None)
    wf = TailWorkspace.allocate(q, kv, tiles)
    bf16_tail_summary(q, meta_f, keep, 1., wf, drift=False)
    out_f = fused_drift_bos_merge(q, cache, keep, kept, lse, 1., wf, drift=False).clone()
    meta = g.CommittedV2(cache, 2048).extend(cache, length, must.start, tiles)
    w = g.TailWorkspaceV2.allocate(q, kv, tiles)
    g.tail_summary_v2(q, meta, keep, 1., w, g.Staging(), mode="jensen")
    out = g.bos_merge_v2(q, cache, keep, kept, lse, 1., w)
    live = torch.isfinite(wf.log_z)
    d = lambda a, b: float((a.float() - b.float()).abs().max())
    return dict(length=length, key=d(meta.key, meta_f.key), value=d(meta.value, meta_f.value),
                key_bitwise=bool(torch.equal(meta.key, meta_f.key)), value_bitwise=bool(torch.equal(meta.value, meta_f.value)),
                logits=d(w.logits, wf.logits), weights=d(w.weights, wf.weights),
                weights_bitwise=bool(torch.equal(w.weights, wf.weights)),
                log_z=d(w.log_z[live], wf.log_z[live]), mean_v=d(w.mean_v, wf.mean_v),
                mean_v_bitwise=bool(torch.equal(w.mean_v, wf.mean_v)),
                out=d(out, out_f), out_bitwise=bool(torch.equal(out, out_f)))


def select_case(seed, tiles, eps, cap):
    gen = torch.Generator().manual_seed(seed)
    units, rows = 32, 128
    lm = torch.randn(units, tiles, rows, generator=gen) * 3
    lm[:, :, 100:] = -math.inf                      # padded query rows
    lm[:, tiles // 3: tiles // 3 + 7] = lm[:, tiles // 3: tiles // 3 + 1]   # exact ties
    lm = lm.cuda().contiguous()
    must = range(tiles - 4, tiles)
    a = g.wave_select_v2(lm, must, eps, cap)
    b = wave_clipped_select(lm, must, eps, cap)
    return dict(tiles=tiles, eps=eps, cap=cap, equal=bool(torch.equal(a, b)),
                differing_units=int((a != b).any(1).sum()))


if __name__ == "__main__":
    out = dict(tail=[tail_case(s, L) for s, L in ((1, 2981), (2, 46080), (3, 46113), (4, 77000))],
               select=[select_case(s, t, e, c) for s, t, e, c in
                       ((1, 720, .78125, 128), (2, 1203, .78125, 128), (3, 720, .3828125, 512), (4, 47, .5, 6))])
    print(json.dumps(out, indent=1))
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=2)
