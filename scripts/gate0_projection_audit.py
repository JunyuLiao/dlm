"""Shared-state Full-D versus Projected-V audit for Gate 0C.

The private snapshots contain the live query rows and prefix K/V state. This
script writes only hashed source IDs and aggregate metrics. Every
representation is scored against the same full-prefix Full-D attention
oracle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

SKIPS = (0.70, 0.90, 0.95, 0.97)
RANKS = (16, 32, 64)
ALPHAS = (0.0, 0.3, 0.5, 0.7)
TILE = 64


def _load(path: str, model: str, device="cpu"):
    item = torch.load(path, map_location="cpu", weights_only=True)
    q, k, v = item["q"], item["k"], item["v"]
    if model == "llada22_mini":
        if q.ndim == 4:
            q, k, v = q[0], k[0], v[0]
        scale = 1.0 / math.sqrt(128.0)
    else:
        if q.ndim == 3 and q.shape[0] != k.shape[0]:
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scale = 1.0
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"unsupported snapshot geometry {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    return item, q.to(device=device, dtype=torch.float32), k.to(device=device, dtype=torch.float32), v.to(device=device, dtype=torch.float32), scale


def _projector(dim: int, rank: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((dim, rank), generator=generator) / math.sqrt(rank)


def _rank(scores, eligible, count):
    indices = scores.argsort(descending=True, stable=True)
    return indices[eligible[indices]][:count]


def _select(mass, value, mandatory, total, alpha=0.0, candidates=None):
    """Reserve mandatory tiles, then fill disjoint mass and value quotas."""
    eligible = ~mandatory
    budget = total - int(mandatory.sum())
    core = _rank(mass, eligible, math.floor(alpha * budget))
    eligible[core] = False
    if candidates is not None:
        eligible &= candidates
    complement = _rank(value, eligible, budget - len(core))
    if len(core) + len(complement) != budget:
        raise ValueError("insufficient shortlist coverage for the optional budget")
    return torch.cat((mandatory.nonzero().flatten(), core, complement))


def _quantize(x):
    return x.to(torch.bfloat16).float()


def _one(path: str, model: str, source_index: int, *, min_tiles=1, device="cpu"):
    item, q, k, v, scale = _load(path, model, device)
    heads, rows, dim = q.shape
    kv_heads, keys, _ = k.shape
    tiles = (keys + TILE - 1) // TILE
    q_block = 128 if model == "diffusiongemma" else 32
    if rows != (256 if model == "diffusiongemma" else 32) or tiles < min_tiles:
        raise ValueError("snapshot geometry fails the audit threshold")
    start = item.get("current_start", keys - rows)
    end = item.get("current_end", keys)
    if not 0 <= start < end <= keys:
        raise ValueError("invalid live canvas bounds")
    positions = torch.arange(tiles, device=q.device)
    mandatory = (positions >= start // TILE) & (positions < (end + TILE - 1) // TILE)
    mandatory_count = int(mandatory.sum())
    source_id = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    banks = {r: _quantize(_projector(dim, r, 1729 + r).to(q.device)) for r in RANKS}
    rows_out = []
    padded = tiles * TILE
    for head in range(heads):
        kv = head // (heads // kv_heads)
        values = torch.nn.functional.pad(v[kv], (0, 0, 0, padded - keys)).reshape(tiles, TILE, dim)
        sizes = (keys - positions * TILE).clamp(max=TILE)
        centroid = _quantize(values.sum(dim=1) / sizes[:, None])
        nu = v[kv].square().sum(-1).mean().sqrt().clamp_min(1e-12)
        for block in range(rows // q_block):
            query = q[head, block * q_block:(block + 1) * q_block]
            logits = (query @ k[kv].T) * scale
            probs = torch.softmax(logits, dim=-1)
            dense = probs @ v[kv]
            tiled = torch.nn.functional.pad(probs, (0, padded - keys)).reshape(q_block, tiles, TILE)
            mass = tiled.sum(-1)
            weighted = torch.bmm(tiled.transpose(0, 1).contiguous(), values)
            oracle_score = (weighted - mass.T[..., None] * dense).norm(dim=-1).amax(-1) / nu
            mass_score = mass.amax(0)
            mass_order = _rank(mass_score, ~mandatory, tiles - mandatory_count)
            mass_rank = torch.zeros_like(positions)
            mass_rank[mass_order] = torch.arange(1, len(mass_order) + 1, device=q.device)
            output = _quantize(dense)
            value = (mass.T * (centroid[:, None] - output).norm(dim=-1)).amax(-1) / nu
            centroid_scores = {"exact_mass": mass_score, "centroid_full_d_bf16": value}
            projected_outputs = {}
            for rank, bank in banks.items():
                projected_outputs[rank] = _quantize(output @ bank)
                projected = _quantize(centroid @ bank)
                centroid_scores[f"centroid_projected_r{rank}"] = (
                    mass.T * (projected[:, None] - projected_outputs[rank]).norm(dim=-1)
                ).amax(-1) / nu
            max_budget = max(0, math.ceil(tiles * (1 - min(SKIPS))) - mandatory_count)
            possible = mass_order[:4 * max_budget]
            shortlist_scores = {}
            mu = _quantize(weighted[possible] / mass.T[possible, :, None].clamp_min(1e-30))
            shortlist_scores["full_d_bf16"] = (
                mass.T[possible] * (mu - output).norm(dim=-1)
            ).amax(-1) / nu
            for rank in (32, 64):
                delta = _quantize(mu @ banks[rank]) - projected_outputs[rank]
                shortlist_scores[f"projected_r{rank}"] = (
                    mass.T[possible] * delta.norm(dim=-1)
                ).amax(-1) / nu
            for skip in SKIPS:
                keep = max(mandatory_count, math.ceil(tiles * (1 - skip) - 1e-9))
                budget = keep - mandatory_count
                oracle = _select(mass_score, oracle_score, mandatory, keep)
                needles = oracle[~mandatory[oracle]]
                ranks = mass_rank[needles]
                limits = {"top_2b": 2 * budget, "top_4b": 4 * budget, "top_8b": 8 * budget,
                          "top_15pct": math.ceil(len(mass_order) * .15)}
                cdf = {key: float((ranks <= lim).float().mean()) if budget else None
                       for key, lim in limits.items()}
                selections = {"oracle": oracle}
                for name, score in centroid_scores.items():
                    selections[name] = _select(mass_score, score, mandatory, keep)
                for alpha in ALPHAS:
                    name = f"core_value_centroid_alpha_{alpha:.1f}"
                    selections[name] = _select(mass_score, value, mandatory, keep, alpha)
                for multiplier in (2, 4):
                    chosen = possible[:multiplier * budget]
                    candidates = torch.zeros_like(mandatory)
                    candidates[chosen] = True
                    for name, limited in shortlist_scores.items():
                        score = torch.full_like(mass_score, -torch.inf)
                        score[chosen] = limited[:len(chosen)]
                        label = f"shortlist_{multiplier}b_{name}"
                        selections[label] = _select(mass_score, score, mandatory, keep, candidates=candidates)
                        if name == "full_d_bf16":
                            for alpha in ALPHAS:
                                label = f"core_value_shortlist_{multiplier}b_alpha_{alpha:.1f}"
                                selections[label] = _select(mass_score, score, mandatory, keep, alpha, candidates)
                oracle_mask = torch.zeros_like(mandatory)
                oracle_mask[oracle] = True
                errors = {}
                for name, selected in selections.items():
                    hit = int(oracle_mask[selected].sum())
                    key = tuple(sorted(selected.tolist()))
                    if key not in errors:
                        kept_mass = mass[:, selected].sum(-1)
                        retained = weighted[selected].sum(0) / kept_mass[:, None].clamp_min(1e-30)
                        if bool((kept_mass < 1e-25).any()):
                            token_mask = torch.isin(torch.arange(keys, device=q.device) // TILE, selected)
                            retained = logits[:, token_mask].softmax(-1) @ v[kv, token_mask]
                        relative = (retained - dense).norm(dim=-1) / dense.norm(dim=-1).clamp_min(1e-12)
                        errors[key] = float(relative.max())
                    rows_out.append(dict(model=model, source_id=source_id, source_index=source_index,
                        layer=item.get("layer", "unrecorded"), head=head, q_block=block, rows=q_block,
                        keys=keys, tiles=tiles, scale=scale, skip=skip, keep_tiles=keep,
                        mandatory_tiles=mandatory_count, representation=name, mask_iou=hit / (2 * keep - hit),
                        oracle_needle_recall=(hit - mandatory_count) / budget if budget else None,
                        output_l2=errors[key], **cdf))
    return rows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llada", nargs="*", default=[])
    parser.add_argument("--gemma", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--min-tiles", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    sources = [("llada22_mini", p) for p in args.llada] + [("diffusiongemma", p) for p in args.gemma]
    rows, failures = [], []
    for index, (model, path) in enumerate(sources):
        try:
            rows.extend(_one(path, model, index, min_tiles=args.min_tiles, device=args.device))
        except Exception as exc:
            failures.append({"model": model, "source_id": hashlib.sha256(path.encode()).hexdigest()[:16],
                             "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "source_id", "source_index", "layer", "head", "q_block", "rows", "keys", "tiles", "scale", "skip", "keep_tiles", "mandatory_tiles",
              "representation", "mask_iou", "oracle_needle_recall", "output_l2", "top_2b", "top_4b", "top_8b", "top_15pct"]
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["model"], row["skip"], row["representation"]), []).append(row)
    summary_fields = ["model", "skip", "representation", "n", "mask_iou_mean", "needle_recall_mean", "output_l2_max",
                      "top_2b_mean", "top_4b_mean", "top_8b_mean", "top_15pct_mean"]
    with args.summary.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields); writer.writeheader()
        for (model, skip, representation), values in sorted(grouped.items()):
            def mean(key):
                observed = [x[key] for x in values if x[key] is not None]
                return sum(observed) / len(observed) if observed else None
            writer.writerow(dict(model=model, skip=skip, representation=representation, n=len(values),
                                 mask_iou_mean=mean("mask_iou"), needle_recall_mean=mean("oracle_needle_recall"),
                                 output_l2_max=max(float(x["output_l2"]) for x in values),
                                 top_2b_mean=mean("top_2b"), top_4b_mean=mean("top_4b"),
                                 top_8b_mean=mean("top_8b"), top_15pct_mean=mean("top_15pct")))
    with args.receipt.open("x") as stream:
        stream.write(json.dumps({"status": "complete" if sources and not failures else "partial", "rows": len(rows),
                                        "source_count": len(sources), "failures": failures, "min_tiles": args.min_tiles,
                                        "score": "per-Q-tile max, optional-only needle ranks, mandatory included in total quota",
                                        "scales": {"llada22_mini": "1/sqrt(128)", "diffusiongemma": "1.0"},
                                        "live_rows": {"llada22_mini": 32, "diffusiongemma": 256},
                                        "reduction": "worst-row max for omission scores and output_l2",
                                        "skips": SKIPS, "raw_inputs_published": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
