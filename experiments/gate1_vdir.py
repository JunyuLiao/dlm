"""Incremental committed value RMS and D-023 quota bounds."""
from __future__ import annotations

import torch


class CommittedValueRMS:
    def __init__(self):
        self.layers = {}

    def clear(self):
        self.layers.clear()

    def get(self, layer, tiles, values, page_table=None):
        start, total = self.layers.get(layer, (0, None))
        if not 0 < tiles or start > tiles:
            raise ValueError("Expected a nonempty, nonshrinking committed prefix")
        if tiles > start:
            if page_table is None:
                recent = values[start * 64:tiles * 64]
            else:
                page_size = values.shape[2]
                pos = torch.arange(start * 64, tiles * 64, device=values.device)
                recent = values[page_table[pos // page_size].long(), :, pos % page_size, :]
            update = recent.float().square().sum((0, 2))
            total = update if total is None else total + update
            self.layers[layer] = tiles, total
        return (total / (tiles * 64)).sqrt()


def head_vdir_bounds(budget, optional):
    floor = min(budget, 1) if optional <= 4 else 0 if budget <= 3 else budget // 2
    return floor, min(optional, max(6, 2 * budget))


def normalize_impact(impact, rms):
    if impact.shape[0] % rms.numel():
        raise ValueError("Invalid GQA RMS layout")
    return impact / rms.repeat_interleave(impact.shape[0] // rms.numel()).clamp_min(1e-6)[:, None]
