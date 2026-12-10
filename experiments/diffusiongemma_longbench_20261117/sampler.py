"""Coordinate-bound real-row observer; native sampler mathematics unchanged."""
import torch
from experiments.diffusiongemma_fresh_20261113.sampler import Gate as FreshGate, install


class Gate(FreshGate):
    def clear(self):
        super().clear()
        self.coordinates = None

    def bind(self, start, length):
        if length < 1 or start < 0:
            raise ValueError('invalid real canvas coordinates')
        coordinates = (start, start + length)
        if self.coordinates != coordinates:
            self.clear()
            self.coordinates = coordinates

    def observe(self, accepted, top, prob, count=True):
        if self.coordinates is None:
            raise RuntimeError('bind real rows before sampler observation')
        n = self.coordinates[1] - self.coordinates[0]
        if min(accepted.numel(), top.numel(), prob.numel()) < n:
            raise ValueError('observer shorter than real canvas')
        accepted,top,prob=accepted.reshape(-1)[:n],top.reshape(-1)[:n],prob.reshape(-1)[:n]
        q=torch.ones_like(prob) if self.q is None else self.q
        r=torch.zeros_like(prob) if self.r is None else self.r
        flip=torch.zeros_like(accepted) if self.top is None else top!=self.top
        self.q=.65*q+.35*(~accepted).float()
        self.r=torch.where(flip,0.,(r+1)*accepted)
        self.u=(1-prob).clamp_min(0).sqrt();self.top=top.clone()
        return dict(accepted=accepted.sum(),renoised=(~accepted).sum(),top1_flips=flip.sum()) if count else {}

    def weights(self, n, device):
        if self.coordinates is None or n != self.coordinates[1] - self.coordinates[0]:
            raise ValueError('gate/query coordinate mismatch')
        return super().weights(n, device)
