import torch

from experiments.gate1_llada_progress import install_progress_observer


class NativeFixture:
    def forward(self, old_block):
        return old_block.clone()

    @torch.no_grad()
    def _joint_decode_block(self, inputs, mask_id):
        block_length = inputs.numel()
        result = []
        for step_id, row in enumerate((inputs.clone(), inputs + 1)):
            old_block = row.clone()
            input_key = tuple(old_block.tolist())
            # 1. Forward pass over the current window.
            logits = self.forward(
                old_block,
            )
            result.append((tuple(logits.tolist()), input_key))
        return result


def test_observer_does_not_change_denoising_calls_or_outputs():
    states = []
    model = NativeFixture()
    tokens = torch.tensor([0, 1, 0, 4])
    expected = model._joint_decode_block(tokens, 0)
    receipt = install_progress_observer(model, lambda *state: states.append(state))
    assert states == []
    assert model._joint_decode_block(tokens, 0) == expected
    assert states == [(0, 2, 4), (1, 4, 4)]
    assert receipt["new_cuda_reads"] == receipt["extra_forwards"] == 0
    assert receipt["original_sha256"] != receipt["observed_sha256"]
