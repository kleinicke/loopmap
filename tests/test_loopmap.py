# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the LoopMap model (``loopmap/models/loopmap.py``): latent-state
recurrence and linear fusion.

Summary of tests in this file:
- test_loopmap_requires_final_cached_layer: recurrence needs final-layer
  features.
- test_identity_fusion_reuses_raw_tokens: the identity-initialized fusion starts
  every pass from x_0.
- test_trained_fusion_can_reuse_post_inter_frame_tokens: a learned fusion feeds
  the previous pass's final-layer inter-frame tokens back into the aggregator
  input.
- test_loopmap_restarts_from_base_tokens: separate trajectories share one start
  rule.
- test_loopmap_decodes_only_requested_steps: with a rule that never fires,
  forward runs max_steps passes and decodes only the requested passes and the
  last one.
- test_forward_stops_at_first_pass_below_cutoff: on scripted latent changes,
  forward stops at the first pass whose signal is below the cutoff, decodes only
  that pass, exits there, and keeps running for a later requested pass.
- test_forward_patience_and_never_firing: patience 2 delays the stop by one
  pass; a rule that never fires ends at max_steps with stopped=False and one
  signal per transition.
- test_forward_stops_each_sample_of_a_batch: every sample keeps its own stop
  pass and endpoint; the loop runs until the last sample stops.
- test_forward_rejects_decode_steps_beyond_max_steps: requested passes must lie
  in [1, max_steps].
- test_image_sizes_must_be_patch_multiples: images whose height or width is not
  a multiple of the patch size are refused; at multiples the depth comes out at
  the input size.
- test_special_tokens_give_the_first_view_its_own_variant: LoopMap owns the
  camera and register tokens; view 0 of every sequence takes their first
  variant, the other views the second.
- test_forward_reuses_replay_inputs: forward with the replay inputs of
  ``initialize_latent_state`` skips the image encoder, leaves the inputs
  unchanged and returns the same result as without them.
- test_fresh_model_has_bias_masks_and_finite_outputs: a freshly constructed
  LoopMap sets every QKV bias mask (aggregator zero in the image encoder and the
  aggregator, camera head 1/0/1 over q/k/v) and every layer-scale gamma, and its
  forward is finite.
"""

import pytest
import torch
from torch import nn

from loopmap.models import loopmap as loopmap_module
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig
from loopmap.models.layers import image_encoder as image_encoder_module
from loopmap.models.loopmap import LoopMap


def _fixed(max_steps: int) -> AdaptiveStoppingConfig:
    """A rule that never fires (the signal is non-negative): exactly max_steps
    passes."""
    return AdaptiveStoppingConfig(cutoff=0.0, max_steps=max_steps)


class _ToyPatchEmbed(nn.Module):
    """Zero patch tokens for every patch of every image."""

    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

    def forward(self, images):
        num_images, _, height, width = images.shape
        patch_count = (height // self.patch_size) * (width // self.patch_size)
        return images.new_zeros(num_images, patch_count, self.embed_dim)


class _ToyAggregator(nn.Module):
    def __init__(self, embed_dim: int, **kwargs) -> None:
        super().__init__()
        self.depth = kwargs["depth"]
        self.input_states: list[torch.Tensor] = []

    def forward(self, tokens, _patch_grid_hw):
        self.input_states.append(tokens.detach().clone())
        outputs = [None] * self.depth
        for layer_idx in range(self.depth):
            frame_features = tokens + 10
            post_inter_frame_features = tokens + 1
            outputs[layer_idx] = torch.cat(
                [frame_features, post_inter_frame_features], dim=-1
            )
            tokens = post_inter_frame_features
        return outputs


class _ToyCameraHead(nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.call_count = 0

    def forward(self, outputs, patch_token_start):
        del patch_token_start
        self.call_count += 1
        return outputs[-1][:, :, 0, :9]


class _ToyDenseHead(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.intermediate_layer_idx = tuple(kwargs["intermediate_layer_idx"])

    def forward(self, outputs, images, patch_token_start):
        del outputs, patch_token_start
        shape = (*images.shape[:2], *images.shape[-2:], 1)
        return images.new_ones(shape)


@pytest.fixture
def toy_loopmap(monkeypatch: pytest.MonkeyPatch) -> LoopMap:
    monkeypatch.setattr(
        image_encoder_module, "_build_patch_embed", _ToyPatchEmbed
    )
    monkeypatch.setattr(loopmap_module, "Aggregator", _ToyAggregator)
    monkeypatch.setattr(loopmap_module, "CameraHead", _ToyCameraHead)
    monkeypatch.setattr(loopmap_module, "DenseHead", _ToyDenseHead)
    model = LoopMap(
        patch_size=2,
        embed_dim=12,
        depth=1,
        num_heads=1,
        num_register_tokens=1,
        register_attention_block_indices=[],
        cached_layer_indices=(0,),
    )
    # Zero special tokens, like the toy patch tokens, so x_0 is all zeros and
    # the toy outputs are exact.
    with torch.no_grad():
        model.camera_token.zero_()
        model.register_token.zero_()
    return model


def test_loopmap_requires_final_cached_layer() -> None:
    with pytest.raises(ValueError, match="final aggregator layer"):
        LoopMap(
            depth=2,
            cached_layer_indices=(0,),
        )


def test_identity_fusion_reuses_raw_tokens(
    toy_loopmap: LoopMap,
) -> None:
    images = torch.zeros(1, 2, 3, 4, 4)

    output = toy_loopmap(images, _fixed(2), decode_steps=[1])

    input_states = toy_loopmap.aggregator.input_states
    assert len(input_states) == 2
    torch.testing.assert_close(input_states[1], input_states[0])
    assert output.decoded[1][0][0, 0, 0] == 10
    assert output.pose_enc[0, 0, 0] == 10 and output.stop_steps == [2]


def test_trained_fusion_can_reuse_post_inter_frame_tokens(
    toy_loopmap: LoopMap,
) -> None:
    with torch.no_grad():
        fusion = toy_loopmap.token_fusion
        fusion.weight.zero_()
        fusion.bias.zero_()
        fusion.weight[:, toy_loopmap.embed_dim :].copy_(
            torch.eye(toy_loopmap.embed_dim),
        )
    images = torch.zeros(1, 2, 3, 4, 4)

    output = toy_loopmap(images, _fixed(2))

    input_states = toy_loopmap.aggregator.input_states
    torch.testing.assert_close(input_states[1], input_states[0] + 1)
    assert output.pose_enc[0, 0, 0] == 11


def test_loopmap_restarts_from_base_tokens(
    toy_loopmap: LoopMap,
) -> None:
    images = torch.zeros(1, 2, 3, 4, 4)

    toy_loopmap(images, _fixed(2))
    first_start = toy_loopmap.aggregator.input_states[0]
    toy_loopmap(images, _fixed(1))
    second_start = toy_loopmap.aggregator.input_states[2]

    torch.testing.assert_close(first_start, second_start)


def test_loopmap_decodes_only_requested_steps(
    toy_loopmap: LoopMap,
) -> None:
    images = torch.zeros(1, 2, 3, 4, 4)

    output = toy_loopmap(images, _fixed(3), decode_steps=[1])

    assert (
        list(output.decoded) == [1]
        and output.stop_steps == [3]
        and output.stopped == [False]
    )
    assert output.executed_steps == 3 and output.signals.shape == (2, 1)
    assert toy_loopmap.camera_head.call_count == 2
    assert len(toy_loopmap.aggregator.input_states) == 3


def test_fresh_model_has_bias_masks_and_finite_outputs() -> None:
    torch.manual_seed(0)
    model = LoopMap(
        embed_dim=64,
        depth=4,
        num_heads=4,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
    ).eval()
    masks = {
        name: buffer
        for name, buffer in model.named_buffers()
        if name.endswith("bias_mask")
    }
    zero_masks = [
        mask
        for name, mask in masks.items()
        if name.startswith(("image_encoder.", "aggregator."))
    ]
    head_masks = [
        mask for name, mask in masks.items() if name.startswith("camera_head.")
    ]
    assert (
        zero_masks
        and head_masks
        and len(masks) == len(zero_masks) + len(head_masks)
    )
    assert all(torch.equal(mask, torch.zeros_like(mask)) for mask in zero_masks)
    for mask in head_masks:
        third = mask.numel() // 3
        assert torch.equal(
            mask,
            torch.cat(
                [torch.ones(third), torch.zeros(third), torch.ones(third)]
            ),
        )
    gammas = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith(".gamma")
    ]
    assert gammas and all(
        torch.equal(gamma, torch.full_like(gamma, 1e-5)) for gamma in gammas
    )
    with torch.no_grad():
        output = model(torch.rand(1, 2, 3, 32, 48), _fixed(2))
    assert all(
        torch.isfinite(value).all() for value in (output.pose_enc, output.depth)
    )


def _script(
    monkeypatch: pytest.MonkeyPatch, model: LoopMap, increments
) -> dict:
    """Replace the model's passes: the latent state starts at ones and grows by
    ``increments(step)`` ((B,) or scalar) into pass ``step``, so every token's
    change, and both terms of the signal, equal the increment (signal = 2x).
    Decoding fills the endpoint with its pass number."""
    calls = {"refine": 0, "decode": []}

    def refine_latent_once(
        images,
        replay_inputs,
        latent_state,
        retained_outputs="dense",
    ):
        calls["refine"] += 1
        step = calls["refine"]
        if latent_state is None:
            return [step], 2, torch.ones(images.shape[0], images.shape[1], 4, 2)
        return (
            [step],
            2,
            latent_state
            + torch.as_tensor(increments(step), dtype=torch.float32).reshape(
                -1, 1, 1, 1
            ),
        )

    def decode_refinement(images, outputs, patch_token_start):
        calls["decode"].append(outputs[0])
        batch_size, num_frames = images.shape[:2]
        marker = float(outputs[0])
        return (
            torch.full((batch_size, num_frames, 9), marker),
            torch.full((batch_size, num_frames, 4, 4), marker),
        )

    monkeypatch.setattr(model, "initialize_latent_state", lambda images: None)
    monkeypatch.setattr(model, "refine_latent_once", refine_latent_once)
    monkeypatch.setattr(model, "decode_refinement", decode_refinement)
    return calls


def test_forward_stops_at_first_pass_below_cutoff(
    toy_loopmap: LoopMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = torch.zeros(1, 2, 3, 4, 4)
    # Signal 0.04 into pass 2, 0.002 after
    rule = AdaptiveStoppingConfig.from_mapping({"cutoff": 0.01, "max_steps": 6})
    calls = _script(
        monkeypatch, toy_loopmap, lambda step: 0.02 if step == 2 else 0.001
    )
    output = toy_loopmap(images, rule)
    assert (
        output.stop_steps == [3]
        and output.stopped == [True]
        and output.executed_steps == 3
    )
    assert (
        output.pose_enc[0, 0, 0] == 3
        and output.depth[0, 0, 0, 0] == 3
        and calls["decode"] == [3]
    )
    torch.testing.assert_close(
        output.signals[:, 0], torch.tensor([0.04, 0.002])
    )

    calls = _script(
        monkeypatch, toy_loopmap, lambda step: 0.02 if step == 2 else 0.001
    )
    later = toy_loopmap(images, rule, decode_steps=[5])
    assert (
        later.stop_steps == [3]
        and later.pose_enc[0, 0, 0] == 3
        and later.executed_steps == 5
    )
    assert (
        list(later.decoded) == [5]
        and later.decoded[5][0][0, 0, 0] == 5
        and calls["decode"] == [3, 5]
    )
    # No signal after every sample has stopped
    assert later.signals.shape == (
        2,
        1,
    )


def test_forward_patience_and_never_firing(
    toy_loopmap: LoopMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = torch.zeros(1, 2, 3, 4, 4)
    _script(monkeypatch, toy_loopmap, lambda step: 0.02 if step == 2 else 0.001)
    patient = toy_loopmap(
        images,
        AdaptiveStoppingConfig.from_mapping(
            {"cutoff": 0.01, "patience": 2, "max_steps": 6}
        ),
    )
    assert patient.stop_steps == [4] and patient.pose_enc[0, 0, 0] == 4

    _script(monkeypatch, toy_loopmap, lambda step: 0.001)
    never = toy_loopmap(images, _fixed(4), decode_steps=[2])
    assert (
        never.stop_steps == [4]
        and never.stopped == [False]
        and never.pose_enc[0, 0, 0] == 4
    )
    assert (
        sorted(never.decoded) == [2]
        and never.signals.shape == (3, 1)
        and never.executed_steps == 4
    )


def test_forward_stops_each_sample_of_a_batch(
    toy_loopmap: LoopMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = torch.zeros(3, 2, 3, 4, 4)
    # Sample 0 settles into pass 3, sample 1 into pass 5, sample 2 never (cutoff
    # 0.01: increments below 0.005 fire).
    increments = {
        2: [0.02, 0.02, 0.02],
        3: [0.001, 0.02, 0.02],
        4: [0.001, 0.02, 0.02],
    }
    calls = _script(
        monkeypatch,
        toy_loopmap,
        lambda step: increments.get(step, [0.001, 0.001, 0.02]),
    )
    output = toy_loopmap(
        images,
        AdaptiveStoppingConfig.from_mapping({"cutoff": 0.01, "max_steps": 6}),
    )
    assert (
        output.stop_steps == [3, 5, 6]
        and output.stopped == [True, True, False]
        and output.executed_steps == 6
    )
    assert output.pose_enc[:, 0, 0].tolist() == [3.0, 5.0, 6.0] and calls[
        "decode"
    ] == [3, 5, 6]
    assert output.signals.shape == (5, 3)

    increments[5] = [0.001, 0.001, 0.001]
    calls = _script(
        monkeypatch,
        toy_loopmap,
        lambda step: increments.get(step, [0.001, 0.001, 0.02]),
    )
    early = toy_loopmap(
        images,
        AdaptiveStoppingConfig.from_mapping({"cutoff": 0.01, "max_steps": 8}),
    )
    assert (
        early.stop_steps == [3, 5, 5]
        and early.executed_steps == 5
        and calls["decode"] == [3, 5]
    )


def test_forward_rejects_decode_steps_beyond_max_steps(
    toy_loopmap: LoopMap,
) -> None:
    with pytest.raises(ValueError, match="decode_steps"):
        toy_loopmap(torch.zeros(1, 2, 3, 4, 4), _fixed(2), decode_steps=[3])


def test_special_tokens_give_the_first_view_its_own_variant(
    toy_loopmap: LoopMap,
) -> None:
    assert {"camera_token", "register_token"} <= {
        name for name, _ in toy_loopmap.named_parameters()
    }
    with torch.no_grad():
        toy_loopmap.camera_token.copy_(
            torch.tensor([1.0, 2.0])
            .view(1, 2, 1, 1)
            .expand_as(toy_loopmap.camera_token)
        )
        toy_loopmap.register_token.copy_(
            torch.tensor([3.0, 4.0])
            .view(1, 2, 1, 1)
            .expand_as(toy_loopmap.register_token)
        )
    tokens = toy_loopmap.special_tokens(batch_size=2, num_frames=3).view(
        2, 3, 2, -1
    )
    assert tokens.shape == (2, 3, 1 + 1, toy_loopmap.embed_dim)
    assert (tokens[:, 0, 0] == 1).all() and (tokens[:, 1:, 0] == 2).all()
    assert (tokens[:, 0, 1] == 3).all() and (tokens[:, 1:, 1] == 4).all()


def test_image_sizes_must_be_patch_multiples() -> None:
    model = LoopMap(
        embed_dim=64,
        depth=4,
        num_heads=4,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
    ).eval()
    for height, width in ((33, 48), (32, 40)):
        with (
            torch.no_grad(),
            pytest.raises(ValueError, match="multiple of the patch size"),
        ):
            model(torch.rand(1, 2, 3, height, width), _fixed(1))
    with torch.no_grad():
        output = model(torch.rand(1, 2, 3, 32, 48), _fixed(1))
    assert output.depth.shape == (1, 2, 32, 48)


def test_forward_reuses_replay_inputs(tiny_model: nn.Module) -> None:
    images = torch.rand(
        1, 3, 3, 32, 48, generator=torch.Generator().manual_seed(0)
    )
    stopping = AdaptiveStoppingConfig(cutoff=0.0, max_steps=2)
    with torch.no_grad():
        expected = tiny_model(images, stopping, decode_steps=[1])
        replay_inputs = tiny_model.initialize_latent_state(images)
        original_tokens = replay_inputs.original_tokens.clone()

        def no_encoding(images):
            raise AssertionError("forward encoded the images again")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tiny_model, "initialize_latent_state", no_encoding)
            actual = tiny_model(
                images, stopping, decode_steps=[1], replay_inputs=replay_inputs
            )

    assert torch.equal(replay_inputs.original_tokens, original_tokens)
    torch.testing.assert_close(actual.depth, expected.depth)
    torch.testing.assert_close(actual.pose_enc, expected.pose_enc)
    torch.testing.assert_close(actual.decoded[1][1], expected.decoded[1][1])
