# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Summary of tests in this file:
# - test_memory_efficient_forward_matches_plain: on a small random LoopMap (CPU,
#   batch of 2, 5 frames), the memory-efficient schedule with chunks of 1, 2 and
#   all frames, and with host offload, returns the plain forward's poses and
#   depths of every reported step (bitwise on CUDA, float32 rounding on CPU).
# - test_retained_outputs_select_the_cached_layers: a memory-efficient step's
#   `dense` outputs equal the plain step's cached layers, `camera` keeps only
#   the final layer's camera and register tokens, `none` keeps nothing; the next
#   latent state equals the plain one in every case, and the camera head decodes
#   the camera-only outputs as the plain ones.
# - test_single_chunk_global_block_runs_the_block_once: a global-attention
#   block whose sequence fits one chunk runs the block's own forward (one QKV
#   projection) and matches the block and the multi-chunk schedule.
# - test_forward_retains_dense_layers_only_for_selectable_passes: forward asks
#   the memory-efficient step for the dense head's cached layers only at a pass
#   it may decode (a requested pass, max_steps, or once the rule can fire), and
#   an adaptive stop still matches the plain forward.
# - test_invalid_options_are_refused: unknown keys, chunks below
#   MIN_CHUNK_TOKENS (or not integers) and a negative offload threshold fail;
#   autograd is refused at run time.
# - test_encoding_and_fusion_respect_batch_wide_frame_budget: a batch of two
#   encodes and fuses every row without exceeding the shared frame budget.
# - test_cuda_schedule_small_tail_matches_with_tolerance: tail kernels can
#   differ on CUDA; compare both retained streams against the plain block.
# - test_cuda_schedule_is_bitwise: on CUDA under bf16 autocast and TF32
#   (benchmark precision), at the production widths (1024 dims, 64-dim heads;
#   tiny heads pick size-dependent attention kernels), chunked and
#   host-offloaded forwards equal the plain schedule bitwise (skipped without
#   CUDA).

from __future__ import annotations

import pytest
import torch
from torch import nn

from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig
from loopmap.models.layers.aggregator import Aggregator
from loopmap.models.memory_efficient_inference import (
    MIN_CHUNK_TOKENS,
    MemoryEfficientInference,
    aggregate_tokens_memory_efficient,
    encode_images_memory_efficient,
    refine_latent_memory_efficient,
    run_global_block_chunked,
)

# Tokens per frame of the small model on 64 x 96 images: 17 camera/register
# tokens + 4 x 6 patches.
_TOKENS_PER_FRAME = 17 + 24


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")


def _small_loopmap(
    seed: int = 0, embed_dim: int = 64, num_heads: int = 4, **model_kwargs
) -> nn.Module:
    """A randomly initialized small LoopMap with 4 aggregator layers."""

    from loopmap.models import LoopMap

    torch.manual_seed(seed)
    model = LoopMap(
        patch_size=16,
        embed_dim=embed_dim,
        depth=4,
        num_heads=num_heads,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
        **model_kwargs,
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".gamma"):
                parameter.fill_(0.1)
            elif name.startswith("token_fusion."):
                # Away from the identity initialization, so the latent state
                # changes the aggregator input.
                parameter.add_(0.05 * torch.randn_like(parameter))
        camera_output = [
            module
            for module in model.camera_head.modules()
            if isinstance(module, nn.Linear)
        ][-1]
        camera_output.bias[3] += 1.0
        camera_output.bias[7:9] += 1.0
    return model.eval()


def _images(
    batch_size: int = 2, num_frames: int = 5, seed: int = 0, device: str = "cpu"
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(
        batch_size, num_frames, 3, 64, 96, generator=generator, device=device
    )


def _schedule(
    frames_per_chunk: int, host_offload_above_patches: int | None = None
) -> MemoryEfficientInference:
    # Temporarily lower the validated minimum just for tiny CPU fixtures.
    chunk_tokens = frames_per_chunk * _TOKENS_PER_FRAME
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "loopmap.models.memory_efficient_inference.MIN_CHUNK_TOKENS",
            chunk_tokens,
        )
        return MemoryEfficientInference(
            chunk_tokens=chunk_tokens,
            host_offload_above_patches=host_offload_above_patches,
        )


def _assert_same(actual, expected, *, bitwise: bool) -> None:
    if isinstance(expected, torch.Tensor):
        actual = actual.to(expected.device)
        if bitwise:
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        return
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_same(actual[key], expected[key], bitwise=bitwise)
        return
    if isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_same(actual_item, expected_item, bitwise=bitwise)
        return
    assert actual == expected


def _forward(
    loopmap: nn.Module,
    images: torch.Tensor,
    schedule: MemoryEfficientInference | None,
    steps=(1, 3),
) -> dict:
    """Every field of a fixed-length loop (a rule that never fires) that decodes
    ``steps``."""
    loopmap.memory_efficient_inference = schedule
    with torch.no_grad():
        return vars(
            loopmap(
                images,
                AdaptiveStoppingConfig(cutoff=0.0, max_steps=steps[-1]),
                decode_steps=steps,
            )
        )


@pytest.mark.parametrize(
    "schedule",
    [
        _schedule(1),
        _schedule(2),
        _schedule(5),
        _schedule(2, host_offload_above_patches=0),
    ],
)
def test_memory_efficient_forward_matches_plain(
    schedule: MemoryEfficientInference,
) -> None:
    loopmap = _small_loopmap()
    images = _images()

    expected = _forward(loopmap, images, None)
    actual = _forward(loopmap, images, schedule)

    _assert_same(actual, expected, bitwise=False)


def test_retained_outputs_select_the_cached_layers() -> None:
    loopmap = _small_loopmap()
    images = _images()
    with torch.no_grad():
        loopmap.memory_efficient_inference = None
        replay_inputs = loopmap.initialize_latent_state(images)
        _, _, latent_state = loopmap.refine_latent_once(
            images, replay_inputs, None
        )
        expected_outputs, patch_token_start, expected_latent = (
            loopmap.refine_latent_once(images, replay_inputs, latent_state)
        )
        expected_pose = loopmap.camera_head(
            expected_outputs, patch_token_start=patch_token_start
        )

        loopmap.memory_efficient_inference = _schedule(2)
        for retained in ("dense", "camera", "none"):
            outputs, _, next_latent = loopmap.refine_latent_once(
                images,
                replay_inputs,
                latent_state,
                retained_outputs=retained,
            )
            _assert_same(next_latent, expected_latent, bitwise=False)
            for layer_index, expected_layer in enumerate(expected_outputs):
                if retained == "dense" or expected_layer is None:
                    _assert_same(
                        outputs[layer_index], expected_layer, bitwise=False
                    )
                elif (
                    retained == "camera"
                    and layer_index == len(expected_outputs) - 1
                ):
                    _assert_same(
                        outputs[layer_index],
                        expected_layer[:, :, :patch_token_start],
                        bitwise=False,
                    )
                else:
                    assert outputs[layer_index] is None
            if retained != "none":
                _assert_same(
                    loopmap.camera_head(
                        outputs, patch_token_start=patch_token_start
                    ),
                    expected_pose,
                    bitwise=False,
                )


def test_single_chunk_global_block_runs_the_block_once() -> None:
    loopmap = _small_loopmap()
    block = next(
        block
        for block, kind in zip(
            loopmap.aggregator.inter_frame_blocks,
            loopmap.aggregator.inter_frame_attention_types,
            strict=True,
        )
        if kind == "global"
    )
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(2, 3 * _TOKENS_PER_FRAME, 64, generator=generator)
    qkv_calls = []
    hook = block.attn.qkv.register_forward_hook(
        lambda *args: qkv_calls.append(None)
    )
    try:
        with torch.no_grad():
            expected = block(tokens, None)
            qkv_calls.clear()
            single_chunk = tokens.clone()
            run_global_block_chunked(block, single_chunk, tokens.shape[1])
            assert len(qkv_calls) == 1
            chunked = tokens.clone()
            run_global_block_chunked(block, chunked, _TOKENS_PER_FRAME)
    finally:
        hook.remove()

    _assert_same(single_chunk, expected, bitwise=False)
    _assert_same(chunked, expected, bitwise=False)


def test_forward_retains_dense_layers_only_for_selectable_passes() -> None:
    loopmap = _small_loopmap()
    images = _images()
    loopmap.memory_efficient_inference = _schedule(2)
    refine_latent_once = loopmap.refine_latent_once
    requested = []

    def recording_refine(images, replay_inputs, latent_state, retained="dense"):
        requested.append(retained)
        return refine_latent_once(images, replay_inputs, latent_state, retained)

    with pytest.MonkeyPatch.context() as patch, torch.no_grad():
        patch.setattr(loopmap, "refine_latent_once", recording_refine)
        loopmap(
            images,
            AdaptiveStoppingConfig(cutoff=0.0, max_steps=4),
            decode_steps=[2],
        )
        assert requested == ["none", "dense", "none", "dense"]

        requested.clear()
        adaptive = AdaptiveStoppingConfig(cutoff=1e9, patience=2, max_steps=4)
        actual = vars(loopmap(images, adaptive))
        assert requested == ["none", "none", "dense"]

    loopmap.memory_efficient_inference = None
    with torch.no_grad():
        expected = vars(loopmap(images, adaptive))
    assert expected["stop_steps"] == [3, 3]
    _assert_same(actual, expected, bitwise=False)


def test_invalid_options_are_refused() -> None:
    for options in (
        {"chunk": 65536},
        {"chunk_tokens": MIN_CHUNK_TOKENS - 1},
        {"chunk_tokens": 65536.0},
        {"chunk_tokens": True},
        {"chunk_tokens": 65536, "host_offload_above_patches": -1},
        {"host_offload_above_patches": True},
    ):
        with pytest.raises(ValueError, match="memory_efficient"):
            MemoryEfficientInference.from_mapping(options)
        if "chunk" not in options:
            with pytest.raises(ValueError, match="memory_efficient"):
                MemoryEfficientInference(**options)
    assert MemoryEfficientInference.from_mapping(
        {"chunk_tokens": 65536, "host_offload_above_patches": 0}
    ).offloads(1)

    loopmap = _small_loopmap()
    loopmap.memory_efficient_inference = _schedule(2)
    with pytest.raises(RuntimeError, match="no_grad"):
        loopmap(_images())


@torch.no_grad()
def test_encoding_and_fusion_respect_batch_wide_frame_budget() -> None:
    config = MemoryEfficientInference(chunk_tokens=MIN_CHUNK_TOKENS)
    batch, frames, dim = 2, 300, 8
    patches, prefix_count = 24, 17
    markers = torch.arange(batch * frames, dtype=torch.float32).view(
        batch, frames
    )
    images = markers[..., None, None, None].expand(-1, -1, 3, 64, 96)
    prefix = -markers[..., None, None].expand(-1, -1, prefix_count, dim)
    encoder_rows = []
    fusion_rows = []

    def encode(x):
        encoder_rows.append(x.shape[0] * x.shape[1] * _TOKENS_PER_FRAME)
        return x[:, :, 0, 0, 0].reshape(-1, 1, 1).expand(-1, patches, dim)

    def fuse(original, latent):
        fusion_rows.append(original.numel() // dim)
        return original + latent

    encoded = encode_images_memory_efficient(encode, images, prefix, 16, config)
    expected = torch.cat(
        (prefix, markers[..., None, None].expand(-1, -1, patches, dim)), dim=2
    )
    torch.testing.assert_close(encoded, expected, atol=0, rtol=0)
    aggregator = Aggregator(
        embed_dim=dim,
        num_heads=1,
        depth=0,
        register_attention_block_indices=(),
        cached_layer_indices=(),
    ).eval()
    _, fused = refine_latent_memory_efficient(
        aggregator,
        fuse,
        encoded,
        torch.ones_like(encoded),
        (4, 6),
        config,
        "none",
        images.device,
    )
    torch.testing.assert_close(fused, expected + 1, atol=0, rtol=0)
    for counts in (encoder_rows, fusion_rows):
        assert max(counts) <= config.chunk_tokens
        assert sum(counts) == batch * frames * _TOKENS_PER_FRAME


@pytest.mark.cuda
@torch.no_grad()
def test_cuda_schedule_small_tail_matches_with_tolerance() -> None:
    _skip_if_no_cuda()
    torch.manual_seed(0)
    aggregator = (
        Aggregator(
            embed_dim=1024,
            num_heads=16,
            depth=1,
            register_attention_block_indices=(),
            cached_layer_indices=(0,),
        )
        .cuda()
        .eval()
    )
    for block in (*aggregator.frame_blocks, *aggregator.inter_frame_blocks):
        block.ls1.gamma.fill_(0.1)
        block.ls2.gamma.fill_(0.1)
    # 8,200 total tokens: eight final queries and one final frame (41 tokens).
    tokens = torch.randn(1, 200, _TOKENS_PER_FRAME, 1024, device="cuda")
    config = MemoryEfficientInference(chunk_tokens=MIN_CHUNK_TOKENS)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = aggregator(tokens, (4, 6))[0]
        actual = aggregate_tokens_memory_efficient(
            aggregator,
            tokens.clone(),
            aggregator.patch_rope((4, 6), tokens.device),
            config,
            "dense",
            tokens.device,
        )[0]
    # The tail can dispatch a different kernel; allow bf16 rounding without
    # permitting a missing update or a mix-up between the two streams.
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=8e-3)


@pytest.mark.cuda
def test_cuda_schedule_is_bitwise() -> None:
    _skip_if_no_cuda()

    loopmap = _small_loopmap(embed_dim=1024, num_heads=16).cuda()
    # 300 frames x 41 tokens: chunks of 8,192 tokens (199 frames) split both
    # frame and global work.
    images = _images(batch_size=1, num_frames=300, device="cuda")
    use_fp32_precision = hasattr(torch.backends.cuda.matmul, "fp32_precision")
    if use_fp32_precision:
        previous = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    else:
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = _forward(loopmap, images, None, steps=(1, 2))
            for schedule in (
                MemoryEfficientInference(chunk_tokens=MIN_CHUNK_TOKENS),
                MemoryEfficientInference(
                    chunk_tokens=MIN_CHUNK_TOKENS, host_offload_above_patches=0
                ),
            ):
                _assert_same(
                    _forward(loopmap, images, schedule, steps=(1, 2)),
                    expected,
                    bitwise=True,
                )
                loopmap.memory_efficient_inference = None
    finally:
        if use_fp32_precision:
            torch.backends.cuda.matmul.fp32_precision = previous
        else:
            torch.backends.cuda.matmul.allow_tf32 = previous
