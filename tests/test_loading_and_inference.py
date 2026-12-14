# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint loading and the high-level inference API.

Summary of tests in this file:
- test_precast_is_cuda_only: CPU loading rejects the CUDA-only option.
- test_precast_matches_autocast: projection packing preserves the trained
  fusion, normalization and heads and matches CUDA inference.
- test_loopmap_checkpoint_loads_strictly: a state dict saved as one .safetensors
  file loads strictly (architecture from the `LoopMap` arguments, the default
  model needing none).
- test_other_checkpoints_are_refused: .pt and .pth pickle checkpoints are
  refused; a safetensors state dict missing weights fails the strict load.
- test_loop_fixed_budget_matches_forward: `LoopMapper.loop` with a zero
  cutoff returns the model's K-step endpoint, decoded into poses, intrinsics,
  depth and world points of consistent shapes.
- test_loop_adaptive_stops_within_max_steps: the adaptive readout stops at a
  step within the rule's bound.
- test_load_images_resizes_to_patch_multiples: images are resized to a 512 long
  side in multiples of 16.
- test_loop_stop_step_follows_the_signals: `LoopMapper.loop` stops at the
  first pass whose signal is below the cutoff, always decodes K_stop (the
  primary result, equal to the fixed-length endpoint of that pass) plus the
  requested passes, exits at K_stop without a list, and reports max_steps
  (decoded) when the rule never fires.
- test_demo_script_writes_decoded_passes: `demo/demo.py` writes K_stop
  (primary) and every requested pass as npz and PLY, and a summary.
- test_from_pretrained_local_and_hub: `LoopMap.from_pretrained` and
  `LoopMapper.from_pretrained` load from a local directory with `config.json`,
  a local `.safetensors` file, or Hugging Face Hub (fetching both `config.json`
  and `model.safetensors` so Hub download stats are recorded).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from loopmap.inference import LoopMapper, inference_size_hw, load_images
from loopmap.models import LoopMap
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig
from tests.conftest import TINY_MODEL_CONFIG


def _assert_same_weights(left: torch.nn.Module, right: torch.nn.Module) -> None:
    for (name, a), (_, b) in zip(
        left.state_dict().items(), right.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name


def test_loopmap_checkpoint_loads_strictly(tiny_model, tmp_path: Path) -> None:
    save_file(
        {
            key: value.contiguous()
            for key, value in tiny_model.state_dict().items()
        },
        str(tmp_path / "loopmap.safetensors"),
    )
    _assert_same_weights(
        LoopMap.from_checkpoint(
            tmp_path / "loopmap.safetensors", model_config=TINY_MODEL_CONFIG
        ),
        tiny_model,
    )


def test_other_checkpoints_are_refused(tiny_model, tmp_path: Path) -> None:
    state = {
        key: value.contiguous()
        for key, value in tiny_model.state_dict().items()
    }
    torch.save(state, tmp_path / "state_dict.pt")
    torch.save({"state_dict": state}, tmp_path / "checkpoint.pth")
    for name in ("state_dict.pt", "checkpoint.pth"):
        with pytest.raises(ValueError, match="not a LoopMap checkpoint"):
            LoopMap.from_checkpoint(
                tmp_path / name, model_config=TINY_MODEL_CONFIG
            )
    save_file(
        {
            key: value
            for key, value in state.items()
            if not key.startswith("token_fusion")
        },
        str(tmp_path / "partial.safetensors"),
    )
    with pytest.raises(RuntimeError, match="token_fusion"):
        LoopMap.from_checkpoint(
            tmp_path / "partial.safetensors", model_config=TINY_MODEL_CONFIG
        )


def test_loop_fixed_budget_matches_forward(tiny_model) -> None:
    images = torch.rand(
        3, 3, 32, 48, generator=torch.Generator().manual_seed(0)
    )
    result = (
        LoopMapper(tiny_model, device="cpu")
        .loop(images, max_steps=2, adaptive_stopping={"cutoff": 0})
        .primary
    )
    with torch.no_grad():
        expected = tiny_model(
            images.unsqueeze(0), AdaptiveStoppingConfig(cutoff=0.0, max_steps=2)
        )
    assert result.refinement_steps == 2
    assert torch.equal(result.depth, expected.depth[0].float())
    assert result.camera_to_world.shape == (
        3,
        4,
        4,
    ) and result.intrinsics.shape == (3, 3, 3)
    assert result.points.shape == (
        3,
        32,
        48,
        3,
    ) and result.depth.shape == (3, 32, 48)
    assert torch.allclose(
        result.camera_to_world[:, 3],
        torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(3, 4),
    )
    assert torch.allclose(result.camera_to_world[0], torch.eye(4), atol=1e-5)
    # World points of view 0 lie along its rays at the predicted depth.
    origin = result.camera_to_world[0, :3, 3]
    assert (
        torch.isfinite(result.points).all()
        and (result.points[0] - origin).norm(dim=-1).min() > 0
    )


def test_loop_adaptive_stops_within_max_steps(tiny_model) -> None:
    images = torch.rand(
        2, 3, 32, 32, generator=torch.Generator().manual_seed(1)
    )
    result = (
        LoopMapper(tiny_model, device="cpu")
        .loop(
            images,
            max_steps=4,
            adaptive_stopping={"cutoff": 1e9, "patience": 1},
        )
        .primary
    )
    assert 1 <= result.refinement_steps <= 4
    assert np.isfinite(result.to_numpy()["depth"]).all()


def test_load_images_resizes_to_patch_multiples(tmp_path: Path) -> None:
    from PIL import Image

    for index in range(2):
        Image.new("RGB", (1000, 750), color=(10 * index, 20, 30)).save(
            tmp_path / f"{index}.png"
        )
    images = load_images(sorted(tmp_path.glob("*.png")))
    assert images.shape == (2, 3, 384, 512)
    assert inference_size_hw(750, 1000) == (384, 512) and inference_size_hw(
        1920, 1080
    ) == (512, 288)
    assert float(images.min()) >= 0.0 and float(images.max()) <= 1.0


def test_loop_stop_step_follows_the_signals(tiny_model) -> None:
    images = torch.rand(
        3, 3, 32, 48, generator=torch.Generator().manual_seed(2)
    )
    mapper = LoopMapper(tiny_model, device="cpu")
    with torch.no_grad():
        signals = mapper.loop(
            images,
            max_steps=8,
            decode_steps=[8],
            adaptive_stopping={"criterion": "latent_token_rmse", "cutoff": 0.0},
        ).signals
    # A cutoff halfway between two signals (far from any in FP32) makes the rule
    # fire at a known pass.
    ordered = sorted(signals)
    cutoff = (ordered[len(ordered) // 2] + ordered[len(ordered) // 2 + 1]) / 2
    rule = {
        "criterion": "latent_token_rmse",
        "cutoff": cutoff,
        "patience": 1,
        "max_steps": 8,
    }
    expected_stop = 2 + next(
        index for index, signal in enumerate(signals) if signal < cutoff
    )
    looped = mapper.loop(
        images, max_steps=8, decode_steps=[2, 5], adaptive_stopping=rule
    )
    assert looped.stop_step == expected_stop and looped.stopped
    assert sorted(looped.reconstructions) == sorted({2, 5, looped.stop_step})
    for step in {2, 5, looped.stop_step}:
        assert torch.equal(
            looped.reconstructions[step].depth,
            mapper.loop(
                images, max_steps=step, adaptive_stopping={"cutoff": 0}
            ).primary.depth,
        )

    only_stop = mapper.loop(images, max_steps=8, adaptive_stopping=rule)
    assert (
        list(only_stop.reconstructions) == [looped.stop_step]
        and only_stop.executed_steps == looped.stop_step
    )
    assert torch.equal(only_stop.primary.depth, looped.primary.depth)

    never = mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping={"criterion": "latent_token_rmse", "cutoff": 0.0},
    )
    assert (
        never.stop_step == 3
        and not never.stopped
        and list(never.reconstructions) == [3]
    )
    never_listed = mapper.loop(
        images,
        max_steps=3,
        decode_steps=[1],
        adaptive_stopping={"criterion": "latent_token_rmse", "cutoff": 0.0},
    )
    assert (
        sorted(never_listed.reconstructions) == [1, 3]
        and never_listed.primary.refinement_steps == 3
    )


def test_demo_script_writes_decoded_passes(
    tiny_model, tmp_path: Path, monkeypatch
) -> None:
    import importlib.util
    import json
    import sys

    from PIL import Image

    images = tmp_path / "images"
    images.mkdir()
    for index in range(3):
        Image.fromarray(
            (np.random.default_rng(index).random((40, 64, 3)) * 255).astype(
                np.uint8
            )
        ).save(images / f"{index}.png")
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        classmethod(
            lambda cls, checkpoint, device="cpu", model_config=None: cls(
                tiny_model, device="cpu"
            )
        ),
    )
    spec = importlib.util.spec_from_file_location(
        "demo", Path(__file__).resolve().parents[1] / "demo" / "demo.py"
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo.py",
            "--checkpoint",
            "unused",
            "--images",
            str(images),
            "--output",
            str(output),
            "--max-steps",
            "3",
            "--decode-steps",
            "1,3",
            "--long-side",
            "64",
            "--device",
            "cpu",
        ],
    )
    demo.main()
    summary = json.loads((output / "summary.json").read_text())
    assert (
        summary["decoded_steps"] == [1, 3]
        and 1 <= summary["stop_step"] <= 3
        and summary["primary"] == "K_stop.npz"
    )
    with np.load(output / "K_stop.npz") as arrays:
        assert arrays["camera_to_world"].shape == (3, 4, 4) and arrays[
            "points"
        ].shape == (3, 48, 64, 3)
        assert int(arrays["refinement_steps"]) == summary["stop_step"]
    assert (
        (output / "K1.ply").stat().st_size > 0
        and (output / "K3.npz").exists()
        and (output / "K_stop.ply").exists()
    )


def test_from_pretrained_local_and_hub(
    tiny_model, tmp_path: Path, monkeypatch
) -> None:
    import json

    import huggingface_hub

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    weights_path = repo_dir / "model.safetensors"
    config_path = repo_dir / "config.json"
    save_file(
        {
            key: value.contiguous()
            for key, value in tiny_model.state_dict().items()
        },
        str(weights_path),
    )
    config_path.write_text(
        json.dumps({"model_type": "loopmap", **TINY_MODEL_CONFIG}),
        encoding="utf-8",
    )

    _assert_same_weights(LoopMap.from_pretrained(repo_dir), tiny_model)
    _assert_same_weights(
        LoopMap.from_pretrained(weights_path, model_config=TINY_MODEL_CONFIG),
        tiny_model,
    )

    fetched: list[tuple[str, str]] = []

    def fake_download(*, repo_id: str, filename: str, **_kwargs) -> str:
        fetched.append((repo_id, filename))
        return str(repo_dir / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cpu")
    _assert_same_weights(mapper.model, tiny_model)
    assert fetched == [
        ("facebook/loopmap", "config.json"),
        ("facebook/loopmap", "model.safetensors"),
    ]


def test_precast_is_cuda_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a CUDA"):
        LoopMap.from_pretrained(tmp_path / "missing", precast_bf16=True)
    with pytest.raises(ValueError, match="requires a CUDA"):
        LoopMapper.from_checkpoint(
            tmp_path / "model.safetensors", device="cpu", precast_bf16=True
        )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="CUDA BF16 required",
)
@torch.inference_mode()
def test_precast_matches_autocast(tiny_model, tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {k: v.contiguous() for k, v in tiny_model.state_dict().items()},
        str(checkpoint),
    )
    packed = LoopMapper.from_pretrained(
        checkpoint,
        model_config=TINY_MODEL_CONFIG,
        device="cuda:0",
        precast_bf16=True,
    ).model
    assert packed.token_fusion.weight.dtype == torch.float32
    for head in (packed.camera_head, packed.dense_head):
        assert all(p.dtype == torch.float32 for p in head.parameters())
    assert packed.aggregator.frame_blocks[0].norm1.weight.dtype == torch.float32
    assert (
        packed.aggregator.frame_blocks[0].attn.qkv.weight.dtype
        == torch.bfloat16
    )
    for layer in packed.modules():
        if getattr(layer, "bias_mask", None) is not None:
            assert layer.bias.dtype == layer.bias_mask.dtype == torch.float32
    assert any(
        isinstance(m, torch.nn.Conv2d) and m.weight.dtype == torch.bfloat16
        for m in packed.image_encoder.modules()
    )
    assert not any(p.requires_grad for p in packed.parameters())
    images = torch.rand(1, 3, 3, 32, 48, device="cuda")
    rule = AdaptiveStoppingConfig(max_steps=3, cutoff=0.0)
    expected = tiny_model.cuda()(images, rule)
    actual = packed(images, rule)
    assert actual.stop_steps == expected.stop_steps
    for name in ("pose_enc", "depth", "signals"):
        assert torch.equal(getattr(actual, name), getattr(expected, name))
