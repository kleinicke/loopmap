# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Continuing the refinement loop from a kept state (``LoopState``).

Summary of tests in this file:
- test_resumed_loop_equals_an_uninterrupted_loop: a loop continued from its
  `LoopState` gives bitwise the same passes, signals and K_stop as one loop
  (rule never firing; rule firing inside the continuation); continuing past
  K_stop keeps it and decodes the new last pass; a resumed loop refuses a
  smaller bound and a different stopping rule; the same under the
  memory-efficient schedule, which keeps the dense head's inputs only for
  passes that may be decoded.
- test_return_state_matches_the_plain_loop: `loop(return_state=True)` (the
  resumable schedule) gives the plain `LoopMap.forward` loop's passes.
- test_resumed_keyframe_slam_equals_one_run: a keyframe SLAM run continued from
  its state gives the trajectory and intrinsics of one longer run.
- test_gradio_continue_the_loop_in_both_modes: the Gradio demo's "Continue the
  loop" in Reconstruction mode (from the kept state and recomputed) gives one
  longer loop's passes; in SLAM mode a K_stop that had not fired moves to the
  new last pass, the old one stays as K<old>, and every frame's trajectory is
  the one of a single longer run (skipped without gradio).
"""

from __future__ import annotations

import pytest
import torch

from loopmap.inference import LoopMapper
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from tests.conftest import make_tiny_model

NEVER = {"criterion": "latent_token_rmse", "cutoff": 0.0, "patience": 1}


def _images(seed: int = 3) -> torch.Tensor:
    return torch.rand(
        3, 3, 32, 48, generator=torch.Generator().manual_seed(seed)
    )


@pytest.mark.parametrize("memory_efficient", [False, True])
def test_resumed_loop_equals_an_uninterrupted_loop(
    memory_efficient: bool,
) -> None:
    images = _images()
    mapper = LoopMapper(make_tiny_model(), device="cpu")
    if memory_efficient:
        mapper.model.memory_efficient_inference = MemoryEfficientInference()
    straight = mapper.loop(
        images, max_steps=6, decode_steps=[3, 6], adaptive_stopping=NEVER
    )
    first = mapper.loop(
        images,
        max_steps=3,
        decode_steps=[3],
        adaptive_stopping=NEVER,
        return_state=True,
    )
    assert first.state is not None and first.state.steps_done == 3
    assert not first.stopped and first.stop_step == 3
    resumed = mapper.loop(resume=first.state, max_steps=6, return_state=True)
    assert resumed.executed_steps == 6 and list(resumed.reconstructions) == [6]
    assert resumed.signals == straight.signals and resumed.stop_step == 6
    for step, result in ((3, first), (6, resumed)):
        for name in ("depth", "camera_to_world", "points"):
            assert torch.equal(
                getattr(result.reconstructions[step], name),
                getattr(straight.reconstructions[step], name),
            )

    # A rule that fires inside the continuation: K_stop is found and decoded
    # there, as in one loop.
    cutoff = sorted(straight.signals)[len(straight.signals) // 2] + 1e-12
    rule = {"criterion": "latent_token_rmse", "cutoff": cutoff, "patience": 1}
    whole = mapper.loop(
        images, max_steps=8, decode_steps=[8], adaptive_stopping=rule
    )
    assert whole.stopped
    part = mapper.loop(
        images, max_steps=1, adaptive_stopping=rule, return_state=True
    )
    rest = mapper.loop(resume=part.state, max_steps=8, return_state=True)
    assert rest.stopped and rest.stop_step == whole.stop_step
    assert torch.equal(rest.primary.depth, whole.primary.depth)
    assert torch.equal(rest.latest.depth, whole.reconstructions[8].depth)
    assert rest.signals == whole.signals[: len(rest.signals)]

    # Continuing past K_stop keeps it and decodes the new last pass.
    more = mapper.loop(resume=rest.state, max_steps=10, return_state=True)
    assert more.stop_step == whole.stop_step and list(more.reconstructions) == [
        10
    ]
    with pytest.raises(ValueError, match="must exceed"):
        mapper.loop(resume=more.state, max_steps=10)
    with pytest.raises(ValueError, match="stopping rule"):
        mapper.loop(
            resume=more.state,
            max_steps=12,
            adaptive_stopping={"criterion": "latent_token_rmse", "cutoff": 9.0},
        )


def test_return_state_matches_the_plain_loop() -> None:
    images = _images(5)
    mapper = LoopMapper(make_tiny_model(), device="cpu")
    rule = {"criterion": "latent_token_rmse", "cutoff": 1e9, "patience": 1}
    for adaptive_stopping, decode in ((rule, [1, 4]), (NEVER, None)):
        plain = mapper.loop(
            images,
            max_steps=4,
            decode_steps=decode,
            adaptive_stopping=adaptive_stopping,
        )
        kept = mapper.loop(
            images,
            max_steps=4,
            decode_steps=decode,
            adaptive_stopping=adaptive_stopping,
            return_state=True,
        )
        assert plain.state is None and kept.state is not None
        assert (plain.stop_step, plain.stopped, plain.executed_steps) == (
            kept.stop_step,
            kept.stopped,
            kept.executed_steps,
        )
        assert plain.signals == kept.signals
        assert list(plain.reconstructions) == list(kept.reconstructions)
        for step in plain.reconstructions:
            assert torch.equal(
                plain.reconstructions[step].depth,
                kept.reconstructions[step].depth,
            )


def test_resumed_keyframe_slam_equals_one_run() -> None:
    from loopmap.slam import keyframe_positions, run_keyframe_slam

    mapper = LoopMapper(make_tiny_model(), device="cpu")
    keyframes = keyframe_positions(9, 4)
    images = _images(7)
    whole = run_keyframe_slam(
        mapper, images, keyframes, 9, max_steps=5, adaptive_stopping=NEVER
    )
    part = run_keyframe_slam(
        mapper,
        images,
        keyframes,
        9,
        max_steps=2,
        adaptive_stopping=NEVER,
        return_state=True,
    )
    rest = run_keyframe_slam(
        mapper, None, keyframes, 9, max_steps=5, resume=part.loop.state
    )
    assert rest.loop.stop_step == whole.loop.stop_step == 5
    assert (rest.camera_to_world == whole.camera_to_world).all()
    assert (rest.intrinsics == whole.intrinsics).all()


def _load_gradio_demo(tmp_path):
    import importlib.util
    from argparse import Namespace
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "demo_gradio",
        Path(__file__).resolve().parents[1] / "demo" / "demo_gradio.py",
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    demo.ARGS = Namespace(
        workdir=str(tmp_path / "runs"),
        long_side=64,
        max_points=100_000,
        device="cpu",
        checkpoint="unused",
        sky_model=None,
        keep_states=4,
    )
    demo.MODEL = LoopMapper(make_tiny_model(), device="cpu")
    return demo


def _write_frames(tmp_path, count: int) -> list[str]:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(2)
    paths = []
    for index in range(count):
        path = tmp_path / f"{index:03d}.png"
        Image.fromarray((rng.random((40, 64, 3)) * 255).astype(np.uint8)).save(
            path
        )
        paths.append(str(path))
    return paths


def test_gradio_continue_the_loop_in_both_modes(tmp_path) -> None:
    pytest.importorskip("gradio")
    from pathlib import Path

    import numpy as np

    from loopmap.inference import load_images
    from loopmap.slam import run_keyframe_slam

    demo = _load_gradio_demo(tmp_path)
    frames = _write_frames(tmp_path, 5)

    # Reconstruction mode: K_stop = 2 (the rule fires at once), +2 passes from
    # the kept state, then +1 after the state is dropped (recomputed).
    run_dir, _, _, _ = demo.handle_uploads_and_reset(frames, None, 1.0)
    demo.run_mode(
        demo.RECONSTRUCTION_MODE, run_dir, 2, "",
        10, 0, 0, 0, 0, False, True, False, False, False, False, cutoff=1e9,
    )  # fmt: skip
    _, npz4, _, log4, passes4, _, tum = demo.continue_loop(
        run_dir, 2, True, False, False, False, False
    )
    assert (
        npz4.endswith("K4.npz") and "from pass 2 to 4" in log4 and tum is None
    )
    assert passes4["choices"] == ["K_stop (pass 2)", "K4"]
    demo.STATES.clear()
    _, npz5, _, _, _, _, _ = demo.continue_loop(
        run_dir, 1, True, False, False, False, False
    )
    images = load_images(
        sorted((Path(run_dir) / "images").iterdir()), long_side=64
    )
    straight = demo.MODEL.loop(
        images,
        max_steps=5,
        decode_steps=[4, 5],
        adaptive_stopping={"cutoff": 1e9, "patience": 1},
    )
    for npz, step in ((npz4, 4), (npz5, 5)):
        with np.load(npz) as arrays:
            np.testing.assert_array_equal(
                arrays["depth"], straight.reconstructions[step].depth.numpy()
            )

    # SLAM mode, rule never firing: K_stop moves from 2 to the new last pass 5;
    # the old K_stop is kept as K2 and every frame's trajectory follows.
    run_dir, _, _, _ = demo.handle_uploads_and_reset(frames, None, 1.0)
    outputs = demo.run_mode(
        demo.SLAM_MODE, run_dir, 2, "",
        10, 0, 3, 0, 0, False, True, False, False, False, False, cutoff=0.0,
    )  # fmt: skip
    result_dir = outputs[6]
    _, _, _, log, passes, _, tum = demo.continue_loop(
        result_dir, 3, True, False, False, False, False
    )
    assert passes["choices"] == ["K_stop (pass 5)", "K2"]
    assert passes["value"] == "K_stop (pass 5)" and tum.endswith(
        "trajectory_tum.txt"
    )
    with np.load(Path(result_dir) / "trajectory.npz") as arrays:
        keyframes = arrays["keyframes"]
        resumed = arrays["camera_to_world"]
        assert int(arrays["stop_step"]) == 5
        assert {"camera_to_world_K2", "camera_to_world_K5"} <= set(arrays.files)
    with np.load(Path(result_dir) / "K_stop.npz") as arrays:
        keyframe_images = torch.from_numpy(arrays["images"])
    whole = run_keyframe_slam(
        demo.MODEL,
        keyframe_images,
        keyframes,
        5,
        max_steps=5,
        adaptive_stopping=NEVER,
    )
    np.testing.assert_array_equal(resumed, whole.camera_to_world)
    assert np.loadtxt(tum).shape == (5, 8)
