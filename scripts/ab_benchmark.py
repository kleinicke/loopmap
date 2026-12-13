"""A/B benchmark of two LoopMap checkouts (e.g. ``main`` and a PR branch).

Runs every case in a fresh process per checkout (``PYTHONPATH`` = that
checkout), on the same checkpoint and the same seeded images, and prints a
Markdown table: warm time, peak CUDA memory, and the largest depth / pose
difference between the two checkouts.

    git worktree add ../loopmap-main origin/main
    python scripts/ab_benchmark.py --base ../loopmap-main --head . \\
        --checkpoint model.safetensors --frames 8 32 --tf32

Cases: schedule (plain, memory-efficient, memory-efficient with host
offload) x stopping rule (``fixed``: exactly ``--max-steps`` passes, decoding
the last; ``adaptive``: the default rule, bounded by ``--max-steps``) x frame
count. ``--images`` takes a folder of real frames (the adaptive rule stops
earlier on real scenes than on noise); without it the images are seeded noise.
With ``--replay``, the head also times a second loop that reuses the encoded
images (``forward(..., replay_inputs=...)``).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MIB = 1024**2
SCHEDULES = ("plain", "memory_efficient", "offload")
RULES = ("fixed", "adaptive")


def _images(args: argparse.Namespace, frames: int):
    import torch
    import torch.nn.functional as F

    if args.images is None:
        generator = torch.Generator().manual_seed(0)
        return torch.rand(
            frames, 3, args.height, args.width, generator=generator
        )
    import numpy as np
    from PIL import Image

    paths = sorted(
        path
        for path in Path(args.images).iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:frames]
    if len(paths) < frames:
        raise SystemExit(f"{args.images} has fewer than {frames} images")
    images = torch.stack(
        [
            torch.from_numpy(np.asarray(Image.open(path).convert("RGB")))
            .permute(2, 0, 1)
            .float()
            / 255
            for path in paths
        ]
    )
    return F.interpolate(
        images, (args.height, args.width), mode="bilinear", antialias=True
    )


def _worker(args: argparse.Namespace) -> None:
    import torch

    from loopmap.models import LoopMap
    from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig
    from loopmap.models.memory_efficient_inference import (
        MemoryEfficientInference,
    )

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cuda = args.device == "cuda"
    model = LoopMap.from_checkpoint(
        args.checkpoint,
        model_config=json.loads(args.model_config)
        if args.model_config
        else None,
        device=args.device,
    )
    model.memory_efficient_inference = {
        "plain": None,
        "memory_efficient": MemoryEfficientInference(),
        "offload": MemoryEfficientInference(host_offload_above_patches=0),
    }[args.schedule]
    stopping = (
        AdaptiveStoppingConfig(cutoff=0.0, max_steps=args.max_steps)
        if args.rule == "fixed"
        else AdaptiveStoppingConfig(max_steps=args.max_steps)
    )
    images = _images(args, args.frame_count).to(args.device).unsqueeze(0)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def run(**kwargs):
        sync()
        started = time.perf_counter()
        output = model(images, stopping, **kwargs)
        sync()
        return output, time.perf_counter() - started

    record: dict[str, object] = {}
    with torch.inference_mode():
        try:
            run()  # warm-up
            times = []
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                output, seconds = run()
                times.append(seconds)
            record["seconds"] = sorted(times)[len(times) // 2]
            record["peak_mib"] = (
                torch.cuda.max_memory_allocated() / MIB if cuda else 0.0
            )
            record["stop_steps"] = output.stop_steps
            record["executed_steps"] = output.executed_steps
            torch.save(
                {
                    "depth": output.depth.float().cpu(),
                    "pose_enc": output.pose_enc.float().cpu(),
                },
                args.save,
            )
            if (
                args.replay
                and "replay_inputs"
                in inspect.signature(model.forward).parameters
            ):
                replay_inputs = model.initialize_latent_state(images)
                _, seconds = run(replay_inputs=replay_inputs)
                record["replay_seconds"] = seconds
        except torch.OutOfMemoryError:
            record["status"] = "OOM"
    print(json.dumps(record))


def _run_case(
    args: argparse.Namespace, repo: Path, case: dict, save: Path
) -> dict:
    command = [
        sys.executable,
        __file__,
        "--worker",
        "--checkpoint",
        str(args.checkpoint),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--max-steps",
        str(args.max_steps),
        "--repeats",
        str(args.repeats),
        "--schedule",
        case["schedule"],
        "--rule",
        case["rule"],
        "--frame-count",
        str(case["frames"]),
        "--save",
        str(save),
        "--device",
        args.device,
    ]
    if args.model_config:
        command += ["--model-config", args.model_config]
    if args.images is not None:
        command += ["--images", str(args.images)]
    if args.tf32:
        command.append("--tf32")
    if args.replay:
        command.append("--replay")
    environment = dict(os.environ, PYTHONPATH=str(repo.resolve()))
    result = subprocess.run(
        command, env=environment, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return {"status": f"exit {result.returncode}"}
    return json.loads(result.stdout.strip().splitlines()[-1])


def _max_diff(base: Path, head: Path) -> tuple[float, float]:
    import torch

    a, b = torch.load(base), torch.load(head)
    return tuple(
        (a[name] - b[name]).abs().max().item() for name in ("depth", "pose_enc")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--frame-count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--base", type=Path, help="checkout to compare against")
    parser.add_argument("--head", type=Path, help="checkout under test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--width", type=int, default=624)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--schedule", choices=SCHEDULES, nargs="+")
    parser.add_argument("--rule", choices=RULES, nargs="+")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--json", type=Path, help="also write the records")
    parser.add_argument(
        "--device", default="cuda", help="cpu only checks the script itself"
    )
    parser.add_argument(
        "--model-config", help="JSON LoopMap arguments (small test models)"
    )
    args = parser.parse_args()

    if args.worker:
        args.schedule, args.rule = args.schedule[0], args.rule[0]
        _worker(args)
        return
    if args.base is None or args.head is None:
        parser.error("--base and --head are required")

    records = []
    print(
        "| schedule | rule | frames | stop | base s | head s | speed-up |"
        " base peak MiB | head peak MiB | max depth diff | max pose diff |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as scratch:
        for schedule in args.schedule or SCHEDULES:
            for rule in args.rule or RULES:
                for frames in args.frames:
                    case = {
                        "schedule": schedule,
                        "rule": rule,
                        "frames": frames,
                    }
                    saves = [Path(scratch) / f"{side}.pt" for side in "bh"]
                    base = _run_case(args, args.base, case, saves[0])
                    head = _run_case(args, args.head, case, saves[1])
                    record = {**case, "base": base, "head": head}
                    records.append(record)
                    if "seconds" not in base or "seconds" not in head:
                        print(
                            f"| {schedule} | {rule} | {frames} | - |"
                            f" {base.get('status', '-')} |"
                            f" {head.get('status', '-')} | | | | | |"
                        )
                        continue
                    depth_diff, pose_diff = _max_diff(*saves)
                    record["max_depth_diff"] = depth_diff
                    record["max_pose_diff"] = pose_diff
                    print(
                        f"| {schedule} | {rule} | {frames} |"
                        f" {head['stop_steps'][0]} |"
                        f" {base['seconds']:.3f} | {head['seconds']:.3f} |"
                        f" {base['seconds'] / head['seconds']:.2f}x |"
                        f" {base['peak_mib']:.0f} | {head['peak_mib']:.0f} |"
                        f" {depth_diff:.2e} | {pose_diff:.2e} |",
                        flush=True,
                    )
    if args.replay:
        print("\nHead, second loop reusing the encoded images:")
        for record in records:
            if "replay_seconds" in record["head"]:
                print(
                    f"- {record['schedule']} {record['rule']}"
                    f" {record['frames']} frames:"
                    f" {record['head']['seconds']:.3f} s ->"
                    f" {record['head']['replay_seconds']:.3f} s"
                )
    if args.json is not None:
        args.json.write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
