<div align="center">

<img src="assets/logo.png#gh-light-mode-only" width="380" alt="LoopMap">
<img src="assets/logo_dark.png#gh-dark-mode-only" width="380" alt="LoopMap">

<h3>Structure-from-Motion by Looping a Feedforward Transformer</h3>

<a href="https://facebookresearch.github.io/loopmap/assets/loopmap.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://arxiv.org/abs/2612.10865"><img src="https://img.shields.io/badge/arXiv-2612.10865-b31b1b" alt="arXiv:2612.10865"></a>
<a href="https://facebookresearch.github.io/loopmap/"><img src="https://img.shields.io/badge/Project_Page-LoopMap-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/facebook/loopmap"><img src="https://img.shields.io/badge/Hugging_Face-Weights-orange" alt="Hugging Face Weights"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-FAIR_Noncommercial-80b918" alt="License: FAIR Noncommercial Research"></a>

<p>
  <a href="https://lpanaf.github.io/">Linfei Pan</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup>1</sup> &nbsp;
  <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup>1,2</sup> &nbsp;
  <a href="https://www.linkedin.com/in/duncan-zauss/">Duncan Zauss</a><sup>1</sup> &nbsp;
  <a href="https://infinity1096.github.io/">Yuchen Zhang</a><sup>2</sup>
  <br>
  <a href="https://scholar.google.com/citations?user=I-t1ZrYAAAAJ">Manuel Lopez-Antequera</a><sup>1</sup> &nbsp;
  <a href="https://phogzone.com/">Peter Hedman</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup>1</sup> &nbsp;
  <a href="https://demuc.de/">Johannes Schönberger</a><sup>1</sup>
</p>

<sup>1</sup>Meta Reality Labs &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University

</div>

<p align="center">
  <img src="assets/highlights.png#gh-light-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
  <img src="assets/highlights_dark.png#gh-dark-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
</p>

<p align="center">
  <img src="assets/teaser_kitti.gif" width="100%" alt="LoopMap refining the KITTI 00 trajectory over loop iterations">
  <br>
  <sub><b>Iterative refinement in latent space.</b> KITTI 00, 1,024 frames: every loop iteration <i>K</i> corrects the previous
  estimate, first globally (like motion averaging), then locally (like bundle adjustment). Pose AUC@5° rises from 4.1 at
  <i>K</i> = 1 to 71.2 at <i>K</i> = 12; a single pass of VGGT-Ω reaches 0.3.</sub>
</p>

---

## Overview

Feedforward reconstruction models predict cameras and geometry in a single pass, so they cannot refine their
estimate, and their accuracy drops on harder view graphs. **LoopMap** loops a pretrained feedforward model,
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), adding depth at test time by reusing its weights: every
iteration fuses the previous iteration's latent tokens with the image encodings, which are re-injected as an anchor,
and lets the model correct its own estimate.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="LoopMap pipeline: encode, fuse, aggregate, decode">
</p>

- **Loops a feedforward transformer.** Encode the images once, then repeat *fuse → aggregate* with the same
  weights; decode cameras and depth whenever you need them.
- **Adaptive stopping.** The loop stops once the latent tokens settle, so easy inputs take a few iterations and hard ones take more.
- **Accurate.** LoopMap outperforms all feedforward and optimization-based baselines in camera and geometry
  accuracy across 23 datasets on average, with margins that grow on hard view graphs and long sequences.

---

## Installation

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your system (https://pytorch.org/get-started/locally/), then:
python -m pip install .
```

Add `.[demo]` for the Gradio app, or `.[dev,colmap-test]` for development and tests. See [docs/installation.md](docs/installation.md) for wheel installs, offline wheelhouses, CPU/local-asset options, and release checks.

<a id="checkpoint"></a>
## Checkpoint

Load the pretrained weights directly from [Hugging Face (`facebook/loopmap`)](https://huggingface.co/facebook/loopmap)
(after accepting the FAIR Noncommercial Research License and logging in with `hf auth login`):

```python
from loopmap import LoopMap

model = LoopMap.from_pretrained("facebook/loopmap", device="cuda")
```

For offline or CLI use, download the repository (`hf download facebook/loopmap --local-dir ./loopmap_ckpt`) or load a local `.safetensors` state dict directly:

```python
model = LoopMap.from_checkpoint("./loopmap_ckpt/model.safetensors", device="cuda")
```

For CUDA inference, set `precast_bf16=True` to store the image encoder and
aggregator projections in BF16 before transferring them to the GPU. This
reduces the memory occupied by weights even for short sequences. It works
independently of chunking and CPU offload.

```python
model = LoopMap.from_pretrained(
    "facebook/loopmap", device="cuda", precast_bf16=True
)
```

Both `LoopMap` and `LoopMapper` accept this option in `from_pretrained` and
`from_checkpoint`. The default is `False`. The option freezes the model and
keeps normalization, masked bias arithmetic, token fusion and output heads
in FP32. The original checkpoint is unchanged. Reload without the option
for CPU use, training or full-precision weights.

---

## Quick Start

```python
from pathlib import Path

from loopmap import LoopMapper, load_images

mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
# Or from a local checkpoint file:
# mapper = LoopMapper.from_checkpoint("loopmap.safetensors", device="cuda")
# (V, 3, H, W) images with a 512-pixel long side:
images = load_images(sorted(Path("frames").glob("*.jpg")))

# Adaptive stopping: the primary result is K_stop, the iteration where the
# stopping rule fires.
result = mapper.loop(images).primary
result.camera_to_world, result.intrinsics
result.depth, result.points

# Several iterations of one loop:
looped = mapper.loop(images, max_steps=16, decode_steps=[1, 4, 16])
looped.stop_step, looped.primary.depth, looped.reconstructions[4].depth

# A fixed number of iterations:
result = mapper.loop(images, max_steps=8, adaptive_stopping=False).primary
```

`LoopMapper` runs under `torch.inference_mode()`, so no context manager is needed. Poses are camera-to-world in OpenCV
axes (+X right, +Y down, +Z forward), relative to the first view and up to a global scale; depth is z-depth in the same
scale. See the [inference API](docs/api.md) for resize transforms, output shapes, checkpoint verification,
and how to continue a loop after it has stopped.

For long sequences, switch to the memory-efficient schedule to reduce peak GPU memory at larger frame counts:

```python
from loopmap import MemoryEfficientInference

mapper.model.memory_efficient_inference = MemoryEfficientInference()
```

On a multi-GPU host, sequence-parallel inference splits one sequence's views across `P` GPUs (any `P >= 2`, with no
head-count divisibility requirement) while keeping the `P = 1` memory-efficient math:

```python
from loopmap import ParallelLoopMapper

with ParallelLoopMapper.from_checkpoint("loopmap.safetensors", num_gpus=4) as sp:
    result = sp.loop(images).primary
```

All inference CLIs (`loopmap-infer`, `loopmap-demo`, `demo/demo_slam.py`, and `loopmap-benchmark-memory`) also
accept `--num-gpus P`. Inside an existing `torchrun` process group, pass `sequence_parallel=True` to `LoopMapper.loop`.
See [API](docs/api.md) and [model contracts](docs/model.md) for details.

---

## Runtime and GPU Memory

End-to-end benchmarks on a single NVIDIA H200 (141 GB, `624×416` inputs, 4 iterations, BF16 autocast with TF32 enabled for FP32 ops):

| Mode | 10 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|
| Plain | 5.54 GiB / 0.62 s | 12.61 GiB / 11.1 s | 45.94 GiB / 222 s | 87.61 GiB / 899 s | OOM |
| Memory-efficient | 5.58 GiB / 0.68 s | 12.04 GiB / 11.8 s | 32.48 GiB / 216 s | 57.43 GiB / 835 s | 107.33 GiB / 3371 s |
| Memory-efficient + offload | 5.19 GiB / 1.86 s | 8.25 GiB / 23.7 s | 13.04 GiB / 279 s | 18.31 GiB / 968 s | 28.85 GiB / 3605 s |

Peak GPU memory covers weights (4.27 GiB) through decoded outputs and is independent of iteration count.
See [docs/benchmarks.md](docs/benchmarks.md) for the full 1–2,000-frame tables, reserved VRAM and host RAM notes, and the `loopmap-benchmark-memory` reproduction command.

---

## Demos

- **Interactive web demo (Gradio):** drop images or a video, step through decoded passes in the 3D viewer, run keyframe SLAM, and export NPZ, GLB, COLMAP binary, or TUM trajectories:
  ```bash
  python -m pip install -e ".[demo]"
  python demo/demo_gradio.py --checkpoint loopmap.safetensors --port 7860
  ```
- **Command line:** `loopmap-demo` (multi-pass NPZ + PLY), `loopmap-infer` (images or video to NPZ/PLY), `loopmap-export-colmap` (COLMAP binary ZIP), and `python demo/demo_slam.py` (offline keyframe SLAM).

See [demo/README.md](demo/README.md) for full usage, options, NPZ/PLY/COLMAP export formats, and keyframe SLAM details.

---

## License

LoopMap is released under the FAIR Noncommercial Research License; see [LICENSE](LICENSE).

## Citation

```bibtex
@misc{pan2026loopmap,
  title         = {Structure-from-Motion by Looping a Feedforward Transformer},
  author        = {Pan, Linfei and Rota Bul{\`o}, Samuel and Keetha, Nikhil and Zauss, Duncan and Zhang, Yuchen and
                   Lopez-Antequera, Manuel and Hedman, Peter and Kontschieder, Peter and Sch{\"o}nberger, Johannes},
  year          = {2026},
  eprint        = {2612.10865},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgments

LoopMap builds on [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) and its
[DINOv3](https://github.com/facebookresearch/dinov3) image encoder, and uses VGGT's sky segmentation in the demos.
