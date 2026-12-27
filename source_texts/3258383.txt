<p align="center"><img src="assets/banner.svg" alt="Classical vs learned Structure from Motion: HLoc registers 85 % of images against 39 % for COLMAP" width="100%"></p>

# Structure from Motion: classical SIFT vs. learned SuperPoint + SuperGlue

A from-scratch SfM pipeline, plus a controlled benchmark of **COLMAP (SIFT)** against
**HLoc (SuperPoint + SuperGlue)** across **13 scenes** from *Tanks and Temples* and *ETH3D*.

The question is a practical one: when you hand a sparse, wide-baseline image set to a
reconstruction pipeline, does the learned front-end actually earn the extra compute?

**[Results](#tldr) · [Where SIFT still wins](#where-the-classical-pipeline-still-wins) · [Per-scene table](#full-per-scene-results) · [From-scratch pipeline](#the-pipeline-implemented-from-scratch) · [Run it](#repository-layout) · [Limitations](#limitations)**

---

## TL;DR

Over 13 scenes × 30 images = **390 camera registrations attempted**:

| | Registered images | Mean 3D points (outdoor) | Reprojection error | Mean time / scene |
|---|---|---|---|---|
| **COLMAP (SIFT)** | **154 / 390 (39 %)** | 4 417 | **0.67 px** | **129 s** (outdoor) |
| **HLoc (SuperPoint + SuperGlue)** | **333 / 390 (85 %)** | **7 931 (+79.6 %)** | 1.28 px | 167 s (outdoor) |

**The learned front-end more than doubles how often the reconstruction closes at all**,
and it pays for that with about 1.5× the runtime (154 s against 104 s per scene, all 13 scenes)
and twice the reprojection error (1.28 against 0.64 px).

That trade is not a wash. A reconstruction that never converges has no error to measure.

![Registered images per scene](results/figures/registered_images.png)

The dashed line is the ceiling: 30 images per scene. SIFT reaches it on exactly one
outdoor scene (*TT_Family*); SuperGlue reaches it on all six.

---

## Why this is not the result I expected

Going in, the assumption was that the deep front-end would mainly help indoors: textureless
walls, repetitive surfaces, the classic SIFT failure mode. That part held: *TT_Auditorium*
went from 10 to 29 registered images, *ETH_Living_Room* from 5 to 24.

What was surprising is that **SIFT collapsed outdoors too**. On *TT_Horse* it registered
2 images out of 30, on *TT_Playground* 3, on *TT_M60* 6. These are well-textured outdoor
scenes; the problem is not texture, it is the **wide baseline** of a 30-image subsample of
a video orbit. SIFT descriptors stop matching across large viewpoint changes well before
the texture runs out, and incremental mapping then has too few verified pairs to grow from.

SuperGlue's attention-based matching is what closes that gap: it matches across viewpoint
change where nearest-neighbour descriptor matching does not.

---

## Where the classical pipeline still wins

This is not a "deep learning wins" README. Three places where COLMAP + SIFT is the better
tool, and they matter:

1. **Geometric precision.** 0.67 px (outdoor) / 0.62 px (indoor) mean reprojection error,
   against 1.28 px for HLoc in both. If you need metric accuracy rather than coverage,
   SIFT keypoints are better localised.
2. **Point stability.** Mean track length indoors is 3.55 for COLMAP against 2.81 for HLoc.
   SuperPoint detects a lot of keypoints that do not survive across many views; SIFT is
   more conservative and its points are more reliable.
3. **Densely textured scenes.** On *ETH_Kicker* both register 29/30 images, but COLMAP
   produces **10 272** points against HLoc's **6 128**. When texture is rich and distinctive,
   the classical descriptor is not just faster and more accurate, it is also denser.

![Points, error and runtime](results/figures/tradeoff.png)

---

## Practical recommendation

| Situation | Use |
|---|---|
| Object scans, rich texture, high image overlap, aerial photogrammetry | **COLMAP (SIFT)**: faster, more accurate, denser |
| Indoor walkthroughs, smooth architectural surfaces, sparse-view / wide-baseline sets | **HLoc (SuperPoint + SuperGlue)**: often the only one that converges |
| Metric accuracy is the deliverable | **COLMAP**, and add images until it converges |
| Coverage is the deliverable and you cannot recapture | **HLoc** |

---

## Method

- **Datasets**: 6 outdoor and 7 indoor scenes from *Tanks and Temples* and *ETH3D*,
  subsampled to a fixed **30 images per scene** to force a wide-baseline, sparse-view
  regime. Same images to both pipelines, no per-scene tuning.
- **Classical pipeline**: `pycolmap`: SIFT extraction → exhaustive matching →
  incremental mapping.
- **Learned pipeline**: `hloc`: SuperPoint (max 4096 keypoints, NMS radius 3,
  resize to 1024) → SuperGlue matching → COLMAP incremental mapping. Only the front-end
  changes, so the comparison isolates detection and matching.
- **Metrics**: registered images, 3D points, mean reprojection error, track length,
  depth range, wall-clock time.
- Every run on the same Colab GPU runtime.

**Track length** is the metric worth explaining: it is the average number of images in
which a 3D point is visible. High track length means the point was confirmed from many
viewpoints, so it is a robustness measure that point count alone hides.

---

## Full per-scene results

Registered images out of 30. Bold marks the better result on that scene.

| Scene | Type | COLMAP | HLoc | COLMAP points | HLoc points |
|---|---|---|---|---|---|
| TT_Family | Outdoor | **30** | **30** | **11 557** | 9 721 |
| TT_Lighthouse | Outdoor | 17 | **30** | 6 947 | **8 700** |
| TT_Train | Outdoor | 13 | **30** | 5 250 | **7 212** |
| TT_M60 | Outdoor | 6 | **30** | 1 443 | **8 442** |
| TT_Playground | Outdoor | 3 | **30** | 1 270 | **6 422** |
| TT_Horse | Outdoor | 2 | **30** | 34 | **7 091** |
| ETH_Kicker | Indoor | **29** | **29** | **10 272** | 6 128 |
| TT_Ballroom | Indoor | 16 | **30** | 3 917 | **9 493** |
| ETH_Pipes | Indoor | **14** | **14** | **3 138** | 3 020 |
| TT_Auditorium | Indoor | 10 | **29** | 1 854 | **3 217** |
| ETH_Office | Indoor | 7 | **23** | **4 163** | 2 205 |
| ETH_Living_Room | Indoor | 5 | **24** | 1 428 | **1 977** |
| ETH_Lounge | Indoor | 2 | 4 | **711** | 368 |

*ETH_Lounge* is the honest failure case: both pipelines collapse (2 and 4 images). The
baseline between cameras in that subsample is simply too wide for either front-end, which
puts a floor under the "just use a better matcher" conclusion.

Machine-readable version: [`results/benchmark_results.csv`](results/benchmark_results.csv).

---

## The pipeline, implemented from scratch

Before benchmarking the off-the-shelf tools, the SfM pipeline was implemented from first
principles in
[`notebooks/01_sfm_pipeline_from_scratch.ipynb`](notebooks/01_sfm_pipeline_from_scratch.ipynb):
pinhole camera model, feature detection and matching, epipolar geometry (fundamental and
essential matrix, RANSAC, pose recovery with the cheirality check), triangulation filtered
by reprojection error, incremental registration by PnP, and bundle adjustment with a sparse
Jacobian.

On an 11-image set of Sceaux Castle it registers **6 cameras and 225 points**, and bundle
adjustment takes the reprojection RMSE from **0.389 px to 0.300 px (-22.8 %)**. The
recovered camera centres trace the arc the photographer walked: -0.97 → 0 → 1.00 → 1.94 →
2.62 → 3.43 along X.

The two-view stage reproduces the benchmark's finding at small scale: SuperGlue trades
precision for coverage:

| Two-view stage | SIFT + ratio test | SuperPoint + SuperGlue |
|---|---|---|
| Matches | 210 | 905 |
| RANSAC inliers | 130 (61.9 %) | 700 (77.3 %) |
| Triangulated points | 141 | 880 |
| Mean reprojection error | **0.35 px** | 0.45 px |
| Matching time | **0.011 s** | 0.652 s |

Writing it end to end is what made the benchmark readable: the failures above are
front-end failures, not mapper failures, and you only recognise that if you have built
the mapper.

It also made the pipeline's own bugs findable. Three of them were the same mistake,
**filtering an array without remapping the index maps that point into it**:

- the comparison table paired triangulated points with RANSAC inliers, two different
  subsets of the same match list, and reported 488 px where the truth was 0.35 px;
- the post-processing pass filtered the point cloud twice but never rewrote
  `observations`, so per-point quality came out at 700 px instead of 0.30 px;
- bundle adjustment pinned the *lowest-indexed* camera at the origin as its gauge, but the
  origin belongs to the first camera of the initial pair, which need not be the lowest
  index. It erased a real pose and left two cameras stacked at (0, 0, 0).

The fourth was unrelated: `ftol`/`xtol`/`gtol` at `1e-3` made the optimiser declare
convergence after ~20 evaluations on a problem that already started below one pixel.

---

## Repository layout

```
notebooks/
  01_sfm_pipeline_from_scratch.ipynb   SfM implemented from first principles
  02_benchmark_colmap_vs_hloc.ipynb    the benchmark that produced the numbers here
results/
  benchmark_results.csv                every measurement, one row per scene × method
  figures/                             the figures in this README
scripts/
  make_figures.py                      regenerates the figures from the CSV
```

Regenerate the figures without installing COLMAP or HLoc:

```bash
pip install -r requirements.txt
python scripts/make_figures.py
```

Reproducing the benchmark itself needs a GPU runtime; the notebook installs `pycolmap`
and `hloc` and downloads the datasets in its first cells.

---

## Limitations

- **One run per scene per method.** Incremental mapping is not deterministic, so the
  per-scene numbers carry run-to-run variance that is not quantified here. The aggregate
  gap (39 % vs 85 %) is far larger than plausible variance; individual scenes are not.
- **No ground-truth comparison.** Reprojection error is an internal consistency measure.
  Without registering against the ETH3D ground-truth meshes, this benchmark measures how
  well each pipeline agrees with itself, not how close it is to reality.
- **Fixed 30-image budget.** The whole result is a statement about the sparse-view regime.
  Give COLMAP 300 images per scene and most of the failures disappear.
- **Default parameters throughout.** No per-scene tuning of either pipeline.

---

## Context

Final project for *Computer Vision*, Computer Engineering degree, University of Granada
(ETSIIT). Team project; I led the technical work and ran the benchmark.

**Francisco Merchán Cordero**: [pacomerchanc@gmail.com](mailto:pacomerchanc@gmail.com)

Released under the MIT licence. The datasets keep their own licences
([Tanks and Temples](https://www.tanksandtemples.org/), [ETH3D](https://www.eth3d.net/)).
