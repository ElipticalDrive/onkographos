# Benchmark Performance Numbers

Also called: Average PSNR/LPIPS, M360 Metrics

## Overview
Benchmark performance numbers compile reported evaluation metrics for radiance-field optimization methods, primarily using the Mip-NeRF 360 dataset's room-scale scenes [S1, unofficial]. The compilation tracks photometric quality (PSNR, LPIPS) alongside resource costs (training time, inference FPS, primitive count) to contextualize method comparisons [S1, unofficial]. It highlights discrepancies where perceptual metrics diverge from pixel-wise error and warns against cherry-picked or training-set metrics [S1, unofficial]. Builds on [PSNR Metric Calculation](2742-psnr-metric-calculation.md) and relates to [3D Evaluation Metrics](2903-3d-evaluation-metrics.md), [Noise Floor Estimation via MAD](3105-noise-floor-estimation-via-mad.md), and [PSNR Difference Metric for Ablation](5656-psnr-difference-metric-for-ablation.md).

## How it works
**Inputs:**
- Method name (e.g., Vanilla 3DGS, Mip-Splatting) [S1, unofficial].
- Dataset subset (e.g., Mip-NeRF 360 room-scale scenes) [S1, unofficial].
- Metric values: PSNR (dB), LPIPS (0-1), Training Time, Inference FPS, Primitive Count/Model Size [S1, unofficial].

**Outputs:**
- A comparative table or list of performance indicators [S1, unofficial].

**Data structures:** Not given in the sources.

**Steps:**
1. Identify representative methods for the target representation (e.g., Gaussian Splatting variants, Neural Radiance Fields) [S1, unofficial].
2. Extract test-set PSNR and LPIPS values, ensuring they are from held-out views to avoid training-set overfitting [S1, unofficial].
3. Normalize metrics to the specified scene set (e.g., "room scale" scenes in Mip-NeRF 360) [S1, unofficial].
4. Record associated resource costs: training time, inference speed (FPS), and memory/primitive count [S1, unofficial].
5. Note metric conflicts or geometric discrepancies, such as higher visual quality with lower PSNR or differences in Chamfer distance [S1, unofficial][S4].

**Formulas:** Not given in the sources.

**Parameters:**
- Dataset: Mip-NeRF 360 (room-scale scenes) [S1, unofficial].
- Metrics: PSNR (Peak Signal-to-Noise Ratio), LPIPS (Learned Perceptual Image Patch Similarity) [S1, unofficial].

**Pitfalls:**
- Cherry-picking the best scene or ignoring failure cases [S1, unofficial].
- Confusing training PSNR with test PSNR, as training metrics easily overfit and do not reflect generalization [S1, unofficial].
- LPIPS indicating better visual quality even when PSNR is lower, requiring both to be reported [S1, unofficial].
- Inflating the number of primitives to boost PSNR without noting the impact on memory and rendering speed [S1, unofficial].

## Subtopics

### Compression Regularization
A regularization technique applied during training to mitigate artifacts introduced by compressing multilevel hash encodings and MLP architectures [S2]. It uses a strong Laplacian regularizer and a lower learning rate to maintain reconstruction quality under compression constraints [S2].

### Sparsity Loss
A regularization term applied during training to force the radiance field representation to be sparser, accelerating rendering speed by reducing the number of active voxels/features evaluated during ray marching [S3]. It utilizes an occupancy grid bitmap (binary mask: 0 for empty, 1 for non-empty) to guide sparse training [S3]. Ours-B2 with $L_{\text{sparsity}}$ reduces training time from 6.4 to 6.1 min, increases inference from 3.3 to 3.8 fps, drops PSNR from 32.69 to 32.64, and keeps SSIM at 0.958 [S3]. Ours-B8 reduces training time from 14.7 to 13.9 min, increases inference from 2.2 to 2.7 fps, drops PSNR from 33.60 to 33.59, and keeps SSIM at 0.964 [S3]. It achieves a 23% acceleration in rendering speed for Ours-B8 [S3].

### Laplacian Regularization for Geometry Reconstruction
A technique incorporated during training to mitigate bump-like artifacts caused by misattributed detail in under-constrained scenes [S4]. It initially enforces flat surfaces and progressively provides more degrees of freedom as the regularizer's influence decays [S4]. It uses a consistent Laplacian weight of $2 \times 10^{-5}$ [S4]. It fails when there are insufficient observations to constrain geometry (e.g., flat can surfaces with view-dependent appearance), where a larger weight helps but suppresses geometric detail [S4]. It achieves a Chamfer distance of 0.80 on DTU with 1 minute training, compared to NeuS2's 0.68 with 5 minutes [S4].

## Operating characteristics
**Time and Memory Complexity:**
Not explicitly defined as a function of input size in the sources, but benchmarks show training times ranging from 1 minute (Radiance Surfaces) to 14.7 minutes (Binary Radiance Fields B8) depending on the method and complexity [S3][S4]. Inference speeds vary from 2.2 fps to 3.8 fps for specific ablation configurations, with acceleration up to 23% via sparsity loss [S3].

**Measured Performance:**
Mip-NeRF 360 (Room Scale): Vanilla 3DGS: 27.4 PSNR / 0.18 LPIPS [S1, unofficial]. Mip-Splatting: 27.7 PSNR / 0.17 LPIPS [S1, unofficial]. Scaffold-GS: 27.9 PSNR / 0.18 LPIPS [S1, unofficial]. 2DGS: ~27.0 PSNR / similar LPIPS (but better geometry) [S1, unofficial]. GES: Comparable PSNR with ~30% fewer primitives [S1, unofficial]. Hierarchical 3DGS: Comparable performance with LoD streaming [S1, unofficial]. DTU Dataset (Geometry): Radiance Surfaces: 0.80 Chamfer distance in 1 minute training [S4]. NeuS2: 0.68 Chamfer distance in 5 minutes training [S4].

**Strengths and Limitations:**
Strengths: Provides a common ground for comparing diverse representations (Gaussians, NeRFs, Radiance Surfaces) and highlights efficiency gains (FPS, memory) alongside quality [S1, unofficial][S3][S4]. Limitations: Benchmarks are often dataset-specific (Mip-NeRF 360, DTU). Metrics can be misleading if not accompanied by resource costs (FPS, memory). LPIPS and PSNR may disagree [S1, unofficial].

**When to use:**
When comparing new methods against established baselines in radiance-field optimization [S1, unofficial]. When evaluating the trade-off between visual quality and computational efficiency [S1, unofficial].

**When not to use:**
When the scene characteristics differ significantly from the benchmark dataset (e.g., outdoor vs. indoor) [S1, unofficial]. When only one metric (e.g., PSNR) is available without context (FPS, memory, LPIPS) [S1, unofficial].

## Background
Benchmark performance numbers emerged alongside the rapid development of 3D Gaussian Splatting and neural radiance fields, necessitating standardized reporting of photometric and geometric metrics [S1, unofficial][S4]. The Mip-NeRF 360 dataset's room-scale scenes are widely used to evaluate generalization and view-dependent effects [S1, unofficial]. The discrepancy between pixel-wise error (PSNR) and perceptual quality (LPIPS), combined with hidden computational costs, drives the need for comprehensive benchmark reporting [S1, unofficial]. Geometric benchmarks like Chamfer distance on the DTU dataset are also used to evaluate surface representations alongside photometric ones [S4].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
[S3] Binary Radiance Fields, https://doi.org/10.52202/075280-2438, fetched 2026-10-26
[S4] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
