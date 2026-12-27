# Benchmark Performance Numbers

Also called: Average PSNR/LPIPS, M360 Metrics

## Overview
Benchmark performance numbers provide standardized quantitative comparisons of radiance field optimization methods, primarily reporting average Peak Signal-to-Noise Ratio (PSNR) and Learned Perceptual Image Patch Similarity (LPIPS) on the Mip-NeRF 360 room-scale dataset [S1, unofficial]. They differ from single-scene metrics by aggregating results across multiple scenes and warning evaluators to verify test-set performance, perceptual similarity, and resource constraints like inference FPS, model size, and memory footprint [S1, unofficial]. They build on [PSNR Metric Calculation](2742-psnr-metric-calculation.md) and relate to [3D Evaluation Metrics](2903-3d-evaluation-metrics.md), [Noise Floor Estimation via MAD](3105-noise-floor-estimation-via-mad.md), and [PSNR Difference Metric for Ablation](5656-psnr-difference-metric-for-ablation.md).

## How it works
Inputs: A set of trained radiance field models and a standardized test set (typically Mip-NeRF 360 room-scale scenes) [S1, unofficial].
Outputs: Aggregated metrics including average PSNR, average LPIPS, and primitive count [S1, unofficial].

Data Structures: Not given in the sources.

Steps:
1. Render test-set images for each method using the trained parameters [G].
2. Compute per-image PSNR and LPIPS against the ground truth images [G].
3. Average the PSNR and LPIPS values across all test scenes to obtain `avg_psnr` and `avg_lpips` [G].
4. Record auxiliary metrics: primitive count (e.g., Gaussians), training time, inference FPS, model size, and memory footprint [S1, unofficial].
5. Evaluate trade-offs, noting that high training PSNR often indicates overfitting and that LPIPS may contradict PSNR rankings [S1, unofficial].

Formulas:
$$ \text{PSNR} = 10 \cdot \log_{10} \left( \frac{255^2}{\text{MSE}} \right) $$
where MSE is the mean squared error between rendered and ground truth pixels [G].

Parameters:
- Dataset: Mip-NeRF 360 room-scale scenes [S1, unofficial].
- Metrics: Average PSNR and Average LPIPS [S1, unofficial].
- Pitfalls: Overfitting to training data inflates PSNR; test PSNR on a held-out trajectory is critical [S1, unofficial]. LPIPS and PSNR can disagree, where a model appears subjectively better but scores lower on PSNR [S1, unofficial]. Papers may achieve high PSNR by inflating Gaussian counts by 3×, requiring checks on inference FPS, model size, and memory footprint [S1, unofficial].

## Subtopics

### [Sparsity Loss](13630-sparsity-loss.md)
Sparsity loss is a regularization term applied during radiance field optimization to force sparser scene representations, accelerating rendering by reducing active voxels or features evaluated during ray marching. It sets itself apart from standard photometric losses by directly penalizing the total integrated density along rays, encouraging the model to concentrate non-zero density in fewer regions rather than distributing it diffusely. Choose it when rendering speed is prioritized over dense geometric fidelity.

### Compression Regularization
Compression regularization applies training-time regularization to mitigate artifacts introduced by compressing multilevel hash encodings and MLP architectures [S2]. It employs a strong Laplacian regularizer and a lower learning rate to significantly improve reconstruction quality [S2].

### Laplacian Regularization for Geometry Reconstruction
Laplacian regularization for geometry reconstruction mitigates bump-like artifacts caused by misattributed detail in under-constrained scenes by initially enforcing flat surfaces and progressively decaying the regularizer's influence to provide more degrees of freedom [S3]. It uses a consistent Laplacian weight of $2 \times 10^{-5}$ for DTU and BlendedMVS dataset reconstructions [S3]. It fails under insufficient observations (e.g., flat can surfaces with view-dependent appearance), where larger weights suppress geometric detail [S3]. It achieves a Chamfer distance of 0.80 on DTU in 1 minute, compared to NeuS2's 0.68 in 5 minutes, due to algorithmic simplicity [S3].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance: On Mip-NeRF 360 (room scale, average PSNR / LPIPS), Vanilla 3DGS achieves 27.4 / 0.18 [S1, unofficial]. Mip-Splatting achieves 27.7 / 0.17 [S1, unofficial]. Scaffold-GS achieves 27.9 / 0.18 [S1, unofficial]. 2DGS achieves approximately 27.0 PSNR with similar LPIPS but significantly better geometry [S1, unofficial]. GES achieves comparable PSNR to baselines with approximately 30% fewer primitives [S1, unofficial]. Hierarchical 3DGS achieves comparable performance with added Level of Detail (LoD) streaming [S1, unofficial].
Scaling: Not given in the sources.
Strengths and limitations: PSNR is prone to overfitting; test PSNR on a held-out trajectory is the reliable metric [S1, unofficial]. LPIPS often disagrees with PSNR, allowing models to look better subjectively while scoring lower [S1, unofficial]. High PSNR scores can be misleading if achieved by inflating Gaussian counts by 3× [S1, unofficial].
When to use it and when not: Use for comparing visual quality and efficiency trade-offs of radiance field methods [S1, unofficial]. Do not rely solely on PSNR; always verify LPIPS, geometry quality, inference FPS, model size, and memory footprint [S1, unofficial].

## Background
Origin: Derived from comparative evaluations of 3D Gaussian Splatting variants and neural radiance field methods documented in unofficial cheat sheets and research literature [S1, unofficial][S2][S3].
History and development: Not given in the sources.
Where it is used: Used in computer graphics and vision research to evaluate and compare radiance field optimization methods [S1, unofficial][S2][S3].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26
[S3] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
