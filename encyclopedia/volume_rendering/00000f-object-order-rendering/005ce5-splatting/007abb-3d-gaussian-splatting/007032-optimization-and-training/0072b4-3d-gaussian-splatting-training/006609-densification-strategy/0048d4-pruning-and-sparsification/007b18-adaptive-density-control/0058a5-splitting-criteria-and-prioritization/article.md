# Splitting Criteria and Prioritization


## Overview
Splitting Criteria and Prioritization determines which 3D Gaussian primitives are selected for densification (splitting or cloning) during the training of Gaussian Splatting [G]. It solves the problem of inefficient primitive allocation by identifying regions with high reconstruction error or high frequency content, ensuring that new Gaussians are spawned where they provide the most significant quality improvement [S1, S3]. It sets itself apart from its siblings by offering diverse scoring mechanisms: some rely on multi-view gradient consistency [Multi-View Density Control Criterion](5663-multi-view-density-control-criterion.md), others on image complexity or edge awareness [Complexity-Aware Adaptive Density Control](16126-complexity-aware-adaptive-density-control.md, Edge-Aware Score (EAS)](24002-edge-aware-score-eas.md), and some on frequency analysis or rate-distortion metrics [Frequency-Aware Adaptive Splat Spawning](19904-frequency-aware-adaptive-splat-spawning.md, Distortion-based Gaussian Splitting Prioritization).

## Shared principles
The family shares the following mechanism and terms:
- **Densification Trigger:** A scalar score $S_i$ is computed for each Gaussian $i \in \mathcal{G}$ [G]. If $S_i$ exceeds a threshold or ranks within a top percentile, the Gaussian is marked for splitting [G].
- **Splitting Execution:** Selected Gaussians are replaced by children according to [Splitting Mechanics and Density Preservation](16227-splitting-mechanics-and-density-preservation.md).
- **Gradient Accumulation:** Most methods accumulate gradients of the rendering loss $L$ with respect to the Gaussian's 2D position or 3D mean [G].
- **Opacity/Weight Modulation:** Scores are often modulated by the Gaussian's contribution (opacity $\alpha$ or blending weight $w$) to prioritize primitives that actively affect the rendered image [G].
- **View Sampling:** Many methods sample a subset of views $N_s$ or use all active viewpoints to compute the score, balancing computational cost and stability [G].

## Subtopics

### [Multi-View Density Control Criterion](5663-multi-view-density-control-criterion.md)
Replaces invalid vector addition of 2D gradients across views with summation of squared gradient norms. Choose it for multi-view training to prevent gradient cancellation and improve reconstruction quality with fewer primitives.

### [Complexity-Aware Adaptive Density Control](16126-complexity-aware-adaptive-density-control.md)
Uses a per-Gaussian complexity field (delentropy) as a surrogate for reconstruction error. Choose it to bias densification toward complex regions while preserving large primitives in simple areas, enabling efficient continuous level-of-detail support.

### [Average Contribution Criterion](16892-average-contribution-criterion.md)
Scores Gaussians by their mean blending weight per view rather than raw pixel coverage. Choose it for occluded scenes to prevent suppression of gradient magnitude and avoid runaway densification without external guard rails.

### [Frequency-Aware Adaptive Splat Spawning](19904-frequency-aware-adaptive-splat-spawning.md)
Spawns new splats by scoring pixels based on frequency gaps and alpha gaps ("holes"). Choose it to fill low-opacity regions and high-frequency details during the first 85% of training.

### [Edge-Aware Score (EAS)](24002-edge-aware-score-eas.md)
Combines pixel-level rendering loss gradients with explicit edge detection weights. Choose it to prioritize densification in visually critical boundary areas rather than uniform texture regions.

### Distortion-based Gaussian Splitting Prioritization
- **Definition:** A criterion for prioritizing which Gaussians to split, based on rate-distortion optimization to maximize PSNR gain [S1]. It associates a reconstruction Squared Error $SE_{c,i}$ to each Gaussian defined as $SE_{c,i} = \sum_{p \in I_c} w_i^{(c)} (R^{(c)}(p) - I^{(c)}(p))^2$, where $I^{(c)}$ is the ground-truth image, $R^{(c)}(p)$ is the rendered color, and $w_i^{(c)}$ is the weight of Gaussian $i$ at pixel $p$ in camera $c$ [S1]. Gaussians inducing the highest gain in PSNR are selected for splitting [S1].

### Adaptive Density Control Threshold Tuning
- **Parameter:** Maximum gradient norm threshold for adaptive density control (splitting/pruning speed). Tested values: $10^{-4}$, $10^{-5}$, $10^{-6}$ [S2].
- **Pitfall:** Smaller thresholds ($10^{-6}$) do not significantly improve performance over larger thresholds ($10^{-4}$) but may increase computational cost due to more aggressive splitting [S2].
- **Number:** Performance stability across thresholds on 40-view Head, Jaw, Vertebrae, Abdomen, Chest, Foot datasets: $10^{-4}$ (Avg PSNR 36.54, SSIM 0.954), $10^{-5}$ (Avg PSNR 37.14, SSIM 0.962), $10^{-6}$ (Avg PSNR 36.48, SSIM 0.957) [S2].

### Scalar Wavelength Frequency Violation Metric
- **Definition:** A densification trigger that compares all Gaussian axes against a single scalar wavelength, activating splits when any axis exceeds this global frequency limit [S3].
- **Pitfall:** During early optimization, Gaussian rotations are not yet well-optimized, causing inaccurate axis-direction alignment. The scalar wavelength criterion compensates by applying a uniform threshold independent of orientation, giving gradient-based optimization more capacity to fine-tune rotation and position [S3].
- **Number:** In ablation tests on Mip-NeRF360, Deep Blending, and Tanks & Temples, the scalar $\eta$ variant (Ours) achieves LPIPS scores of 0.197, 0.238, and 0.147 respectively, outperforming $\eta^{(proj)}$ (0.203, 0.242, 0.159) [S3].
- **Comparison:** Outperforms the projection-based variant ($\eta^{(proj)}$) in LPIPS scores despite being theoretically less precise, because the scalar approach does not depend on accurate axis orientation during early training [S3].

### Concave Split Factor Mapping
- **Definition:** A post-processing step that applies a concave power function to compress the raw frequency violation $\eta$, preventing excessive splitting caused by outlier frequency spikes [S3].
- **Parameter:** $p$: exponent controlling concavity. Typical/default value: 0.5 (square root) [S3]. Higher values increase training time and Gaussian count; image quality saturates at $p=0.5$ [S3].
- **Number:** On Mip-NeRF360, varying $p$ yields LPIPS: 0.087 ($p=0.25$), 0.197 ($p=0.5$), 0.819 ($p=0.75$) [S3].

### Coarse Initialization and Chunk Subdivision
- **Step:** Run a very coarse initial optimization on the full dataset using available SfM points and an auxiliary skybox [S4]. Disable densification and do not optimize primitive positions, as SfM points are well-placed [S4]. Split scenes into chunks large enough to establish context for real-world elements (cars, buildings, monuments) [S4]. For each chunk, select cameras that are inside the chunk bounds OR are within 2x the chunk bounds AND have more than 50 SfM points within the chunk bounds [S4].

## Background
The concept of adaptive density control was introduced in the original 3D Gaussian Splatting paper [Kerbl et al. 2023], which used 2D positional gradients to guide splitting and pruning [G]. Subsequent works have refined this mechanism to address specific limitations such as multi-view gradient conflicts [Multi-View Density Control Criterion](5663-multi-view-density-control-criterion.md), occlusion bias [Average Contribution Criterion](16892-average-contribution-criterion.md), and computational efficiency in large scenes [S4]. The family has expanded to include complexity-aware [Complexity-Aware Adaptive Density Control](16126-complexity-aware-adaptive-density-control.md), edge-aware [Edge-Aware Score (EAS)](24002-edge-aware-score-eas.md), and frequency-based [Frequency-Aware Adaptive Splat Spawning](19904-frequency-aware-adaptive-splat-spawning.md) criteria to improve reconstruction quality and training stability [G].

## Sources
[S1] BOGausS: Better Optimized Gaussian Splatting, https://doi.org/10.23919/eusipco63237.2025.11226626, fetched 2026-10-26
[S2] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S3] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
[S4] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://inria.hal.science/hal-04568786v1, fetched 2026-10-27
