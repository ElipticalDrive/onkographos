# Depth-Regularizing Loss Functions


## Overview
Depth-Regularizing Loss Functions enforce geometric consistency in radiance field optimization by penalizing discrepancies between rendered depth and external geometric cues, such as stereo depth estimates or optical flow [G]. Unlike sibling methods that focus on photometric accuracy [Standard Metric Computation](13741-standard-metric-computation.md) or view selection [Novel View Selection Policy](12895-novel-view-selection-policy.md), these losses explicitly constrain the scene structure, accelerating convergence and resolving ambiguities in textureless or dynamic regions [G].

## Shared principles
All methods in this family compute a scalar loss $\mathcal{L}$ by comparing a rendered geometric quantity (typically depth $\hat{\mathbf{D}}$) against a target value derived from external supervision [G]. The general formulation is:

$$
\mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \mathcal{L}_{geom}(\hat{\mathbf{D}}(\mathbf{r}), \mathbf{D}_{target}(\mathbf{r}))
$$

where $\mathcal{R}$ is the set of training rays, $\hat{\mathbf{D}}(\mathbf{r})$ is the accumulated depth rendered via volume integration, and $\mathbf{D}_{target}(\mathbf{r})$ is the ground truth or estimated geometric target [G]. The core mechanism involves:
1. **Rendering Depth:** Computing $\hat{\mathbf{D}}(\mathbf{r})$ alongside color using standard volume rendering integration [G].
2. **Target Acquisition:** Obtaining $\mathbf{D}_{target}$ from stereo matching networks, optical flow estimators, or smoothness priors [G].
3. **Loss Computation:** Applying a robust norm (e.g., Huber, L1) to mitigate outliers from imperfect targets [G].

## Subtopics

### [Depth-Supervised EndoNeRF Loss](15276-depth-supervised-endonerf-loss.md)
A training objective for dynamic radiance fields in endoscopic surgery that combines photometric color reconstruction with a depth-supervised geometric term. It accelerates convergence and eliminates the need for a separate depth refinement module by supervising the rendered depth against estimated stereo depth maps. Unlike sibling methods that may rely on iterative refinement or optical flow for temporal consistency, this method directly enforces geometric accuracy via stereo correspondence in robotic surgery videos. Choose when stereo depth maps are available for endoscopic surgery sequences [Depth-Supervised EndoNeRF Loss](15276-depth-supervised-endonerf-loss.md).

### [Optical Flow Loss](17262-optical-flow-loss.md)
Optical Flow Loss supervises temporal consistency in dynamic radiance field optimization by comparing estimated optical flow with ground truth flow in both temporal directions. It is a depth-regularizing loss that enforces geometric consistency across adjacent timesteps by projecting 3D points reconstructed from rendered depth into neighboring camera views. It explicitly utilizes relative camera poses and intrinsics to warp geometry, making it suitable for dynamic scenes or video-based reconstruction where motion cues provide strong regularization. Choose for dynamic scenes or video-based reconstruction where relative camera poses and intrinsics are known [Optical Flow Loss](17262-optical-flow-loss.md).

### Depth Smoothness Loss
A regularization loss applied to depth patches rendered from sampled unseen camera poses to improve scene geometry based on the piecewise-smooth hypothesis [S1]. The loss is defined as $\lambda_{DS} \sum_{\mathbf{r}_c \in \mathcal{R}} \sum_{(x,y)} \|\nabla D(x, y)\|_2$, where $\mathcal{R}$ is the set of rays cast from sampled poses, $D$ is the depth patch centered at $\mathbf{r}_c$, and $\nabla D$ is computed using a finite difference formula [S1]. The weight $\lambda_{DS}$ is set to $5 \cdot 10^{-4}$ for coarse-stage training (inward-facing), $10^{-5}$ for fine-stage training (inward-facing), and $5 \cdot 10^{-4}$ for forward-facing scenes [S1]. Camera poses are sampled from a distribution $\pi$: uniform over a hemisphere with known radius for bounded inward-facing scenes (e.g., Realistic Synthetic 360°), uniform over a 2D plane with given boundaries for forward-facing scenes (e.g., LLFF), or interpolated between input poses if $\pi$ is unavailable [S1].

## Background
The concept of using depth smoothness as a prior originates from classical stereo matching literature, specifically the piecewise-smooth hypothesis [S1]. In the context of neural radiance fields, this approach was adapted by RegNeRF [S1] to regularize geometry on unseen views. Applications to dynamic scenes and video-based reconstruction utilize relative camera poses and intrinsics to warp geometry [Optical Flow Loss](17262-optical-flow-loss.md).

## Sources
[S1] VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs, https://doi.org/10.24963/ijcai.2023/157, fetched 2026-10-26
