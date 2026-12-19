# Guided Sampling

Also called: Sparse point cloud densification with depth guidance

## Overview
Guided Sampling is a densification strategy for 3D Gaussian Splatting that addresses reconstruction artifacts in regions insufficiently covered by the initial sparse point cloud, such as distant backgrounds or dynamic elements like flames [S1]. It differs from standard gradient-based splitting by explicitly sampling new Gaussian positions along the camera ray depth range rather than relying solely on positional gradients, thereby mitigating blurring caused by missing depth priors [S1].

## How it works
**Inputs:**
*   Training view depth range: $d$ (maximum depth value present in the current training view) [S1].
*   Scaling factor: $s$ (lower bound multiplier, typically $0.7$) [S1].

**Outputs:**
*   A set of new 3D Gaussian primitives positioned along the sampled depths [S1].

**Data Structures:**
*   New Gaussians are initialized with standard 3DGS attributes (position, covariance, opacity, SH coefficients) but with positions determined by the sampling process [S1].

**Steps:**
1.  **Determine Sampling Range:** Calculate the lower bound $L = s \times d$ and the upper bound $U = 7.5 \times d$ [S1].
2.  **Sample Depths:** Uniformly sample depth values $z$ from the interval $[L, U]$ [S1].
3.  **Add Noise:** Add small random noise to each sampled depth value $z$ to prevent aliasing or regular artifacts [S1].
4.  **Project to 3D:** For each sampled depth $z$ at pixel coordinates $(u, v)$, back-project into 3D space using the camera intrinsics and extrinsics to obtain the 3D position $\mathbf{p}$ [S1].
5.  **Instantiate Gaussians:** Create new Gaussian primitives at $\mathbf{p}$ [S1].
6.  **Pruning:** After densification and guided sampling steps, gradually prune Gaussians with small spatial opacity to retain only representative primitives [S1].

**Parameters:**
*   $s$: Scaling factor for the lower bound. Typical value: $0.7$ [S1].
*   Upper bound multiplier: Fixed at $7.5$ times the maximum depth $d$ [S1].

**Edge Cases and Pitfalls:**
*   **Blurring in Uncovered Areas:** Guided sampling cannot fully eliminate blurring in areas with no sparse point cloud coverage (e.g., far content outside windows, flames) because accurate depth is unavailable, forcing Gaussians to spawn across a wide depth range [S1].
*   **Pruning of Correct Gaussians:** Gaussians spawned near the correct location may be pruned during subsequent training if they do not immediately contribute to the loss minimization [S1].
*   **Mitigation:** Leverage depth priors from learning-based depth estimation methods to constrain the spawning range [S1].

## Subtopics

### [Geometry-Texture-Aware Densification](20660-geometry-texture-aware-densification.md)
Geometry-Texture-Aware Densification (GeoTexDensifier) is a densification strategy for 3D Gaussian Splatting that utilizes geometry priors (monocular depth and normal maps) to guide splitting in weakly textured regions and texture gradients to control densification in fully textured areas, thereby avoiding the over-splitting of floaters in textureless regions.

## Operating characteristics
*   **Strengths:** Alleviates blurring in areas insufficiently covered by the sparse point cloud [S1].
*   **Limitations:** Cannot fully eliminate artifacts in challenging scenarios lacking accurate depth (e.g., distant windows, flames) [S1].
*   **Performance:** The method is part of a pipeline that achieves real-time dynamic view synthesis, with training times significantly lower than baseline 3DGS for dynamic scenes (e.g., 35-37 minutes vs 700 minutes for 50 frames of flame scenes) [S1].

## Background
Guided Sampling was introduced in the context of Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis [S1]. It was developed to handle dynamic scenes where static densification heuristics fail to capture moving or distant elements effectively [S1].

## Sources
[S1] Spacetime Gaussian Feature Splatting for Real-Time Dynamic View Synthesis, https://huggingface.co/papers/2312.16812, fetched 2026-10-30
