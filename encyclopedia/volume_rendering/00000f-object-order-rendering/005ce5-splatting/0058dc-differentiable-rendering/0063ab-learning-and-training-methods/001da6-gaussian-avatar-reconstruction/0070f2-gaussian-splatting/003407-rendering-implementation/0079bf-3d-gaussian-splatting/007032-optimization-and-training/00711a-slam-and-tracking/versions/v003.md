# SLAM and Tracking

## Overview
SLAM and Tracking methods for 3D Gaussian Splatting simultaneously estimate camera poses and reconstruct scene geometry and appearance using a set of 3D Gaussians as the scene representation [G]. Unlike standard offline training which assumes known poses, these methods optimize camera poses jointly with Gaussian parameters to handle unknown initial conditions and drift [G]. They distinguish themselves from sibling methods by integrating real-time tracking loops with online densification and pruning strategies to maintain map consistency and computational efficiency [G].

## Shared principles
All methods in this family represent the scene as a collection of $N$ 3D Gaussians $\mathcal{G} = \{g_1, \dots, g_N\}$ [G]. Each Gaussian $g_i$ is defined by mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$, covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ parameterized by rotation $R_i \in SO(3)$ and scale $S_i \in \mathbb{R}^3$ such that $\boldsymbol{\Sigma}_i = R_i S_i S_i^T R_i^T$, opacity $\alpha_i \in [0, 1]$, and appearance coefficients (view-independent color $c_i$ or spherical harmonics $c_{i,lm}$) [G]. The rendering process uses differentiable volume rendering (alpha blending) to project 3D Gaussians to 2D, producing rendered RGB and depth images [G]. The core optimization minimizes a loss function $L$ combining photometric and geometric terms:
$$ L = L_{rgb} + \lambda L_{depth} + L_{reg} $$
where $L_{rgb}$ is typically $L_1$ or SSIM loss, $L_{depth}$ is the depth error, and $L_{reg}$ includes regularization terms such as isotropic scale penalties [G]. Tracking is performed by optimizing the camera pose $T_{CW}$ to minimize reprojection error against the existing Gaussian map, often using depth and photometric ICP or gradient-based optimization [G]. Mapping involves updating Gaussian parameters and poses jointly [G]. To manage computational cost, methods employ keyframe management, maintaining a sliding window $W_k$ of selected frames rather than optimizing over the entire history [G]. Gaussian visibility is determined by the rasterization process, where a Gaussian is visible if it contributes to the accumulated opacity $\alpha < 0.5$ [G].

## Subtopics

### [WildGS-SLAM](5705-wildgs-slam.md)
WildGS-SLAM is a robust monocular RGB 3D Gaussian Splatting SLAM system designed for dynamic "in-the-wild" scenes. It addresses the failure mode of dynamic distractors by making the optimization residual uncertainty-aware, weighting photometric and geometric errors based on predicted uncertainty to suppress unreliable observations. Unlike standard Gaussian SLAM methods that treat all pixels as equally valid map constraints, WildGS-SLAM dynamically identifies and ignores moving objects, reconstructing a clean static Gaussian map. It uses DINOv2 features to predict per-pixel uncertainty $\beta(u)$, weighting the loss by $1/\beta(u)^2$.

### [GS-SLAM](9192-gs-slam.md)
GS-SLAM is a Simultaneous Localization and Mapping (SLAM) method that reconstructs 3D scenes and estimates camera poses using 3D Gaussian Splatting. It distinguishes itself from sibling methods like SplaTAM by employing an adaptive 3D Gaussian expanding strategy that dynamically adds new Gaussians and deletes unreliable ones based on captured depth and rendered opacity, rather than using a fixed densification mask or view-independent colors.

### [SplaTAM](9193-splatam.md)
SplaTAM is a dense RGB-D SLAM system that maps the world as a collection of 3D Gaussians, using depth and photometric ICP to track and densify online. It distinguishes itself from sibling methods by using view-independent colors for Gaussians and a specific densification mask to prevent duplicate densification, achieving high fidelity on the Replica dataset.

### [Gaussian-SLAM](9195-gaussian-slam.md)
Gaussian-SLAM is a keyframe-based Simultaneous Localization and Mapping (SLAM) method that represents the scene as a collection of 3D Gaussians and employs sub-map fusion to handle large-scale environments. It distinguishes itself from sibling methods like [SplaTAM](9193-splatam.md) and [GS-SLAM](9192-gs-slam.md) by explicitly managing disjoint sub-maps that are fused when they overlap, rather than maintaining a single monolithic global map or a fixed sliding window. This architecture allows for scalable mapping while stabilizing localization through specific regularization techniques.

### [Gaussian Splatting SLAM](10078-gaussian-splatting-slam.md)
Gaussian Splatting SLAM is a simultaneous localization and mapping method that represents the scene as a collection of 3D Gaussians, optimizing camera poses and Gaussian parameters jointly. It distinguishes itself from sibling methods by explicitly incorporating an isotropic scale regularization term to stabilize optimization. It uses a sliding window of keyframes selected based on Gaussian covisibility metrics ($IOU_{cov}$ and $OC_{cov}$) to limit computational cost.

### [Keyframe Management](10081-keyframe-management.md)
Keyframe management limits the computational cost of joint Gaussian and camera pose optimization in SLAM systems by maintaining a sliding window $W_k$ of selected frames rather than optimizing over the entire history. It solves the problem of balancing new information acquisition against the quadratic or cubic complexity of bundle adjustment, ensuring map consistency while preventing catastrophic forgetting. It differs from fixed-interval insertion by using explicit geometric criteria (covisibility and displacement) or graph connectivity to identify informative frames.

### GPS-SLAM
GPS-SLAM is an RGB-D SLAM method that represents a scene with a truncated SDF volume and a thin layer of 3D Gaussians near the surface for high-frequency appearance residuals [S1]. At render time, it raycasts the SDF for depth plus a base color, then splats only the surface-near Gaussians with SDF-guided depth culling and order-independent blending, mixing the two images to avoid expensive NeRF-style volumetric sampling and remove the Gaussian depth sorting step [S1].

## Background
The integration of 3D Gaussian Splatting into SLAM systems emerged as a response to the need for real-time, high-fidelity reconstruction without the computational overhead of neural radiance fields (NeRFs) [G]. Traditional SLAM systems often rely on sparse point clouds or dense meshes, which may lack appearance detail or require complex texture mapping [G]. 3D Gaussian Splatting provides a differentiable, explicit representation that allows for fast rendering and direct optimization of appearance and geometry [G]. Early works like SplaTAM demonstrated that dense RGB-D SLAM could be performed online using 3D Gaussians, leveraging the efficiency of splatting for tracking and mapping [G]. The field has evolved to include monocular variants, isotropic regularization for stability, and sophisticated keyframe management strategies to maintain real-time performance [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
