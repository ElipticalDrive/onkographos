# Gaussian-SLAM

Also called: Yugay et al. 2024 SLAM

## Overview
Gaussian-SLAM is a keyframe-based Simultaneous Localization and Mapping (SLAM) method that represents the scene as a collection of 3D Gaussians and employs sub-map fusion [S2, unofficial]. It distinguishes itself from sibling methods like [SplaTAM](9193-splatam.md) and [GS-SLAM](9192-gs-slam.md) by managing disjoint sub-maps that are fused when they overlap [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Image sequences and initial camera poses [G].
- **Outputs:** Camera trajectory and a fused 3D Gaussian map $\mathcal{G}$ [G].

**Data Structures:**
- **Sub-map:** A subset of Gaussians $\mathcal{G}_k$ associated with a specific keyframe or local region [G].
- **Global Map:** A collection of sub-maps $\{\mathcal{G}_1, \dots, \mathcal{G}_M\}$ and their transformation relationships [G].
- **Gaussian Primitive $g_i$:** Defined by mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, opacity $\alpha_i$, and appearance coefficients, following the parent method's shared principles [G].

**Algorithm Steps:**
1. **Initialization:** Initialize the first sub-map using the initial frames [G].
2. **Tracking & Mapping:** Optimize camera pose and Gaussian parameters jointly against active sub-maps using a selected set of keyframes [G].
3. **Scale Regularization:** Apply an extra scale regularization loss on the scale of Gaussians to encourage isotropic Gaussians, stabilizing localization and mapping [S1].
4. **Sub-map Management:** Maintain a list of active sub-maps for tracking and finalize sub-maps as needed [G].
5. **Sub-map Fusion:** Detect overlap between existing sub-maps and fuse them into a single coherent map [S2, unofficial].
6. **Loop Closure:** Adjust poses and Gaussians in affected sub-maps upon loop detection, followed by re-fusion [S2, unofficial].

**Loss Function:**
The optimization minimizes a combined loss:
$$ L = L_{rgb} + \lambda_{depth} L_{depth} + \lambda_{scale} L_{scale} + L_{reg} $$
- $L_{rgb}$: Photometric loss between rendered and observed RGB [G].
- $L_{depth}$: Depth loss if depth is available [G].
- $L_{scale}$: Scale regularization loss that penalizes anisotropic scales to encourage isotropic Gaussians [S1].
- $L_{reg}$: Other regularization terms [G].

**Parameters:**
- $\lambda_{scale}$: Weight for scale regularization. Not given in the sources.
- Keyframe interval: Not given in the sources.
- Sub-map size limit: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Sub-map fusion requires accurate pose alignment; errors in initial pose estimation can lead to misaligned Gaussians [G].
- **Boundaries:** Handling the boundary between sub-maps during fusion is critical to avoid artifacts [G].
- **Degenerate Input:** Rapid motion or textureless regions can cause tracking failure [G].

## Subtopics

### MonoGS
MonoGS is a monocular RGB-only SLAM method that performs online optimization by mapping the scene as 3D Gaussian Splatting (3DGS) primitives [S2, unofficial]. It restricts the joint estimation of camera poses and Gaussian map parameters to a selected set of keyframes, enabling real-time tracking and mapping from a single camera [S1].

### Vox-Fusion
Vox-Fusion is a hybrid SLAM system combining a voxel-based neural implicit surface representation with an octree structure for dynamic scene expansion [S3]. It encodes and optimizes each scene voxel implicitly, supports incremental mapping without prior environment knowledge, leverages a multi-process framework for heightened speed, and demonstrates improved accuracy and completeness compared to prior methods [S3].

### Neural SLAM Pipeline
Neural SLAM Pipeline is an end-to-end simultaneous localization and mapping system that produces dense, photorealistic maps while tracking camera pose, replacing sparse classical SLAM outputs [S4, unofficial]. It tracks the current frame against the existing map, updates the map by inserting new Gaussians where coverage is poor and refining existing ones, optionally performs loop closure to correct drift, and continuously renders the photorealistic map [S4, unofficial]. It offers dense photorealistic maps and supports relighting, but requires heavier compute and is less mature for real-time edge hardware [S4, unofficial].

### RTG-SLAM
RTG-SLAM is a Gaussian SLAM method that reduces cost by partitioning the Gaussian map into stable and unstable sets, freezing stable Gaussians [S5]. It optimizes and renders only the unstable Gaussians and pixels with new observations or large residuals [S5]. On Replica office0 (20 RTG RGB-D frames), it achieves a wrapped time of 884.60 ms/frame (1.130 frames/s), trajectory error of 0.00910 m, and model size of 10.35 MiB [S5].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity depends on the number of Gaussians $N$ and the number of keyframes; rendering is $O(N)$ per pixel, but optimization is iterative [G].
- Memory complexity is $O(N)$ for storing Gaussian parameters [G].

**Measured Performance:**
- On the Replica dataset, Gaussian-SLAM achieves PSNR 37.50, SSIM 0.96, and LPIPS 0.07 [S1].

**Scaling:**
- Sub-map fusion allows scaling to larger environments by limiting the size of individual optimization problems [G].

**Strengths and Limitations:**
- **Strengths:** Stable localization due to scale regularization [S1].
- **Limitations:** Requires sub-map fusion logic, which adds complexity [G].

**When to use it and when not:**
- Use when mapping large-scale environments where a single global map is too large or unstable [G].
- Do not use if real-time performance on edge hardware is critical, as neural SLAM methods generally require heavier compute [S4, unofficial].

## Background
Gaussian-SLAM was introduced by Yugay et al. in 2024 [S2, unofficial]. It is part of the 2024 wave of Gaussian Splatting SLAM methods that leverage the efficiency and quality of 3D Gaussian Splatting for simultaneous localization and mapping [S4, unofficial]. The method addresses the limitations of previous NeRF-based SLAM systems by providing a more explicit and editable geometric representation [S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S5] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
