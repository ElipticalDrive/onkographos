# Feed-forward Generalizable Reconstruction
## Overview
Feed-forward Generalizable Reconstruction refers to methods that predict 3D Gaussian Splatting (3DGS) parameters directly from input images via a neural network, enabling novel-view synthesis without per-scene optimization [G]. It distinguishes itself from optimization-based methods (e.g., Original 3DGS) by eliminating the iterative per-scene optimization loop, and from implicit field methods (e.g., NeRF) by explicitly predicting a sparse, differentiable primitive representation that renders efficiently [G].

## Shared principles
The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views [G]. The general pipeline involves feature extraction, cross-view aggregation, parameter prediction, and differentiable splatting for supervision [G]. Full mathematical formulations and detailed steps are covered in the parent article [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) [G].
Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

## Subtopics

### [AnySplat Pipeline](12847-anysplat-pipeline.md)
Predicts 3D Gaussians and camera poses from uncalibrated images. Distinguishes itself by employing a differentiable voxelization module to convert pixel-wise Gaussians into a structured pre-voxel representation, supervised by pseudo-geometry priors from a pretrained VGGT model. Choose when uncalibrated inputs and geometric consistency are required.

### [Splatt3R](16423-splatt3r.md)
Predicts per-pixel Gaussians from uncalibrated stereo pairs using a frozen MASt3R backbone and a parallel Gaussian head. Distinguishes itself by employing a loss masking strategy to supervise extrapolated viewpoints beyond the stereo baseline, allowing reconstruction of scenes with significant baseline separation. Choose for stereo inputs with large viewpoint differences.

### [RLSplat](16575-rlsplat.md)
A resource-linear framework that generates exactly $B$ Gaussians via a learned allocation policy and local cross-attention. Distinguishes itself from pruning-based methods by ensuring inference latency and peak memory scale linearly with $B$. Choose for applications with strict resource constraints such as AR/VR and robotics.

### [LGTM (Less Gaussians, Texture More)](17426-lgtm-less-gaussians-texture-more.md)
Predicts compact 2D Gaussians coupled with per-primitive texture maps. Distinguishes itself by decoupling appearance and geometry to solve the quadratic growth in primitive count, enabling high-fidelity 4K synthesis. Choose for texture-heavy scenes requiring high resolution.

### [InfiniSplat v2](17642-infinisplat-v2.md)
Decouples geometry and attribute prediction, freezing the geometry branch and using ground-truth camera poses for alignment during training. Distinguishes itself by preventing geometric degradation and improving rendering quality under large viewpoint changes. Choose for arbitrary input views with significant angular shifts.

### [DepthSplat](18278-depthsplat.md)
Connects multi-view depth estimation with Gaussian splatting by leveraging pre-trained monocular depth features to augment multi-view feature matching. Distinguishes itself by combining cost volumes and monocular features early to handle occlusions, low-textured areas, and non-Lambertian surfaces. Choose for challenging depth prediction scenarios.

### [VG2GT](18425-vg2gt.md)
A non-pixel-aligned framework that directly regresses geometrically accurate Gaussians and camera parameters from unposed and uncalibrated images. Distinguishes itself by avoiding intermediate pixel-aligned representations and using a frozen visual foundation model with stochastic solid volume rendering. Choose when geometric accuracy without pixel-Gaussian correspondence is prioritized.

### [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md)
Predicts 3D Gaussians directly from input image patches with a fixed patch size. Distinguishes itself by establishing a one-to-one correspondence between 2D pixels and 3D Gaussians, avoiding blurring issues associated with non-pixel-aligned predictions. Choose when accurate per-Gaussian colors from input RGB are prioritized.

### [WildSplat](19321-wildsplat.md)
Decouples geometry from appearance to enable appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images. Distinguishes itself by operating in a single forward pass using a reference image for appearance injection, handling inconsistent photometric conditions. Choose for sparse, in-the-wild image collections.

### [StereoGaussians](19766-stereogaussians.md)
Predicts metric 3D Gaussians from a single calibrated stereo pair. Distinguishes itself by fixing the front-layer stereo depth and bounding image-plane offsets to provide a structural prior, unlike transformer-based synthesizers that bypass explicit geometry. Choose for nearby-view extrapolation from stereo pairs.

### [Latent Space Representation](19901-latent-space-representation.md)
Encodes scene information into a compact latent space (tokens or grids) before decoding explicit geometry. Distinguishes itself by emphasizing structured intermediate representations to ensure global consistency and computational efficiency. Choose when computational efficiency and global consistency are paramount.

### Sliding Window Large-scale Reconstruction
Uses sliding windows to process a sequence of images and construct a unified large-scale Gaussian scene [S2, unofficial]. Distinguishes itself by enabling reconstruction of sequences with over 1,000 frames [S2, unofficial]. Choose for large-scale street or trajectory data [S2, unofficial].

## Background
The concept of feed-forward generalizable reconstruction for 3D Gaussians emerged as an alternative to per-scene optimization, aiming to reduce inference time and enable real-time novel view synthesis [G]. Early works like SplatterImage [S1, unofficial] utilized U-Net networks to translate single-view images into Gaussian attributes, which could be extended to multi-view inputs via warping [S1, unofficial]. Subsequent research expanded this to multi-view settings, incorporating cost volumes (e.g., MVSplat [S1, unofficial]) to handle sparse view reconstruction [S1, unofficial]. The field has evolved to address specific challenges such as large-scale reconstruction using sliding windows on sequences like KITTI [S2, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
