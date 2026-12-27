# Feed-forward Generalizable Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, FF3DGS

## Overview
Feed-forward Generalizable Reconstruction predicts 3D Gaussian Splatting parameters directly from input images via a neural network, enabling novel-view synthesis without per-scene optimization [G]. Unlike traditional 3DGS which requires iterative optimization for each new scene, these methods generalize across scenes by learning a mapping from 2D observations to 3D primitives [G].

## Shared principles
The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views [G]. The general pipeline involves:
1. **Feature Extraction:** Encoding input images into feature maps using a neural network backbone [G].
2. **Cross-View Aggregation:** Fusing features from multiple views to establish geometric consistency, often via cost volumes, epipolar transformers, or attention mechanisms [G].
3. **Parameter Prediction:** Decoding the fused features into Gaussian attributes [G].
4. **Rendering:** Differentiable splatting of the predicted Gaussians to render novel views for supervision during training [G].

Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

## Subtopics

### [AnySplat Pipeline](12847-anysplat-pipeline.md)
Predicts 3D Gaussians and camera poses from uncalibrated images. It distinguishes itself by employing a differentiable voxelization module to convert pixel-wise Gaussians into a structured pre-voxel representation, supervised by pseudo-geometry priors from a pretrained VGGT model. Choose this method when a structured voxel representation is required from uncalibrated inputs.

### [Splatt3R](16423-splatt3r.md)
Predicts per-pixel Gaussian attributes from two uncalibrated images by extending the MASt3R foundation model with a parallel Gaussian head. It sets itself apart by using a loss masking strategy to supervise extrapolated viewpoints beyond the stereo baseline. Choose this method when reconstructing scenes with significant baseline separation from stereo pairs.

### [RLSplat](16575-rlsplat.md)
A resource-linear framework that generates exactly $B$ Gaussians for a target budget using a learned allocation policy and local cross-attention. It differs from pruning-based siblings by ensuring inference latency and peak memory scale linearly with $B$. Choose this method when strict resource constraints (e.g., AR/VR, robotics) require budget-controllable inference.

### [LGTM (Less Gaussians, Texture More)](17426-lgtm-less-gaussians-texture-more.md)
Predicts compact 2D Gaussian primitives coupled with per-primitive texture maps. It decouples geometry and appearance to solve the quadratic growth in primitive count inherent in existing feed-forward methods. Choose this method when high-fidelity 4K novel view synthesis is needed without per-scene optimization.

### [InfiniSplat v2](17642-infinisplat-v2.md)
Decouples geometry and attribute prediction, using ground-truth camera poses for alignment during training and a two-stage refinement process. It freezes the geometry branch to prevent degradation caused by joint optimization and employs large-angle target view supervision. Choose this method when large viewpoint changes require stable geometry and attribute refinement.

### [DepthSplat](18278-depthsplat.md)
Connects multi-view depth estimation with Gaussian splatting by leveraging pre-trained monocular depth features to augment multi-view feature matching. It robustly handles occlusions, low-textured areas, and non-Lambertian surfaces where standard multi-view stereo fails. Choose this method when robust depth prediction is needed in challenging scenarios.

### [VG2GT](18425-vg2gt.md)
Directly regresses geometrically accurate Gaussian scenes and camera parameters from unposed and uncalibrated images. It avoids intermediate pixel-aligned representations by decoding directly from structured voxel features refined by a multi-scale differentiable voxel module. Choose this method when avoiding pixel-aligned artifacts and reducing training costs with frozen foundation models is prioritized.

### [WildSplat](19321-wildsplat.md)
Designed for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images. It explicitly decouples geometry from appearance to handle inconsistent photometric conditions (e.g., varying weather, lighting) in a single forward pass. Choose this method when synthesizing views under varying photometric conditions from sparse inputs.

## Background
The concept of feed-forward 3D Gaussian Splatting emerged as a solution to the computational bottleneck of per-scene optimization in traditional 3DGS [G]. By leveraging large-scale pretrained vision foundation models (e.g., MASt3R, VGGT, DINOv2) and differentiable rendering, these methods enable real-time novel view synthesis from arbitrary image sets [G]. The field has evolved from simple pixel-wise regression to more sophisticated architectures involving voxelization, texture mapping, and resource-aware allocation [G].

