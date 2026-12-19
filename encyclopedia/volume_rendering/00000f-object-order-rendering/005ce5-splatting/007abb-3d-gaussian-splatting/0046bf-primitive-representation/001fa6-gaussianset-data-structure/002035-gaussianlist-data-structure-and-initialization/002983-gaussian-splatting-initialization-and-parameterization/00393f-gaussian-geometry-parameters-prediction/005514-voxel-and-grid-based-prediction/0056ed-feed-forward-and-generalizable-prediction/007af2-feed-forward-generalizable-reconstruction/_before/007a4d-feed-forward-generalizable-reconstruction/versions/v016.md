# Feed-forward Generalizable Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, FF3DGS, Generalizable Gaussian Splatting

## Overview
Feed-forward Generalizable Reconstruction refers to a family of methods that predict a 3D Gaussian Splatting (3DGS) representation directly from input images in a single forward pass, eliminating the iterative per-scene optimization loop required by standard 3DGS [G]. This approach solves the latency and compute bottlenecks of optimization-based reconstruction, enabling real-time novel view synthesis from sparse or uncalibrated inputs. Unlike sibling methods that rely on fixed latent grids or direct pixel-wise regression without geometric consistency, this family typically employs cross-view aggregation (e.g., cost volumes, transformers) to ensure multi-view geometric coherence before decoding Gaussian parameters .

## Shared principles
The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views, bypassing the per-scene optimization loop required by standard 3D Gaussian Splatting [G]. The general pipeline involves:
1. **Feature Extraction:** Encoding input images into feature maps using a neural network backbone [G].
2. **Cross-View Aggregation:** Fusing features from multiple views to establish geometric consistency, often via cost volumes, epipolar transformers, or attention mechanisms .
3. **Parameter Prediction:** Decoding the fused features into Gaussian attributes [G].
4. **Rendering:** Differentiable splatting of the predicted Gaussians to render novel views for supervision during training [G].

Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

## Subtopics

### [AnySplat Pipeline](12847-anysplat-pipeline.md)
Predicts Gaussians, depth, and camera poses from uncalibrated images using a transformer-based encoder-decoder and differentiable voxelization. Chosen when uncalibrated inputs and joint pose estimation are required.

### [Splatt3R](16423-splatt3r.md)
Predicts Gaussians from uncalibrated stereo pairs using a frozen MASt3R backbone and a parallel Gaussian head. Chosen for wide-baseline extrapolation and in-the-wild stereo inputs.

### [RLSplat](16575-rlsplat.md)
A resource-linear framework that allocates a specific Gaussian budget $B$ via a policy network. Chosen when inference latency and memory must scale linearly with the number of primitives.

### [LGTM (Less Gaussians, Texture More)](17426-lgtm-less-gaussians-texture-more.md)
Predicts compact 2D Gaussians with per-primitive texture maps. Chosen for high-resolution (4K) synthesis where memory limits standard 3DGS.

### [InfiniSplat v2](17642-infinisplat-v2.md)
Decouples geometry and attribute prediction, using GT poses for alignment and large-angle supervision. Chosen for robustness under large viewpoint changes.

### [DepthSplat](18278-depthsplat.md)
Combines monocular depth features with multi-view cost volumes. Chosen for robust depth prediction in low-texture or occluded scenes.

### [VG2GT](18425-vg2gt.md)
Regresses Gaussians from structured voxel features rather than pixel-aligned primitives. Chosen to mitigate cross-view inconsistencies and uneven distributions in pixel-aligned methods.

### [WildSplat](19321-wildsplat.md)
Decouples geometry and appearance using a dual-branch architecture for in-the-wild images. Chosen when photometric conditions (lighting, weather) vary significantly.

### [StereoGaussians](19766-stereogaussians.md)
Predicts metric Gaussians from a single calibrated stereo pair using a two-layer approach for disocclusion handling. Chosen for nearby-view extrapolation from calibrated stereo.

## Background
The concept of generalizable reconstruction emerged from the need to replace the slow, iterative optimization of NeRF and 3DGS with feed-forward networks. Early works like MVSplat and PixelSplat adapted multi-view stereo principles to neural rendering . The integration of 3D Gaussian Splatting primitives into this paradigm began with methods like Gaussian Splatting from Stereo and subsequent feed-forward adaptations. The field has evolved from simple stereo pairs to arbitrary view counts, uncalibrated inputs, and resource-constrained deployments, leveraging foundation models (e.g., MASt3R, VGGT, DINO) for robust feature extraction .

