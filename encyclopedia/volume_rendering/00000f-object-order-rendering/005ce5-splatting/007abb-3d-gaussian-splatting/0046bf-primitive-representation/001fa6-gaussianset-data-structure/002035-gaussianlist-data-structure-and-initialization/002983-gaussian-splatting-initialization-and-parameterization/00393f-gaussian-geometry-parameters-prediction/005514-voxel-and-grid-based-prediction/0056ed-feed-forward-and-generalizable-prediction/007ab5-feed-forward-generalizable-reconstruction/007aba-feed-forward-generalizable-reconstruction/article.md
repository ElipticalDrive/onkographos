# Feed-forward Generalizable Reconstruction
## Overview
Feed-forward Generalizable Reconstruction predicts a 3D Gaussian Splatting (3DGS) representation directly from a set of input images in a single forward pass, eliminating the need for per-scene optimization [G]. It distinguishes itself from sibling methods like [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by often employing structured representations (e.g., voxels, anchors) or decoupled geometry-attribute pipelines to improve geometric consistency and resolution scalability, and from [Latent Space Representation](19901-latent-space-representation.md) by predicting explicit Gaussian primitives rather than latent codes that require decoding [G].

## Shared principles
Builds on the shared principles of [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) [G].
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
Predicts 3D Gaussians from uncalibrated images using a Differentiable Voxelization module to convert pixel-wise Gaussians into a structured pre-voxel representation, supervised by pseudo-geometry priors from a pretrained VGGT model [G]. Choose when needing uncalibrated inputs with robust geometric supervision [G].

### [Splatt3R](16423-splatt3r.md)
Predicts per-pixel Gaussian attributes from two uncalibrated images using a frozen MASt3R backbone and a parallel Gaussian head, employing loss masking to supervise extrapolated viewpoints beyond the stereo baseline [G]. Choose for uncalibrated stereo pairs requiring large-baseline extrapolation [G].

### [RLSplat](16575-rlsplat.md)
A resource-linear framework that generates exactly $B$ Gaussians for a target budget using a learned allocation policy and local cross-attention refinement, ensuring inference latency scales linearly with $B$ [G]. Choose for strict resource constraints (AR/VR/robotics) requiring predictable memory and compute scaling [G].

### [LGTM (Less Gaussians, Texture More)](17426-lgtm-less-gaussians-texture-more.md)
Predicts compact 2D Gaussian primitives coupled with per-primitive texture maps to enable high-fidelity 4K novel view synthesis, decoupling geometry and appearance to solve quadratic primitive growth [G]. Choose for high-resolution synthesis where memory and compute limits are critical [G].

### [InfiniSplat v2](17642-infinisplat-v2.md)
Decouples geometry and attribute prediction, uses ground-truth camera poses for alignment during training, and employs a learned update stage with large-angle target view supervision [G]. Choose for large-angle novel view synthesis requiring pose alignment and iterative refinement [G].

### [DepthSplat](18278-depthsplat.md)
Connects multi-view depth estimation with Gaussian splatting by leveraging pre-trained monocular depth features to augment multi-view feature matching, solving robust depth prediction in challenging scenarios [G]. Choose for scenes with occlusions, low texture, or non-Lambertian surfaces where standard multi-view stereo fails [G].

### [VG2GT](18425-vg2gt.md)
A non-pixel-aligned framework that directly regresses geometrically accurate Gaussian scenes and camera parameters from unposed/uncalibrated images using a frozen VGGT backbone and a multi-scale differentiable voxel module [G]. Choose for unposed/uncalibrated inputs requiring geometric consistency without pixel-aligned artifacts [G].

### [WildSplat](19321-wildsplat.md)
Designed for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images, explicitly decoupling geometry from appearance to handle inconsistent photometric conditions [G]. Choose for in-the-wild sparse image sets with varying lighting, weather, or time of day [G].

### [StereoGaussians](19766-stereogaussians.md)
Predicts metric 3DGS from a single calibrated stereo pair using a frozen stereo encoder and a trainable predictor that generates two Gaussian layers on an expanded image canvas to handle disocclusions [G]. Choose for calibrated stereo pairs requiring metric depth and robust disocclusion handling [G].

## Background
Not given in the sources.

