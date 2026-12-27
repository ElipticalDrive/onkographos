# Feed-forward Generalizable Reconstruction


## Overview
Feed-forward Generalizable Reconstruction refers to a family of methods that predict 3D Gaussian Splatting (3DGS) parameters directly from input images via a neural network, enabling novel-view synthesis without per-scene optimization [G]. Unlike traditional 3DGS which requires iterative optimization for each new scene, these methods generalize across scenes by learning a mapping from 2D observations to 3D primitives [G]. They are distinguished from sibling methods by their specific architectural choices regarding feature aggregation, geometry-attribute decoupling, and resource efficiency, as detailed in the subtopics.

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

### [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md)
Direct Pixel-Wise Regression is a feed-forward method that predicts 3D Gaussian primitives directly from input image patches, establishing a one-to-one correspondence between 2D pixels and 3D Gaussians [G]. It distinguishes itself from sibling methods like [FineSplat](15257-finesplat.md) and [Generalizable Pixel-Wise 3D Gaussian Splatting](17059-generalizable-pixel-wise-3d-gaussian-splatting.md) by using a fixed patch size for both patchifying and unpatchifying, resulting in a total output of $N \cdot HW$ Gaussians that scales with input resolution, whereas other methods use fixed-resolution representations or iterative refinement [G]. This pixel-aligned scheme creates a shortcut for learning accurate per-Gaussian colors from input RGB images, avoiding the blurring issues associated with non-pixel-aligned predictions like those in [Triplane-LRM](16746-feed-forward-generalizable-reconstruction.md) [G].

### [StereoGaussians](19766-stereogaussians.md)
StereoGaussians is a feed-forward method that predicts a metric 3D Gaussian Splatting (3DGS) representation from a single calibrated stereo pair, enabling nearby-view extrapolation without per-scene optimization [G]. It distinguishes itself from [AnySplat Pipeline](12847-anysplat-pipeline.md), which refines inverse depth through a composer, by fixing the front-layer stereo depth and bounding image-plane offsets to provide a structural prior [G]. Unlike transformer-based synthesizers that bypass explicit geometry, StereoGaussians uses explicit feed-forward multi-view Gaussian prediction [G].

### [Latent Space Representation](19901-latent-space-representation.md)
Latent Space Representation methods predict 3D Gaussian parameters via a neural network conditioned on input views, encoding scene information into a compact latent space before decoding explicit geometry [G]. Unlike sibling methods that may rely on dense view-aligned primitives or direct pixel-wise regression, this family emphasizes a structured intermediate representation (tokens or grids) to ensure global consistency and computational efficiency [G].

### Sliding Window Large-scale Reconstruction
Uses sliding windows to process the sequence and construct a unified large-scale Gaussian scene [S2, unofficial]. Successfully applied to a KITTI street sequence containing over 1,000 frames [S2, unofficial].

## Background
SplatterImage [105] works on single-view data by utilizing a U-Net [106] network to translate the input image into attributes on Gaussians [S1, unofficial]. It can be extended to multi-view inputs by aggregating predicted Gaussians from different viewpoints via warping operations [S1, unofficial]. InfiniSplat v2 applies the feed-forward reconstructor to a KITTI street sequence of over 1,000 frames using sliding windows to construct a large-scale Gaussian scene [S2, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
