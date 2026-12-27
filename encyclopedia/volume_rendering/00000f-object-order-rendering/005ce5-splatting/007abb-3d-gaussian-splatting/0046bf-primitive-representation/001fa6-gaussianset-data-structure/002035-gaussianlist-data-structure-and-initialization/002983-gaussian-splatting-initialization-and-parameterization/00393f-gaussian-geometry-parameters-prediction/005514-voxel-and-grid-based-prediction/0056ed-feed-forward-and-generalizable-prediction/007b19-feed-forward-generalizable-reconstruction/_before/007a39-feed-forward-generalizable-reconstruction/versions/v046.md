# Feed-forward Generalizable Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, Instant 3DGS, Any-view 3DGS

## Overview
Feed-forward Generalizable Reconstruction refers to a family of methods that predict a 3D Gaussian Splatting (3DGS) representation directly from input images in a single forward pass, eliminating the iterative per-scene optimization loop required by standard 3DGS [G]. This approach solves the latency and compute bottlenecks of optimization-based reconstruction, enabling real-time novel view synthesis from sparse or uncalibrated inputs. Unlike sibling methods that rely on fixed latent grids or direct pixel-wise regression without geometric consistency, this family typically employs cross-view aggregation (e.g., cost volumes, transformers) to ensure multi-view geometric coherence before decoding Gaussian parameters [S1, unofficial].

## Shared principles
The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views, bypassing the per-scene optimization loop required by standard 3D Gaussian Splatting [G]. The general pipeline involves:
1. **Feature Extraction:** Encoding input images into feature maps using a neural network backbone [G].
2. **Cross-View Aggregation:** Fusing features from multiple views to establish geometric consistency, often via cost volumes, epipolar transformers, or attention mechanisms [S1, unofficial].
3. **Parameter Prediction:** Decoding the fused features into Gaussian attributes [G].
4. **Rendering:** Differentiable splatting of the predicted Gaussians to render novel views for supervision during training [G].

Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

## Subtopics

### [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md)
Direct Pixel-Wise Regression is a feed-forward method that predicts 3D Gaussian parameters directly from image patches, establishing a one-to-one correspondence between 2D pixels and 3D Gaussians. It differs from non-pixel-aligned methods like Triplane-LRM by using a fixed patch size ($8 \times 8$) to unpatchify features into Gaussians, creating a shortcut for learning accurate per-Gaussian colors directly from input RGB images. See [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md).

### [Latent Space Representation](19901-latent-space-representation.md)
Latent Space Representation methods predict 3D Gaussian parameters via a neural network conditioned on input views, bypassing the per-scene optimization loop required by standard 3D Gaussian Splatting [G]. Unlike sibling methods that may rely on dense view-aligned primitives or direct pixel-wise regression, this family focuses on compressing scene information into a structured latent space (tokens or feature maps) to ensure global consistency and efficiency [G]. It sets itself apart by decoupling the feature extraction from the explicit geometry generation, allowing for a fixed budget of Gaussians regardless of input view count [G]. See [Latent Space Representation](19901-latent-space-representation.md).

### Sliding Window Large-scale Reconstruction
Use sliding windows to process the sequence and construct a unified large-scale Gaussian scene [S2, unofficial]. Successfully applied to a KITTI street sequence containing over 1,000 frames [S2, unofficial].

## Background
The concept of predicting Gaussian attributes directly from images was introduced by SplatterImage, which utilizes a U-Net network to translate a single input image into Gaussian attributes [S1, unofficial]. This single-view approach can be extended to multi-view inputs by aggregating predicted Gaussians from different viewpoints via warping operations [S1, unofficial]. Other early works like PixelNeRF and MVSplat brought cost volume representations into sparse view reconstruction, using them as input to attribute prediction networks for Gaussians [S1, unofficial]. More recently, InfiniSplat v2 demonstrated the scalability of this approach by applying a feed-forward reconstructor to large-scale KITTI street sequences using sliding windows [S2, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
