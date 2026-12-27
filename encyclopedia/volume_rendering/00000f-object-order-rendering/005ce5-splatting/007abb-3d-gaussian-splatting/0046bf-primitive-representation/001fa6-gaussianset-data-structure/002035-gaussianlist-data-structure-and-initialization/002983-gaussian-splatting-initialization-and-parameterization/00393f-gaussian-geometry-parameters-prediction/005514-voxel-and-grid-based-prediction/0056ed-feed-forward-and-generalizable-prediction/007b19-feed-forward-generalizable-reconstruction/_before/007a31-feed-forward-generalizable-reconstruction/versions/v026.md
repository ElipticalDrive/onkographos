# Feed-forward Generalizable Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, Generalizable 3DGS, Single-pass 3DGS

## Overview
Feed-forward Generalizable Reconstruction refers to a class of methods that predict a complete 3D Gaussian Splatting (3DGS) representation directly from input images in a single forward pass, eliminating the need for per-scene gradient-based optimization [G]. Unlike traditional 3DGS which requires iterative optimization for each new scene, these methods leverage large-scale training on diverse datasets to learn priors about geometry and appearance, enabling immediate inference on unseen scenes [G]. They distinguish themselves from sibling methods like [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by often employing more complex architectural strategies (e.g., voxelization, latent spaces, or resource-aware allocation) to handle scale, resolution, and generalization challenges, and from [Latent Space Representation](19901-latent-space-representation.md) by typically predicting explicit Gaussian primitives rather than compressed latent codes that require decoding [G].

## Shared principles
All methods in this family share the core objective of mapping input image features to a set of 3D Gaussian parameters $\mathcal{G} = \{\mu, \Sigma, \alpha, c\}$ without per-scene gradient descent [G].
1. **Input Representation:** Inputs are typically one or more RGB images $I \in \mathbb{R}^{H \times W \times 3}$ [G]. Some methods require known camera poses $P$, while others predict poses or operate on uncalibrated inputs [G].
2. **Feature Encoding:** A shared encoder (e.g., Vision Transformer, CNN) extracts multi-scale features from the input images [G]. Cross-attention or cost volumes are often used to aggregate multi-view information [G].
3. **Primitive Prediction:** A decoder head predicts Gaussian attributes [G]. These attributes are usually: Mean ($\mu$), Covariance ($\Sigma$), Opacity ($\alpha$), and Color ($c$) [G].
4. **Differentiable Rendering:** The predicted Gaussians are rendered into target views using differentiable rasterization to compute reconstruction losses (e.g., L1, SSIM, LPIPS) for training the network [G].
5. **Generalization:** The network is trained on a large dataset of scenes to learn priors about geometry and appearance, allowing inference on unseen scenes [G].

## Subtopics

### [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md)
Direct Pixel-Wise Regression is a feed-forward method that predicts a set of 3D Gaussian primitives directly from input image patches, establishing a one-to-one correspondence between 2D pixels and 3D Gaussians. It differs from sibling methods like [Triplane-LRM](16746-feed-forward-generalizable-reconstruction.md) by avoiding fixed-resolution latent representations (e.g., triplanes), thereby enabling pixel-aligned prediction of per-Gaussian colors and scaling Gaussian count with input resolution to capture high-frequency details.

### [Latent Space Representation](19901-latent-space-representation.md)
Latent Space Representation methods map input images to a compact, structured latent code (tokens, features, or distributions) which is subsequently decoded into explicit 3D Gaussian primitives, enabling generalizable reconstruction without per-scene optimization [G]. Unlike sibling methods that predict Gaussians directly from pixel-wise features or cost volumes, this family explicitly models the scene as a set of learnable latent entities (e.g., tokens or entropy-coded features) to enforce global consistency, reduce representation bloat, or handle ambiguity [G].

### Sliding Window Large-scale Reconstruction
Use sliding windows to process the sequence and construct a unified large-scale Gaussian scene [S2, unofficial]. Successfully applied to a KITTI street sequence containing over 1,000 frames [S2, unofficial].

## Background
SplatterImage [105] works on single-view data by utilizing a U-Net [106] network to translate the input image into attributes on Gaussians [S1, unofficial]. It can be extended to multi-view inputs by aggregating predicted Gaussians from different viewpoints via warping operations [S1, unofficial]. MVSplat [104] brings the cost volume representation into sparse view reconstruction, using it for input to the attribute prediction network for Gaussians [S1, unofficial]. InfiniSplat v2 applies the feed-forward reconstructor to a KITTI [Geiger et al., 2013] street sequence of over 1,000 frames using sliding windows to construct a large-scale Gaussian scene [S2, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
