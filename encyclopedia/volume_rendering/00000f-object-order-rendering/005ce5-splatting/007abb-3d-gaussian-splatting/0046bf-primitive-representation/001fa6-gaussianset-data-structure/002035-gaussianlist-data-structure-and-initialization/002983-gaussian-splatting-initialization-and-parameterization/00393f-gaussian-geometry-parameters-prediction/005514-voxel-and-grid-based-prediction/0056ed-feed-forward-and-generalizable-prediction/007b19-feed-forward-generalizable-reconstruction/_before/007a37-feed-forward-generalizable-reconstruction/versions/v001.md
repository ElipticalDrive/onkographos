# Feed-forward Generalizable Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, Generalizable 3DGS, FF3DGS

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

### [AnySplat Pipeline](12847-anysplat-pipeline.md)
A transformer-based method that predicts 3D Gaussian parameters, depth maps, and camera poses directly from uncalibrated multi-view images without external geometric priors. It sets itself apart by using a unified end-to-end network trained with pseudo-geometry supervision from a pretrained VGGT model, eliminating the need for iterative optimization or external pose/depth estimators. Choose this when dealing with unconstrained, uncalibrated image sets where pose estimation is unreliable.

### [Splatt3R](16423-splatt3r.md)
A feed-forward method that predicts 3D Gaussian primitives from a pair of uncalibrated natural images, extending the MASt3R foundation model with a parallel Gaussian prediction head. It differs from siblings by supporting extrapolation to viewpoints outside the stereo baseline via a loss masking strategy based on frustum culling and covisibility testing, whereas generalizable methods are often limited to interpolation. Choose this for stereo pairs where wide-baseline extrapolation is required.

### [RLSplat](16575-rlsplat.md)
A resource-linear, budget-controllable framework that ensures inference latency, memory, and representation size decrease linearly as the target Gaussian budget $B$ is reduced. Unlike prior methods that predict dense candidates and prune them (resulting in constant inference costs), RLSplat learns a Gaussian allocation policy to distribute exactly $B$ Gaussians from the start. Choose this for resource-constrained applications like AR/VR where strict memory/latency budgets are necessary.

### [LGTM (Less Gaussians, Texture More)](17426-lgtm-less-gaussians-texture-more.md)
A framework that predicts compact 2D Gaussian primitives coupled with per-primitive texture maps to enable high-fidelity 4K novel view synthesis without per-scene optimization. It solves the quadratic growth in primitive count inherent in pixel-aligned methods by decoupling geometry and appearance, allowing a compact geometric set to represent rich texture via learned maps. Choose this when high-resolution texture fidelity is critical and primitive count must be minimized.

### [InfiniSplat v2](17642-infinisplat-v2.md)
A method for arbitrary input views that decouples geometry and attribute prediction, uses ground-truth camera poses for alignment during training, and employs large-angle target view supervision. It differs from siblings by freezing the geometry branch to prevent geometric degradation during joint optimization and using GT poses to avoid pose errors under large-angle supervision. Choose this for scenarios involving large viewpoint changes where geometric stability is paramount.

### [DepthSplat](18278-depthsplat.md)
A method that integrates pre-trained monocular depth features into a multi-view cost volume framework to reconstruct 3D Gaussians from multi-view images. It solves robust depth estimation in challenging scenarios (occlusions, low-texture) where standard MVS fails, and scale ambiguity where monocular estimation fails, by leveraging the synergy between depth and Gaussian splatting. Unlike TranSplat, it combines cost volumes and monocular features early to ensure multi-view consistency. Choose this when multi-view consistency and robustness to textureless regions are required.

### [VG2GT](18425-vg2gt.md)
A non-pixel-aligned framework that directly regresses geometrically accurate Gaussian scenes and camera parameters from unposed, uncalibrated images using a frozen VGGT backbone. It distinguishes itself from siblings like AnySplat by avoiding intermediate pixel-aligned representations, decoding directly from structured voxel features to reduce uneven distributions and cross-view inconsistencies. Choose this for high-accuracy geometric reconstruction from uncalibrated inputs without pixel-aligned artifacts.

### [WildSplat](19321-wildsplat.md)
A feed-forward framework for appearance-conditioned novel-view synthesis from sparse, unposed, in-the-wild images. It explicitly decouples geometry from appearance to handle inconsistent photometric conditions (varying weather/lighting) which typically cause entangled representations in existing methods to fail. Choose this when the input images have significant photometric inconsistencies or when appearance conditioning from a reference image is required.

### [StereoGaussians](19766-stereogaussians.md)
A method that predicts a metric 3D Gaussian representation from a single calibrated stereo pair, enabling nearby-view extrapolation. It differs from siblings by freezing a pretrained stereo encoder to extract geometric anchors and using a second Gaussian layer on an expanded canvas to explicitly address disocclusion and outside-field-of-view content. Choose this for calibrated stereo inputs where metric accuracy and handling of disocclusions are critical.

## Background
The concept of feed-forward generalizable reconstruction emerged as a solution to the computational bottleneck of per-scene optimization in 3D Gaussian Splatting [G]. Traditional 3DGS requires minutes to hours of optimization per scene, making it unsuitable for real-time or large-scale applications [G]. Early generalizable methods adapted techniques from Neural Radiance Fields (NeRF) and Multi-View Stereo (MVS) to predict implicit fields or explicit primitives directly from images [G]. The introduction of foundation models like MASt3R and VGGT provided robust geometric priors that significantly improved the quality of feed-forward predictions . Recent developments focus on efficiency (RLSplat), texture fidelity (LGTM), and handling challenging conditions like wild images (WildSplat) or large viewpoint changes (InfiniSplat v2) .

