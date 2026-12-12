# Feed-forward and Generalizable Prediction

Also called: GRM, Generalizable Reconstruction Method

## Overview
Feed-forward and Generalizable Prediction methods predict 3D Gaussian Splatting (3DGS) parameters directly from input images in a single neural network pass, eliminating the iterative per-scene optimization required by traditional 3DGS [G]. This family solves the latency bottleneck of scene-specific training, enabling real-time novel view synthesis for unseen scenes [G]. It differs from sibling methods like [Gaussian Splatting Attribute Prediction](9961-gaussian-splatting-attribute-prediction.md) by focusing on the end-to-end reconstruction of geometry and appearance from raw pixels, and from [GO-Surf Neural Feature Grid Optimization](15383-go-surf-neural-feature-grid-optimization.md) by operating on explicit Gaussian primitives rather than neural feature grids [G].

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

### [HFGaussian](16422-hfgaussian.md)
HFGaussian is a generalizable, feed-forward framework for real-time 3D human avatar reconstruction that simultaneously estimates photometric appearance, geometric structure, and integrated biomechanical features (3D pose, 3D keypoints, and dense pose) from sparse input images. It distinguishes itself from sibling methods by decoupling human feature representation from standard Gaussian parameters via "feature splatting," allowing different frequencies of human attributes to be optimized independently, and by leveraging a subset of Gaussians as a point cloud for direct pose regression without per-subject fine-tuning.

### [ZeroGS](16425-zerogs.md)
ZeroGS is a pipeline for training 3D Gaussian Splatting (3DGS) from hundreds of unposed and unordered images without requiring Structure-from-Motion (SfM) tools like COLMAP. It differs from its siblings by leveraging a pretrained foundation model (Spann3R) to predict dense 3D Gaussians and pointmaps directly from image pairs, followed by an incremental registration process that refines camera poses and updates a training buffer. Unlike ACE0, which predicts sparse points using CNNs, ZeroGS predicts dense primitives using transformers and optimizes via rendering loss rather than reprojection error.

### [Deformation Field MLP](16430-deformation-field-mlp.md)
The Deformation Field MLP is a coordinate-based neural network that predicts spatial offsets for 3D Gaussian primitives to model dynamic motion or geometric corrections. It solves the problem of representing time-varying geometry or correcting static canonical shapes by decoupling motion and appearance, allowing the network to learn smooth deformations without overfitting to sparse views. Unlike grid-based or plane-based representations used in static scenes, this MLP approach is chosen for dynamic scenes because explicit point-based rendering exacerbates the high rank of dynamic data, making coordinate-based MLPs more effective.

### [Shape Completion Training](16514-shape-completion-training.md)
Shape Completion Training is a decoder-based method that predicts all 14 3D Gaussian attributes from partial input views without relying on target coordinates, utilizing a folding grid expansion to increase primitive density. It distinguishes itself from sibling methods by employing a fixed 2×2 folding grid to expand coarse Transformer predictions into a dense set of Gaussians, supervised by a composite loss of squared-ℓ2 Chamfer distance, nearest-neighbor attribute matching, and specific attribute-wise losses.

### [Feed-forward Generalizable Reconstruction](16746-feed-forward-generalizable-reconstruction.md)
Feed-forward generalizable reconstruction methods predict a 3D Gaussian Splatting (3DGS) representation directly from a set of input images in a single forward pass, eliminating the need for per-scene optimization [G]. Unlike traditional 3DGS which requires iterative optimization for each new scene, these methods learn a generalizable mapping from 2D image features to 3D Gaussian parameters, enabling real-time novel view synthesis for unseen scenes [G]. They differ from sibling methods like [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by often employing more complex cross-view aggregation mechanisms (e.g., transformers, cost volumes) to resolve geometric ambiguities, and from [Latent Space Representation](19901-latent-space-representation.md) by operating directly in the explicit Gaussian parameter space rather than a compressed latent code [G].

### [Feature Uplifting via Forward Rendering](16969-feature-uplifting-via-forward-rendering.md)
Feature Uplifting via Forward Rendering is a method to estimate 3D language features $f \in \mathbb{R}^d$ for 3D Gaussians from observed 2D features $F_{2D} \in \mathbb{R}^d$ by formulating the problem as a Maximum Likelihood (ML) or Maximum-a-Posteriori (MAP) estimation. It differs from back-projection methods (e.g., conventional semantic feature learning) by leveraging the forward rendering process to establish precise correspondence, eliminating costly back-projection or iterative optimization. The method interprets the optimal 3D feature as a weighted average of 2D features observed at pixels where the Gaussian has influence, with weights proportional to the Gaussian’s contribution.

### [Occam's LGS](16973-occam-s-lgs.md)
Occam's LGS is a training-free method for lifting 2D language features to 3D Gaussian representations. It solves the problem of expensive iterative optimization in feature space by using a probabilistic formulation of the Gaussian Splatting forward process to compute weighted multi-view feature aggregation. Unlike methods using scene-specific autoencoders (LangSplat) or quantization (LE Gaussians), Occam's LGS supports arbitrary-dimensional uncompressed features without compromising training speed.

### [Fast Feedforward 3D Gaussian Splatting Compression](19199-fast-feedforward-3d-gaussian-splatting-compression.md)
Fast Feedforward 3D Gaussian Splatting Compression (FCGS) is an autoencoder-based compression method for 3D Gaussian Splatting (3DGS) that addresses the fidelity drop caused by the non-invertibility of neural network transforms on geometry attributes. Unlike methods that modify Gaussian locations via anchor quantization, FCGS creates context grids in a feed-forward manner without altering the original Gaussian positions, eliminating the need for finetuning. It employs a Multi-Path Entropy Module (MEM) to bypass geometry attributes through the MLPs while adaptively masking color attributes, combined with autoregressive context models for inter- and intra-Gaussian dependencies.

### [SHARE](19401-share.md)
SHARE is a pose-free framework for generalizable 3D Gaussian splatting that estimates camera poses via predicted rays and uses anchor-aligned coarse-to-fine geometry estimation to predict 3D Gaussian parameters without ground-truth poses. It sets itself apart from sibling methods like [HFGaussian](16422-hfgaussian.md) and [ZeroGS](16425-zerogs.md) by explicitly integrating pose awareness into the cost volume aggregation process through Plücker ray conditioning, thereby mitigating the sensitivity to pose inaccuracies that plagues standard generalizable 3D Gaussian Splatting (g-3DGS) methods.

### [Feed-Forward Hierarchical Gaussian Diffusion](19615-feed-forward-hierarchical-gaussian-diffusion.md)
HiGDiff is a feed-forward reconstruction method for extreme CT (sparse-view, limited-angle, low-photon) that uses two explicit Gaussian banks (structure and detail) initialized from anatomical cues and refined via a sequential structure-to-detail diffusion hierarchy. It differs from single-bank Gaussian reconstruction by maintaining separate banks for global attenuation geometry and residual detail, and from dense voxel diffusion by operating on explicit Gaussian primitives with a sequential hierarchy.

### [Amortized Image Reconstruction (AIR)](19780-amortized-image-reconstruction-air.md)
Amortized Image Reconstruction (AIR) is a self-supervised feed-forward framework that reconstructs images using 2D Gaussian splatting by amortizing iterative Gaussian fitting into a single network pass, thereby eliminating per-image test-time optimization. Unlike methods that rely on handcrafted priors or require subsequent per-image refinement (e.g., Instant-GI, GaussianImage), AIR progressively predicts additional Gaussian primitives from reconstruction residuals in a stage-wise manner, activated only in under-reconstructed regions.

### [UniQueR](20146-uniquer.md)
UniQueR is a feedforward framework for fast 3D reconstruction from unposed images using sparse learnable 3D queries. It predicts camera-to-world transforms and per-view local point maps, then uses queries to spawn Gaussians rendered via differentiable splatting for supervision. It sets itself apart from alternative sparse-query methods by decoupling the attention mechanism between image tokens and 3D queries to achieve $O(QNT + Q^2)$ complexity, enabling high-resolution inference without prohibitive memory costs.

### [GS3](20638-gs3.md)
GS3 is an efficient self-supervised learning framework for point cloud representation that integrates 3D Gaussian Splatting (3DGS) into a rendering-based pretext task. It solves the computational and memory bottlenecks of existing volume-rendering-based self-supervised methods by replacing differentiable volume rendering with a fast tile-based rasterizer. Unlike its sibling Ponder, which uses dozens of point queries per ray, GS3 predicts Gaussian primitives from point cloud features to render RGB images, achieving a 9× speedup and less than 0.25× memory cost.

### [DIF-Gaussian](20639-dif-gaussian.md)
DIF-Gaussian is a feed-forward neural network method that reconstructs a 3D volume from multi-view 2D projections by predicting 3D Gaussian parameters at sampled points and decoding features via Gaussian interpolation. It builds on [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by explicitly modeling the spatial distribution of features using a learned Gaussian field, allowing for differentiable interpolation of view features into 3D space, which is then used to predict volume values.

### [Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging](20687-compact-feed-forward-3d-gaussians-via-saliency-guided-primit.md)
Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging is a post-processing pipeline that consolidates redundant per-pixel 3D Gaussians produced by feed-forward reconstruction methods into a compact, content-adaptive set. Unlike uniform discretization strategies or detection-based methods that operate during initial reconstruction, this method uses saliency-guided superpixel segmentation to group spatially coherent primitives, retaining the bulk of novel view synthesis quality at just 1/20th of the original Gaussian count. It is backbone-agnostic, attaching to any per-pixel Gaussian predictor without retraining the underlying feed-forward network.

### 3D-aware Image Synthesis via Sparse Voxel Grids
A 3D-aware image synthesis generator that predicts color and density values on a sparse voxel grid, conditioned on camera pose [S2]. It uses a mapping network with 2 layers and 64 channels, setting the channel base to 4000 (reduced from StyleGAN2's 32768) to account for higher parameter count in 3D convolutions [S2]. It implements skip connections that add an upsampled version of the output grid of the previous layer to the input of the next layer [S2]. It conditions the generator on a camera pose represented by a rotation matrix and a translation vector, yielding a 12-dimensional input vector [S2]. It outputs coefficients of spherical harmonics for color, using degree 0 (single coefficient per color channel) [S2]. It multiplies the network's density output by a factor of 30 to facilitate generating high density values for sharp surfaces [S2].

### RnD-Avatar
A 3DGS-based human avatar modeling framework that reconstructs animatable and relightable human avatars from monocular video by decomposing geometry and appearance attributes and using dynamic skinning weights for pose-variant deformation [S3]. It encodes Gaussian attributes using the Gaussian Attributes Encoder $D_G$, which consists of two sub-encoders $D_g$ and $D_a$. Both are multi-layer perceptrons (MLPs) that take the Gaussian position $x$ as input and output the corresponding geometric and appearance attributes, respectively [S3]. It articulates the human avatar by applying Linear Blend Skinning (LBS) transformations using the dynamic skinning weights $W_{\Theta_t}$ to deform the 3D Gaussians from canonical space to posed space [S3]. It optimizes the RnD-Avatar through a Physically-Based Rendering (PBR) process to optimize geometric attributes (position and normal) and appearance attributes (albedo, roughness, and visibility) [S3]. It renders photorealistic images given an environmental light by performing a PBR process on the optimized avatar [S3].

### Learned Refinement
Starts from the same feed-forward scene initialization [S4, unofficial]. It keeps the Gaussian centers fixed during all updates [S4, unofficial]. On ETH3D, learned refinement improves PSNR by 0.64 dB compared to the feed-forward baseline [S4, unofficial]. It outperforms Direct Gradient Descent (Adam) on all four metrics (PSNR, SSIM, LPIPS, DISTS) and yields stronger surface quality with fewer artifacts [S4, unofficial]. It averages equally over $N = 4, 8, 16$ input views during evaluation [S4, unofficial].

### Surfel Renderer Property Extraction
Retrieves Gaussian attributes: xyz, opacity, scale, rot, and features (SHs) [S5, unofficial]. If `compute_cov3D_python` is true, it computes pre-computed covariance: `cov3D_precomp = gaussian_model.get_covariance(self.scaling_modifier)`. Otherwise, it keeps scales and rotations separate [S5, unofficial]. If `convert_SHs_python` is true, it converts spherical harmonics to RGB: reshapes features to `(-1, 3, (gaussian_model.max_sh_degree+1)**2)`, computes view direction `dir_pp = (xyz - camera_center)`, normalizes it, evaluates SHs using `eval_sh`, and clamps result to `[0.0, 1.0]` via `torch.clamp_min(sh2rgb + 0.5, 0.0)` [S5, unofficial]. If `convert_SHs_python` is false, it keeps SHs as raw features: `shs = gaussian_model.get_features` [S5, unofficial]. Default parameters are: kernel_size 0, scaling_modifier 1, white_background False, convert_SHs_python False, compute_cov3D_python False [S5, unofficial].

### Neural Gaussians
Neural fields used to predict the anisotropic shape and view-dependent color of 3D Gaussians within the HyRF framework [S6].

### 3D Gaussian Prediction from Point Cloud Features
Predicts scene 3D Gaussian parameters from point cloud features in a point-aligned manner, allowing simultaneous optimization of multiple scenes without per-scene optimization [S7, unofficial]. It uses a cost volume module or epipolar line transformer to perform cross-view feature encoding on input features $F_1, F_2$ to produce encoded features $\hat{F}_1, \hat{F}_2$ [S7, unofficial]. It passes encoded features $\hat{F}$ through feed-forward network $f_\theta$ to predict Gaussian parameters [S7, unofficial]. The mapping is defined as $f_\theta : \hat{F}_i^{(H \times W)} \mapsto k \times \{ (\Delta \mu_j, \Sigma_j, \alpha_j, c_j) \}_{j=1}^{(H \times W)}$ where $f_\theta$ is a feed-forward network, $\hat{F}_i$ are encoded point cloud features, $k$ is the number of Gaussians per point, and parameters are mean offset $\Delta \mu$, covariance $\Sigma$, opacity $\alpha$, and SH coefficients $c$ [S7, unofficial]. The mean is computed as $\mu_j = p_i + \Delta \mu_j$ where $p_i$ is the 3D coordinate of the $j$-th point and $\Delta \mu_j$ is the offset between the point and the predicted Gaussian center $\mu_j$ [S7, unofficial]. The total number of 3D Gaussians is $k \times (H \times W) \times N$ for $N$-view input RGB-D images with shape $H \times W$ [S7, unofficial].

## Background
The concept of generalizable reconstruction using Gaussian primitives emerged as an alternative to the computationally expensive per-scene optimization of standard 3D Gaussian Splatting. Early works like GRM utilized existing multi-view generation models to train a pixel-aligned Gaussian representation for faithful 3D generation using a single feed-forward pass [S1, unofficial]. The field has since expanded to include pose-free methods, dynamic scene modeling, and specialized applications in human avatars and medical imaging.

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
[S3] Relightable and Dynamic Gaussian Avatar Reconstruction from Monocular Video, https://doi.org/10.1145/3746027.3754851, fetched 2026-11-06
[S4] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
[S5] GAP-LAB-CUHK-SZ/gaustudio, https://github.com/GAP-LAB-CUHK-SZ/gaustudio, fetched 2026-10-26 (unofficial)
[S6] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis, https://doi.org/10.52202/085713-0617, fetched 2026-10-30
[S7] Point Cloud Unsupervised Pre-training via 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2411.18667, fetched 2026-10-26 (unofficial)
