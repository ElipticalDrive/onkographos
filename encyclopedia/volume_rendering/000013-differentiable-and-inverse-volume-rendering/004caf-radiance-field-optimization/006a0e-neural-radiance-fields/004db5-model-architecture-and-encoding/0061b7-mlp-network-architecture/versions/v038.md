# MLP Network Architecture
Also called: Radiance Field MLPs, NeRF-style MLPs

## Overview
This family defines the Multi-Layer Perceptron (MLP) architectures used to predict volume density and view-dependent radiance for differentiable volume rendering [G]. It solves the problem of mapping low-dimensional spatial and directional inputs to high-dimensional appearance properties, addressing the spectral bias of deep learning models through hierarchical positional encoding [G]. What sets this family apart from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) is the specific reliance on fully-connected networks with skip connections and specific activation functions (ReLU, Sigmoid, Softplus) to model the implicit radiance field, as opposed to sparse voxel grids, hash tables, or tensor decompositions [G].

## Shared principles
Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [G].

## Subtopics

### [Mip-NeRF 360 MLP Architecture](14098-mip-nerf-360-mlp-architecture.md)
Integrates positional encoding over 3D Gaussian distributions (means and covariances) rather than single points to account for spatial aliasing. Supports optional integrated directional encoding (IDE) for view or reflection directions, enabling advanced material properties such as specular tinting and roughness prediction.

### [Lightning-NeRF Model Configuration](18065-lightning-nerf-model-configuration.md)
Integrates a hash-based density grid for spatial acceleration and specific initialization strategies derived from point clouds, while maintaining a compact MLP structure for view-dependent color prediction. Optimized for efficient training in autonomous driving scenarios.

### [Mip-NeRF Network Architecture](18138-mip-nerf-network-architecture.md)
A smaller, more computationally efficient alternative to the original NeRF architecture. Distinguished by its specific layer dimensions (256 hidden units) and the integration of viewing direction encoding into the final layers prior to RGB output.

### Intrinsic Neural Fields Network Architecture
- **Definition:** A neural network architecture for learning functions on a 2-manifold, using an eigenfunction embedding for intrinsic coordinates and sine/cosine positional encoding for view directions [S1].
- **Parameters:** $\gamma_{Intr}$: The proposed eigenfunction embedding used for intrinsic coordinates $p$ [S1]. $\gamma_{FF}$: Sine/cosine positional encoding from NeRF [29], used for the unit ray direction $d$ [S1].
- **Layout:** Input: Point $p$ on the 2-manifold, unit ray direction $d$. Embeddings: $\gamma_{Intr}(p)$ (eigenfunction embedding), $\gamma_{FF}(d)$ (sine/cosine positional encoding from [29]). Operation: Concatenation of $\gamma_{Intr}(p)$ and $\gamma_{FF}(d)$ denoted by $+$ [S1].
- **Usage:** This first architecture is used in all experiments except those in Section 5.4 [S1]. A second architecture (described in Fig. 9) is used in the experiments of Section 5.4 [S1].

### Nerflets Model Architecture
- **Steps:** Coarse-to-fine sampling is performed as in NeRF, but both coarse and fine samples are drawn from a single MLP rather than two distinct networks [S2].
- **Layout:** Each nerflet uses an MLP with 4 hidden layers and 32 hidden dimensions per layer. The shortcut connection from the original NeRF architecture is removed [S2]. The background neural field uses NeRF++ style encoding [S2]. Its MLP $f_{far}$ has 6 hidden layers and 128 hidden dimensions [S2].

### NeRF Network Architecture
- **Definition:** A fully-connected ResNet architecture used to predict volume density and color from spatial coordinates and encoded features [S3].
- **Steps:** Aggregate features across source views after block 3 using an average-pooling operation to enable arbitrary number of views as input [S3].
- **Parameters:** Architecture consists of 5 ResNet blocks with width 512 [S3].
- **Layout:** Each linear layer in the ResNet blocks is followed by a ReLU activation [S3].

### H-NeRF Architecture
- **Definition:** The specific network architecture and training hyperparameters used for all H-NeRF experiments, consisting of two MLPs for the radiance field and deformation field [S4, unofficial].
- **Parameters:** Number of coarse-level ray samples is 256 [S4, unofficial]. Number of fine-level ray samples is 256 [S4, unofficial]. Positional encoding dimension for $F_\omega$ is 8 [S4, unofficial]. Positional encoding dimension for $\Delta H_\omega$ is 1 [S4, unofficial].
- **Layout:** Module $F_\omega$ (radiance field): 8 MLP layers, 256 dimensions per layer, skip connection to the middle layer, Swish activation [S4, unofficial]. Module $\Delta H_\omega$ (deformation field): 6 MLP layers, 128 dimensions per layer, skip connection to the middle layer, Swish activation [S4, unofficial].

### HelixSurf Network Architecture
- **Definition:** HelixSurf uses two MLPs to encode the implicit signed distance field (SDF-MLP) and implicit radiance field (RF-MLP), respectively [S5].
- **Formula:** Positional encoding $\gamma(\mathbf{x})$ applied to input spatial position $\mathbf{x}$: $\gamma(\mathbf{x}) = (\sin(2^0 \pi x), \cos(2^0 \pi x), \dots, \sin(2^{L-1} \pi x), \cos(2^{L-1} \pi x))$. Frequencies $L$ is set to 6 [S5].
- **Parameters:** SDF-MLP uses Softplus activation function defined as $\text{Softplus}(x) = \beta_1 \times \log(1 + \exp(\beta \times x))$, where $\beta = 100$ [S5]. Spherical encoding $Sh(\cdot)$ applied to input view direction $v$. Degrees of spherical encoding are set to 4 [S5].
- **Layout:** Input: position $\mathbf{x}$ (3D vector), view direction $\mathbf{v}$. Output: SDF and color $\mathbf{c}$. Surface normal $\mathbf{n} = \nabla f(\mathbf{x})$ [S5].

### MLP Architecture for Context & Quantization
- **Definition:** Neural network architecture for quantization and context modeling in HAC++, combining specific MLPs and varying input channels [S6].
- **Layout:** MLPq and MLPc combined into a single 3-layer MLP with ReLU activation. MLPa consists of multiple MLPs with varying input channels to accommodate different number of input chunks across different intra steps [S6]. Synthetic-NeRF uses a lightweight version of MLPa [S6].

## Background
The MLP architecture for radiance fields was introduced by Mildenhall et al. in the original NeRF paper (2020) [G]. It established the standard dual-branch structure (density and color) with hierarchical positional encoding to overcome the spectral bias of standard neural networks [G]. Subsequent variations, such as Mip-NeRF (2021) and Mip-NeRF 360 (2022), adapted the architecture to handle multi-scale representations and integrated positional encoding [G]. Other works like pixelNeRF (2021) adapted the MLP to accept multi-view images as input using ResNet blocks [S3], while H-NeRF (2021) extended it for dynamic human reconstruction with separate deformation fields [S4, unofficial]. The architecture remains a foundational component in many NeRF variants, often modified to integrate with other representations like hash grids (Lightning-NeRF) or Gaussian splats (Mip-NeRF 360) [G].

## Sources
[S1] Intrinsic Neural Fields: Learning Functions on Manifolds, https://doi.org/10.1007/978-3-031-20086-1_36, fetched 2026-10-26
[S2] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S3] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S4] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
[S5] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S6] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
