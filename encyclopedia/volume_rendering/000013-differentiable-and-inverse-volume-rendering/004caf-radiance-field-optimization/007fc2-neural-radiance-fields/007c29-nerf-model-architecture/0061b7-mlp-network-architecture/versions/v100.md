# MLP Network Architecture

## Overview
This family defines the neural network architectures used to map 3D spatial coordinates and viewing directions to volume density and view-dependent radiance (color) in differentiable volume rendering [G]. It solves the problem of representing continuous, high-frequency scene appearance and geometry as a differentiable function that can be optimized via gradient descent [G]. What sets this family apart from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) is the reliance on fully-connected multilayer perceptrons (MLPs) as the primary function approximator, often combined with explicit positional encoding, whereas siblings may use sparse grids, hash tables, or tensor decompositions as the primary representation [G].

## Shared principles
The canonical architecture consists of a dual-branch Multi-Layer Perceptron (MLP) and a hierarchical positional encoding scheme [G].

**Positional Encoding**
Input coordinates $\mathbf{x} \in \mathbb{R}^3$ and viewing directions $\mathbf{d} \in \mathbb{R}^3$ are mapped to higher dimensions using hierarchical positional encoding $\gamma$ [G]. The encoding is defined as:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^L \pi p), \cos(2^L \pi p)) $$
where $L$ is the maximum frequency [G]. For position, $L_x = 10$ yields 63 features ($3 \times (2^{10+1}-1)$) [G]. For direction, $L_d = 4$ yields 27 features ($3 \times (2^{4+1}-1)$) [G].

**Network Layout**
The MLP is split into two branches:
1.  **Density Branch:** Takes the 63-dimensional positional encoding as input [G]. It consists of four fully connected (FC) layers with 192 hidden units each, followed by ReLU activations, and a final FC layer outputting a single scalar for volume density $\sigma$ [G].
    *   FC 63→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→1 ($\sigma$)
2.  **Color Branch:** Takes the 63-dimensional positional encoding and passes it through an initial FC layer with 128 hidden units to produce a latent feature vector [G]. This vector is concatenated with the 27-dimensional directional encoding [G]. The combined 155-dimensional vector is processed by two FC layers with 64 hidden units and ReLU activations, followed by a final FC layer outputting 3 values for RGB color [G].
    *   FC 63→128 (Latent Feature)
    *   Concat(Latent Feature, Direction Encoding) → 155 dims [G]
    *   FC 155→64+ReLU
    *   FC 64→3 (RGB)

**Ray Parameterization**
Rays are parameterized as $r(\lambda) = o_{world} + \lambda d_{world}$ [S1]. Camera-space direction is computed as $d_{cam} = (\frac{i - c_x}{f_x}, \frac{j - c_y}{f_y}, 1)$, which is transformed to world space via $d_{world} = R d_{cam}$, with origin $o_{world} = t$ [S1]. Position samples are generated as $x = o_{world} + \lambda_k d_{world}$ for $k=1,...,N$ [S1]. The direction is normalized as $d = \frac{d_{world}}{\|d_{world}\|}$ [S1].

**Sampling**
The standard configuration uses $N_{samples} = 128$ stratified samples per ray [S1]. Sampling occurs within the near/far planes $[0, 1]$ in normalized device coordinates (NDC) [S1].

## Subtopics

### [Mip-NeRF 360 MLP Architecture](14098-mip-nerf-360-mlp-architecture.md)
Uses integrated positional encoding to handle aliasing and supports specular tinting.

### [Lightning-NeRF Model Configuration](18065-lightning-nerf-model-configuration.md)
Uses sparse hash grids for density and lightweight MLPs for color.

### [Mip-NeRF Network Architecture](18138-mip-nerf-network-architecture.md)
Compact MLP with reduced hidden dimensions for efficiency.

### [NeRF Network Architecture](21661-nerf-network-architecture.md)
Uses ResNet-based feature aggregation or hash-grid encoders.

### Intrinsic Neural Fields Network Architecture
**Definition:** A neural network architecture for learning functions on a 2-manifold, using an eigenfunction embedding for intrinsic coordinates and sine/cosine positional encoding for view directions [S1].
**Parameters:** $\gamma_{Intr}$ is the eigenfunction embedding for intrinsic coordinates $p$; $\gamma_{FF}$ is the sine/cosine positional encoding from NeRF [29] for the unit ray direction $d$ [S1].
**Layout:** The input consists of a point $p$ on the 2-manifold and a unit ray direction $d$ [S1]. The embeddings $\gamma_{Intr}(p)$ and $\gamma_{FF}(d)$ are concatenated (denoted by $+$) and passed to the network [S1].
**Usage:** This architecture is used in all experiments except those in Section 5.4 of the source [S1].

### Nerflets Model Architecture
**Steps:** Coarse-to-fine sampling is performed as in NeRF, but both coarse and fine samples are drawn from a single MLP rather than two distinct networks [S2].
**Layout:** Each nerflet uses an MLP with 4 hidden layers and 32 hidden dimensions per layer [S2]. The shortcut connection from the original NeRF architecture is removed [S2]. The background neural field uses NeRF++ style encoding, with its MLP $f_{far}$ having 6 hidden layers and 128 hidden dimensions [S2].

### H-NeRF Architecture
**Definition:** The specific network architecture and training hyperparameters used for all H-NeRF experiments, consisting of two MLPs for the radiance field and deformation field [S3, unofficial].
**Parameters:** Number of coarse-level ray samples is 256; number of fine-level ray samples is 256; positional encoding dimension for $F_\omega$ is 8; positional encoding dimension for $\Delta H_\omega$ is 1 [S3, unofficial].
**Layout:** Module $F_\omega$ (radiance field) consists of 8 MLP layers with 256 dimensions per layer, a skip connection to the middle layer, and Swish activation [S3, unofficial]. Module $\Delta H_\omega$ (deformation field) consists of 6 MLP layers with 128 dimensions per layer, a skip connection to the middle layer, and Swish activation [S3, unofficial].

### HelixSurf Network Architecture
**Definition:** HelixSurf uses two MLPs to encode the implicit signed distance field (SDF-MLP) and implicit radiance field (RF-MLP), respectively [S4].
**Formula:** Positional encoding $\gamma(x)$ applied to input spatial position $x$: $\gamma(x) = (\sin(2^0 \pi x), \cos(2^0 \pi x), \dots, \sin(2^{L-1} \pi x), \cos(2^{L-1} \pi x))$ [S4]. Frequencies $L$ is set to 6 [S4].
**Parameters:** SDF-MLP uses Softplus activation function defined as $\text{Softplus}(x) = \beta_1 \times \log(1 + \exp(\beta \times x))$, where $\beta = 100$ [S4]. Spherical encoding $Sh(\cdot)$ is applied to input view direction $v$ [S4]. Degrees of spherical encoding are set to 4 [S4].
**Layout:** Input is position $x$ (3D vector) and view direction $v$ [S4]. Output is SDF and color $c$. Surface normal $n = \nabla f(x)$ [S4].

### MLP Architecture for Context & Quantization
**Definition:** Neural network architecture for quantization and context modeling in HAC++, combining specific MLPs and varying input channels [S5].
**Layout:** MLPq and MLPc are combined into a single 3-layer MLP with ReLU activation [S5]. MLPa consists of multiple MLPs with varying input channels to accommodate different number of input chunks across different intra steps [S5]. Synthetic-NeRF uses a lightweight version of MLPa [S5].

## Background
The dual-branch MLP architecture with positional encoding was introduced in the original NeRF paper [G]. It has become the standard baseline for neural radiance fields [G]. Variants like Mip-NeRF 360 [14098-mip-nerf-360-mlp-architecture.md] and Lightning-NeRF [18065-lightning-nerf-model-configuration.md] have adapted this core structure to address specific challenges such as aliasing and training speed [G]. The architecture is widely used in both synthetic and real-world scene reconstruction [G].

## Sources
[S1] Intrinsic Neural Fields: Learning Functions on Manifolds, https://doi.org/10.1007/978-3-031-20086-1_36, fetched 2026-10-26
[S2] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S3] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
[S4] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S5] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
