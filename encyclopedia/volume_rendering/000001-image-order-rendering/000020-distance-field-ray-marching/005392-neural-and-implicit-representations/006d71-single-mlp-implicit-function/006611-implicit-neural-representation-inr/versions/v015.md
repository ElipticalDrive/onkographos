# Implicit Neural Representation (INR)

Also called: Continuous volume representation, Hashgrid INR, Implicit Neural Representation (INR) for CT Template, MLP INR, MLP-based LAC estimation, Network Architecture for INR

## Overview
Implicit Neural Representation (INR) maps 3D spatial coordinates to a scalar value (e.g., density or signed distance) using a parameterized function, typically a Multi-Layer Perceptron (MLP) [S1, S2]. It represents continuous volumetric data as a differentiable function, often trained by sampling coordinates from a discrete voxel grid to enforce continuity [S1]. Unlike discrete volume rendering, INR provides a continuous field that can be queried at arbitrary resolution, though it requires iterative optimization to fit specific data [S1]. It builds on [Single MLP Implicit Function](21357-single-mlp-implicit-function.md) by specifying the coordinate encoding and training procedures necessary for practical reconstruction [G].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial coordinates $\mathbf{p} = (x, y, z)$, typically normalized to $[-1, 1]^3$ [S1].
*   **Output:** A scalar value $s = f(\mathbf{p})$, representing density, opacity, or signed distance [S1, S2].

**Data Structures:**
The core data structure is the MLP weight tensor $\theta = \{W_i, b_i\}_{i=0}^n$ [S2].
*   **Coordinates:** A grid of points $V \in \mathbb{R}^{\beta \times 3}$ sampled from the domain $[-1, 1]^3$ [S1].
*   **Encoded Coordinates:** The input to the MLP is the encoded version of $V$, denoted $\gamma(V)$ [S1].

**Coordinate Encoding:**
Raw coordinates are transformed to enable high-frequency learning [G]. Two primary schemes are cited:

1.  **Gaussian Random Fourier Features (GRFF):**
    Used with ReLU activations for image/volume reconstruction [S1, S2].
    $$ \gamma(\mathbf{v}) = [\cos(2\pi \kappa B \mathbf{v}), \sin(2\pi \kappa B \mathbf{v})] $$
    *   $\mathbf{v}$: Input coordinate vector $(x, y, z)$ [S1].
    *   $B$: Vector randomly sampled from $\mathcal{N}(0, I)$ [S1].
    *   $\kappa$: Bandwidth factor controlling the sharpness of the output [S1].
    *   Operations are element-wise [S1].

2.  **Hashgrid:**
    Hashgrid encoding is proposed as an alternative to Fourier features to accelerate training and rendering [S2].

**Network Architecture:**
The function $f$ is parametrized by an MLP [S2]:
$$ f(\mathbf{p}) = W_n \circ f_{n-1} \circ \dots \circ f_0(\mathbf{p}) + b_n $$
where each layer computes:
$$ f_i(\mathbf{p}_i) = \phi(W_i \mathbf{p}_i + b_i) $$
*   **Layers:** Common configuration is 4 fully connected layers [S1].
*   **Activation $\phi$:**
    *   **ReLU:** Used with GRFF or Hashgrid for image/volume reconstruction [S1, S2].
    *   **Sine ($\phi = \sin$):** Used for surface reconstruction from oriented point clouds [S2].

**Training Procedure:**
1.  **Coordinate Sampling:** Generate a grid of $(x, y, z)$ coordinates from the voxel representation $V \in \mathbb{R}^{\beta \times 3}$ with boundaries $[-1, 1]^3$ [S1].
2.  **Perturbation:** Randomly perturb coordinates within their respective voxels to force the INR to learn a continuous representation [S1].
3.  **Optimization:** Minimize loss $\mathcal{L}(\theta)$ between network output and target measurements (e.g., sinogram values or SDF constraints) [S1, S2].

**Parameters:**
*   **Voxel grid resolution $\beta$:** Spatial resolution of the sampled grid during optimization. Set to $\beta = 80$ in experiments, resulting in $80^3$ sampled coordinates [S1].
*   **Bandwidth $\kappa$:** Controls the frequency content fitting [S1].

**Edge Cases and Pitfalls:**
*   **Bandwidth $\kappa$:** If $\kappa$ is too low, the INR cannot fit high-frequency content. If $\kappa$ is too high, it fits spurious features in the measured sinogram, resulting in poor reconstruction quality [S1].

## Subtopics

### [VC-INR Meta-Training](19798-vc-inr-meta-training.md)
Pre-training phase for Variational Compression of Implicit Neural Representations (VC-INR). Learns shared network parameterization and latent modulation initialization for rapid adaptation to new data instances with minimal storage overhead. Chosen when rapid adaptation to new instances is required.

### [WIRE (Wavelet Implicit Neural Representations)](20126-wire-wavelet-implicit-neural-representations.md)
Uses a continuous complex Gabor wavelet as the activation nonlinearity. Achieves high accuracy, fast training, and robustness to noise via space-frequency compactness. Chosen when high-frequency fitting and noise robustness are prioritized over standard MLPs.

### [SPW (Semantic Priors in Weights)](20854-spw-semantic-priors-in-weights.md)
Reparameterization method encoding semantic priors into INR weights using a pre-trained Semantic Neural Network (SNN) and Weight Generation Network (WGN). Enhances representational capacity without increasing inference cost. Chosen when semantic context needs to be injected into the implicit function.

### Inline Alignment / Pose Optimization
A technique where the full 3D orientation of the volume corresponding to each tilt image is directly optimized during INR training to correct for tilt axis errors and misalignment [S3, unofficial]. It solves the problem of reconstruction degradation, specifically streaking and high-frequency artifacts, caused by rotational misalignment in tomography [S3, unofficial]. Large degrees of misalignment increase the number of training epochs required to converge [S3, unofficial]. Coarse preprocessing is recommended to speed up convergence [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Training requires iterative optimization and network queries for every sample [S2]. Hashgrid encoding reduces training and rendering times compared to Fourier features [S2].
*   **Memory Complexity:** Memory usage is determined by the MLP weights [S2].
*   **Measured Performance:** INR with pose optimization achieves an average SSIM of 0.974 in electron tomography, maintaining high quality even with significant rotational misalignment, whereas uncorrected reconstruction degrades considerably [S3, unofficial].
*   **Strengths:** Continuous representation allows arbitrary resolution; robust to misalignment when pose optimization is included; high-frequency detail recovery [S1][S3, unofficial].
*   **Limitations:** Slow training times; sensitive to bandwidth parameter $\kappa$ [S1, S2]; requires careful initialization for pose optimization [S3, unofficial].
*   **When to use:** When continuous representation, high-frequency detail, or robustness to misalignment is critical, and computational time for training is available [S1][S3, unofficial].
*   **When not to use:** When real-time inference is required without pre-training, or when discrete voxel storage is sufficient and faster reconstruction is needed [S2].

## Background
Implicit Neural Representations originated as a method to represent continuous signals using neural networks [S1, S2]. The application to CT reconstruction from limited views with parametric motion fields is detailed in [S1]. Hashgrids for acceleration were proposed in subsequent works [S2]. INRs have been applied to dynamic CT reconstruction, electron tomography, and surface reconstruction [S1, S2][S3, unofficial].

## Sources
[S1] Dynamic CT Reconstruction from Limited Views with Implicit Neural Representations and Parametric Motion Fields, https://doi.org/10.1109/iccv48922.2021.00226, fetched 2026-10-26
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S3] Missing Wedge Inpainting and Joint Alignment in Electron Tomography through Implicit Neural Representations, https://arxiv.org/abs/2512.08113, fetched 2026-10-27 (unofficial)
