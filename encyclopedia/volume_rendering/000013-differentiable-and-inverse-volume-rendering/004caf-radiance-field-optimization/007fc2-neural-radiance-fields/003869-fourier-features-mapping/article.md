# Fourier Features Mapping

Also called: FFM, Fourier Features, RFF Encoding, Random Fourier Features (RFF) Encoding

## Overview
Fourier Features Mapping (FFM) is a preprocessing technique that transforms low-dimensional input coordinates into a higher-dimensional space using sinusoidal functions to overcome the spectral bias of vanilla Multi-Layer Perceptrons (MLPs) [S1][S5, unofficial]. It enables the network to learn high-frequency details early and fast by transforming the effective Neural Tangent Kernel (NTK) into a stationary kernel with a tunable bandwidth [S3, unofficial][S5, unofficial]. Unlike coordinate-based geometric approaches, FFM decouples the neural architecture from the spatial representation, allowing flexible integration into implicit neural representations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A $d$-dimensional coordinate vector $\mathbf{v} \in \mathbb{R}^d$ (e.g., 3D spatial or 5D spatial-angular coordinates) [S5, unofficial].
*   **Output:** A $2m$-dimensional feature vector $\gamma(\mathbf{v}) \in \mathbb{R}^{2m}$, where $m$ is the number of sinusoid pairs [S5, unofficial].

**Data Structures:**
*   **Random Matrix $B$:** A matrix of shape $m \times d$ containing random frequency vectors. The elements are drawn from a Gaussian distribution $\mathcal{N}(0, \sigma^2)$ [S5, unofficial].
*   **Phase Offsets $\mathbf{b}$:** A vector of $m$ random phase shifts, where each $b_i \in [0, 2\pi)$ [S4].
*   **Amplitude Scalars $\mathbf{a}$:** A vector of $m$ amplitude scalars, typically set to $\sqrt{1/m}$ or $1$ depending on the normalization convention [S2][S4].

**Numbered Steps:**
1.  **Initialize Random Matrix:** Sample a matrix $B \in \mathbb{R}^{m \times d}$ from a Gaussian distribution $\mathcal{N}(0, \sigma^2)$ [S5, unofficial].
2.  **Sample Phases (Optional):** If using the phase-offset formulation, sample $b_i \in [0, 2\pi)$ for $i=1 \dots m$ [S4].
3.  **Compute Linear Transform:** For input $\mathbf{v}$, compute the matrix-vector product $\mathbf{B}\mathbf{v}$ (or $\mathbf{w}_i^T \mathbf{x}$) [S5, unofficial].
4.  **Apply Sinusoids:** Compute the cosine and sine of $2\pi$ times the linear transform (plus phase $b_i$ if applicable) [S5, unofficial][S4].
5.  **Scale:** Multiply by the amplitude scalar $a_j$ (e.g., $\sqrt{1/m}$) [S5, unofficial][S4].
6.  **Concatenate:** Concatenate the resulting cosine and sine components to form the final feature vector $\gamma(\mathbf{v})$ [S5, unofficial].

**Formulas:**
The mapping projects the input coordinates onto the surface of a hypersphere using sinusoids [S5, unofficial]. The basic form is [S5, unofficial]:

$$
\gamma(\mathbf{v}) = \begin{bmatrix} a_1 \cos(2\pi \mathbf{b}_1^T \mathbf{v}) \\ a_1 \sin(2\pi \mathbf{b}_1^T \mathbf{v}) \\ \vdots \\ a_m \cos(2\pi \mathbf{b}_m^T \mathbf{v}) \\ a_m \sin(2\pi \mathbf{b}_m^T \mathbf{v}) \end{bmatrix}
$$

Where $\mathbf{b}_j$ is the $j$-th frequency vector sampled from the distribution, and $a_j$ is the amplitude scalar [S5, unofficial].

Alternatively, using the phase-offset formulation [S4]:

$$
\phi(\mathbf{x}) := \sqrt{\frac{1}{m}} [\cos(\mathbf{w}_1^T \mathbf{x} + b_1), \dots, \cos(\mathbf{w}_m^T \mathbf{x} + b_m)]
$$

Where $\mathbf{w}_i$ components are drawn from a univariate normal distribution and $b_i \in [0, 2\pi)$ [S4].

The asymptotic behavior of the kernel induced by this mapping is given by Bochner's theorem [S4]:

$$
\lim_{m \to \infty} \phi(\mathbf{x})\phi(\mathbf{x}_0)^T = \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}_0\|^2}{2\alpha^2}\right)
$$

Where $\alpha$ is the reciprocal of the standard deviation of frequencies in $\phi(\mathbf{x})$ [S4].

**Parameters:**
*   **$\sigma$ (Variance):** The standard deviation of the Gaussian distribution used to sample the random matrix $B$. It is identified as the most important hyperparameter in the mapping [S5, unofficial].
*   **$\alpha$ (Bandwidth/Smoothing):** The reciprocal of the standard deviation of the frequencies. It controls the reconstruction bandwidth [S4]. Note: $\sigma$ and $\alpha$ are inversely related; a small $\sigma$ (high frequency spread) corresponds to a small $\alpha$ (low smoothing) [S4].
*   **$m$ (Dimensionality):** The number of sinusoid pairs. The output dimension is $2m$ [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Spectral Bias:** Without FFM, the eigenvalues of the NTK for standard MLPs with ReLU activations decrease rapidly, causing high-frequency components to be learned very slowly, resulting in no sharp edges [S5, unofficial].
*   **Bandwidth Selection:** The choice of $\sigma$ (or $\alpha$) is critical [S4]. A small $\alpha$ (high frequency) causes high output variance, resulting in noisy artifacts and spiky (under-smoothed) estimates [S4]. A large $\alpha$ introduces high bias, leading to over-smoothed predictions and loss of high-frequency details [S4].
*   **Grid Search:** Finding the optimal bandwidth often requires a time-consuming grid-search scheme, leading to inefficient training overload [S4].
*   **Isotropy Limitation:** Standard FFM uses a single global bandwidth, which treats all input dimensions equally [S4]. This fails to handle signals with heterogeneous frequency characteristics across dimensions (e.g., high spatial variation but low angular variation), leading to imbalanced regression [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fourier_feature_mapping(v, m, sigma):
    """
    Transforms input coordinates v into Fourier features.
    
    Args:
        v: Input coordinate vector of shape (d,)
        m: Number of sinusoid pairs
        sigma: Standard deviation of the Gaussian distribution for sampling B
        
    Returns:
        gamma_v: Transformed feature vector of shape (2*m,)
    """
    d = v.shape[0]
    
    # Step 1: Initialize Random Matrix B
    # Sample from N(0, sigma^2)
    B = np.random.normal(0, sigma, size=(m, d))
    
    # Step 3: Compute Linear Transform
    # Compute 2 * pi * B @ v
    # Shape: (m,)
    dot_products = 2 * np.pi * (B @ v)
    
    # Step 4 & 5: Apply Sinusoids and Scale
    # Amplitude scaling factor
    a = np.sqrt(1.0 / m)
    
    cos_features = a * np.cos(dot_products)
    sin_features = a * np.sin(dot_products)
    
    # Step 6: Concatenate
    gamma_v = np.concatenate([cos_features, sin_features])
    
    return gamma_v
```

## Subtopics

### [Anisotropic Random Fourier Features Mapping](14318-anisotropic-random-fourier-features-mapping.md)
Anisotropic Random Fourier Features Mapping (AFFM) is a feature encoding scheme that employs multiple bandwidths—one per input dimension—to model the heterogeneous frequency characteristics of multidimensional signals, such as plenoptic functions in image-based rendering. Unlike isotropic methods that treat all coordinates equally and suffer from imbalanced regression or loss of high-frequency details, AFFM allows independent smoothing control for each dimension, enabling the simultaneous capture of high-frequency spatial textures and low-frequency angular variations.

### BACON
An architecture that addresses the confinement to single-scale signal representation for coordinate-based networks by proposing the creation of an analytical Fourier spectrum [S6]. It enables controlled behavior at unsupervised points and allows for design driven by the signal's spectral characteristics, supporting multiscale signal representation without needing supervision at every scale [S6]. The cut-off of the Fourier spectrum introduces artifacts, particularly the ringing effect observed in images and noise on surfaces, due to inherent constraints of band-limiting [S6].

## Operating characteristics
*   **Time Complexity:** The mapping itself is $O(m \cdot d)$ per sample, which is negligible compared to the MLP evaluation [G]. However, selecting the optimal bandwidth $\sigma$ via grid search can be computationally expensive [S4].
*   **Memory Complexity:** The random matrix $B$ requires $O(m \cdot d)$ memory [G]. This is typically small compared to the MLP weights [G].
*   **Performance:** Enables MLPs to learn high-frequency details "early and fast," avoiding training times that could otherwise take months on standard hardware [S5, unofficial].
*   **Strengths:** Decouples neural network design from geometric structures (like VDB trees), allowing flexibility in feature mapping choices [S1]. Makes the NTK stationary, improving convergence [S3, unofficial][S5, unofficial].
*   **Limitations:** Suffers from spectral bias if not used. Requires careful tuning of the bandwidth parameter [S4]. Isotropic versions fail on signals with imbalanced dimensional characteristics [S4].

## Background
*   **Origin:** Introduced by Tancik et al. (2020) for implicit neural representations [S1][S5, unofficial].
*   **History:** Based on the random Fourier feature mapping originally proposed by Rahimi & Recht (2007) [S5, unofficial].
*   **Development:** Initially proposed to overcome the spectral bias of vanilla MLPs, which fail to capture high-frequency details even with deep and wide networks [S1]. It was shown that passing inputs through FFM transforms the effective NTK into a stationary kernel [S3, unofficial][S5, unofficial].
*   **Usage:** Applied in Neural Fields / Implicit Neural Representations to condition MLPs on spatial coordinates. Used for image superresolution, denoising, inpainting, video generation, and 3D content rendering [S5, unofficial]. Also used in frameworks like NeuralVDB to decouple network design from VDB tree structure [S1].

## Sources
[S1] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
[S2] Intrinsic Neural Fields: Learning Functions on Manifolds, https://doi.org/10.1007/978-3-031-20086-1_36, fetched 2026-10-26
[S3] Generalizing Neural Radiance Fields - BAIR Commons, https://bcommons.berkeley.edu/generalizing-neural-radiance-fields, fetched 2026-10-28 (unofficial)
[S4] Anisotropic Fourier Features for Neural Image-Based Rendering and Relighting, https://ojs.aaai.org/index.php/AAAI/article/download/20223/19982, fetched 2026-10-29
[S5] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
[S6] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
