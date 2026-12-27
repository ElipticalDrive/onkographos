# Anisotropic Neural Representation Learning

Also called: Anisotropic NeRF, SH-guided anisotropic features

## Overview
Anisotropic Neural Representation Learning is a method that models volumetric density and latent features as view-dependent functions using spherical harmonics (SH) to eliminate directional ambiguity in neural rendering, replacing the isotropic point-sampled features of standard NeRF [S1]. Unlike Mip-NeRF which samples cones to approximate pre-filtered representations, this method modifies the MLP to predict view-dependent SH coefficients directly, avoiding the need for shape-based sampling parameterization [S1]. It is designed to be a plug-and-play sub-model that can replace the first MLP in various NeRF-based frameworks to alleviate ambiguity and improve rendering quality [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, and ray bounds $t_n, t_f$ [G].
*   **Outputs:** View-dependent density $\sigma(\mathbf{x}, \mathbf{d})$, view-dependent color/radiance $\mathbf{c}(\mathbf{x}, \mathbf{d})$, and rendered pixel color $C(\mathbf{r})$ [S1].

**Data Structures:**
The core data structure is the set of learnable spherical harmonic coefficients predicted by the neural network [S1].
1.  **SH Coefficients:** The density network outputs a vector of coefficients $\mathbf{k}_\sigma$ for density and $\mathbf{k}_c$ for color [S1]. These coefficients define the amplitude of specific SH basis functions [S1].
2.  **Spherical Harmonic Basis:** The basis functions $Y_l^m(\mathbf{d})$ are evaluated at the query direction $\mathbf{d}$ [S1]. The degree $L$ determines the resolution of the anisotropy [G].

**Numbered Steps:**
1.  **Position Encoding:** Encode the 3D position $\mathbf{x}$ using positional encoding $\gamma(\mathbf{x})$ [G].
2.  **SH Coefficient Prediction:** Pass $\gamma(\mathbf{x})$ through the modified density network (MLP). Instead of outputting scalar density and latent features directly, the MLP outputs the coefficients $\mathbf{k}_\sigma$ and $\mathbf{k}_c$ for the spherical harmonics [S1].
3.  **Directional Evaluation:** Evaluate the spherical harmonics at the query viewing direction $\mathbf{d}$ using the basis functions $Y(\mathbf{d})$. Compute the view-dependent density and color by taking the dot product of the coefficients and the basis values:
    $$
    \sigma(\mathbf{x}, \mathbf{d}) = \mathbf{k}_\sigma \cdot Y(\mathbf{d})
    $$
    $$
    \mathbf{c}(\mathbf{x}, \mathbf{d}) = \mathbf{k}_c \cdot Y(\mathbf{d})
    $$
    This step captures anisotropy by making the features explicitly dependent on the viewing angle [S1].
4.  **Regularization (Decomposition):** To prevent over-fitting and shape-radiance ambiguity, decompose the anisotropic elements from the predicted density and latent features [S1]. Apply a point-wise operation to penalize the energy of the anisotropic components in the geometry representation [S1]. This is crucial because training with only color reconstruction loss causes strong anisotropy [S1].
5.  **Volume Rendering:** Sample points $\mathbf{x}_i$ along the ray within bounds $t_n$ and $t_f$ [S1]. Compute the discrete Riemann sum approximation of the volume rendering integral [S1]:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} \mathbf{c}_i T_i (1 - \exp(-\sigma_i \delta_i))
    $$
    where $\delta_i = t_{i+1} - t_i$, $\sigma_i = \sigma(\mathbf{x}_i, \mathbf{d})$, $\mathbf{c}_i = \mathbf{c}(\mathbf{x}_i, \mathbf{d})$, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ represents occlusion [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spherical_harmonics_basis(d, degree):
    """
    Computes spherical harmonic basis values for direction d up to given degree.
    Returns a 1D array of basis values.
    """
    d = d / np.linalg.norm(d)
    x, y, z = d
    basis = []
    # Degree 0
    basis.append(0.5 * np.sqrt(1.0 / np.pi))
    if degree >= 1:
        # Degree 1
        basis.append(-0.5 * np.sqrt(3.0 / np.pi) * y)
        basis.append( 0.5 * np.sqrt(3.0 / np.pi) * z)
        basis.append(-0.5 * np.sqrt(3.0 / np.pi) * x)
    # Higher degrees omitted for brevity; standard analytical formulas apply [G]
    return np.array(basis)

def anisotropic_neural_representation(x, d, sh_degree, density_mlp, color_mlp):
    """
    Predicts view-dependent density and color using SH-guided anisotropic features.
    """
    # 1. Encode position
    x_enc = np.concatenate([x, np.sin(2**np.arange(10) * np.pi * x), np.cos(2**np.arange(10) * np.pi * x)])
    
    # 2. Predict SH coefficients
    k_sigma = density_mlp(x_enc)
    k_color = color_mlp(x_enc)
    
    # 3. Evaluate SH at viewing direction d
    Y_d = spherical_harmonics_basis(d, sh_degree)
    
    # 4. Compute view-dependent density and color
    sigma = np.dot(k_sigma, Y_d)
    c = np.dot(k_color, Y_d)
    
    # 5. Regularization (simplified point-wise penalty on anisotropy)
    # In practice, this involves decomposing isotropic and anisotropic parts
    # and penalizing the anisotropic energy.
    anisotropy_penalty = np.sum(k_sigma**2) + np.sum(k_color**2)
    
    return sigma, c, anisotropy_penalty

def render_ray(origin, direction, t_n, t_f, num_samples, sh_degree, density_mlp, color_mlp):
    """
    Renders a single ray using the anisotropic representation.
    """
    # Sample points along the ray: generate num_samples+1 boundaries for num_samples intervals
    t_vals = np.linspace(t_n, t_f, num_samples + 1)
    deltas = t_vals[1:] - t_vals[:-1]
    
    sigma_sum = 0.0
    C = np.zeros(3)
    T = 1.0
    
    for i in range(num_samples):
        x = origin + t_vals[i] * direction
        d = direction
        
        sigma, c, _ = anisotropic_neural_representation(x, d, sh_degree, density_mlp, color_mlp)
        
        # Ensure non-negative density to prevent numerical instability
        sigma = np.maximum(sigma, 1e-4)
        
        alpha = 1.0 - np.exp(-sigma * deltas[i])
        
        C += T * alpha * c
        T *= (1.0 - alpha)
        sigma_sum += sigma * deltas[i]
        
        if T < 1e-4:
            break
            
    return C
```

**Parameters:**
*   $N$: The number of samples on the ray within near and far bounds ($t_n$ and $t_f$) [S1].
*   $L$ (or $l_{max}$): The degree of the spherical harmonics, controlling the complexity of the anisotropy. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Shape-Radiance Ambiguity:** Training with only color reconstruction loss causes strong anisotropy and shape-radiance ambiguity [S1]. This is handled by decomposing anisotropic elements and applying point-wise regularization [S1].
*   **Directional Ambiguity:** Standard NeRF ignores direction information in point intervals, resulting in ambiguous features [S1]. The SH-based approach explicitly models this dependency [S1].
*   **Negative Density:** SH basis functions can yield negative dot products; clamping $\sigma$ to a small positive value is required before computing $\alpha$ and $T$ to prevent numerical overflow or invalid opacity [G].
*   **Boundary Sampling:** Using `linspace` with `num_samples` points without an extra boundary causes the final interval length to be zero or mismatched; generating `num_samples + 1` boundaries ensures correct $\delta_i$ calculation [G].

## Operating characteristics
*   **Time Complexity:** The evaluation of SH basis functions adds a constant overhead per sample compared to standard NeRF, depending on the SH degree [G]. The MLP forward pass remains the dominant cost [G].
*   **Memory Complexity:** The memory footprint increases by the size of the SH coefficient vectors ($\mathbf{k}_\sigma, \mathbf{k}_c$) compared to standard scalar density and latent feature outputs [G]. The size depends on the SH degree [G].
*   **Strengths:** Eliminates directional ambiguity, improves reconstruction quality, and is flexible enough to be plugged into various NeRF frameworks [S1]. It avoids the computational cost of geometric priors or warp-based losses used in other regularization methods [S1].
*   **Limitations:** Requires careful regularization to prevent over-fitting of anisotropy [S1]. The choice of SH degree affects both quality and performance [G].
*   **When to use:** When high-quality novel view synthesis is required and directional artifacts are present in standard NeRF [G]. When a plug-and-play solution is preferred over modifying the sampling strategy [S1].

## Background
Anisotropic Neural Representation Learning was proposed to address the limitations of standard NeRF, which assumes isotropic features at sampled points, ignoring direction information and leading to ambiguous features [S1]. The method utilizes learnable view-dependent features parameterized by multilayer perceptrons and spherical harmonics [S1]. It was introduced as a way to improve scene representation and reconstruction without significantly increasing computational cost, by regularizing the energy of anisotropic features during training [S1].

## Sources
[S1] Improving Neural Volume Rendering via Learning View-Dependent Integral Approximation, https://doi.org/10.1109/tvcg.2025.3554692, fetched 2026-10-26
