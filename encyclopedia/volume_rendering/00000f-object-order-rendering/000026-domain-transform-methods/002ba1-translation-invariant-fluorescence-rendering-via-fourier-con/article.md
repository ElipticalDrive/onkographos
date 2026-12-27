# Translation-invariant Fluorescence Rendering via Fourier Convolution

Also called: Fourier-based fluorescence rendering, Spectral 3D rendering

## Overview
This method renders 3D fluorescence microscopy images by convolving a parameterized fluorophore density with a translation-invariant Point Spread Function (PSF) in the Fourier domain [S1, unofficial]. It solves the problem of differentiable 3D image synthesis, enabling the optimization of both the biological sample's geometry and the microscope's optical parameters by minimizing the distance between rendered and ground-truth images [S1, unofficial]. Unlike standard volume rendering which integrates opacity along rays, this approach models the physical blurring of the imaging system, allowing for gradient-based inference of shape and optical properties [S1, unofficial]. It builds on [Domain-transform methods](28-domain-transform-methods.md).

## How it works
The method operates on intensity maps $I: [0, 1]^3 \to \mathbb{R}$ [S1, unofficial]. Non-cubic images are linearly rescaled to fit this domain [S1, unofficial]. The pipeline consists of parameterizing the geometry and PSF, transforming them to the frequency domain, multiplying, and inverse transforming [S1, unofficial].

**Inputs:**
1. **Geometry:** A parameterized fluorophore density $u_\Lambda$, typically a triangle mesh $\Lambda$ representing a surface where density is modeled as a Dirac distribution weighted by the local surface element [S1, unofficial].
2. **PSF:** A parameterized Point Spread Function $h$, typically a Gaussian kernel defined by a symmetric positive semi-definite covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ [S1, unofficial].

**Outputs:**
1. **Rendered Image:** $I(\mathbf{x})$, the convolution of $u_\Lambda$ and $h$ [S1, unofficial].
2. **Gradients:** Derivatives of the loss function with respect to mesh vertices and PSF parameters, enabling optimization [S1, unofficial].

**Data Structures:**
* **Mesh:** Set of triangles $\tau$, each defined by vertices, stored with area $A_\tau$ and surface element $a_\Lambda$ [S1, unofficial].
* **PSF Parameters:** Covariance matrix $\Sigma$ [S1, unofficial].
* **Frequency Domain:** Arrays for $\hat{u}_\Lambda(\boldsymbol{\xi})$ and $\hat{h}(\boldsymbol{\xi})$ on a 3D grid of wavevectors $\boldsymbol{\xi} \in \mathbb{R}^3$ [S1, unofficial].

**Steps:**

1. **Parameterize PSF:** Define the Gaussian PSF $h(\mathbf{x})$ using $\Sigma$:
   $$h(\mathbf{x}) = \frac{e^{-\frac{1}{2}\mathbf{x}^T \Sigma^{-1} \mathbf{x}}}{\sqrt{(2\pi)^3 \det \Sigma}}, \quad \mathbf{x} \in \mathbb{R}^3 \quad (2)$$
   Compute its Fourier transform $\hat{h}(\boldsymbol{\xi})$:
   $$\hat{h}(\boldsymbol{\xi}) = e^{-\frac{1}{2} \boldsymbol{\xi}^T \Sigma^{-1} \boldsymbol{\xi}} \quad (3)$$
   [S1, unofficial]

2. **Compute Fourier Transform of Geometry:**
   * **Surface Model:** Model the fluorophore density $u_\Lambda$ as a Dirac distribution on surface $\Lambda$:
     $$u_\Lambda(\mathbf{x}) = \frac{1}{|\Lambda|} \iint \delta_{\Lambda(s_1, s_2)}(\mathbf{x}) a_\Lambda(s_1, s_2) ds_1 ds_2$$
     where $|\Lambda| = \iint a_\Lambda(s_1, s_2) ds_1 ds_2$ is the total surface area, and $a_\Lambda = ||\partial_{s_1}\Lambda \times \partial_{s_2}\Lambda||$ is the surface element [S1, unofficial].
   * **Fourier Transform:** Compute $\hat{u}_\Lambda(\boldsymbol{\xi})$ by summing the contributions of individual triangles $\tau$:
     $$\hat{u}_\Lambda(\boldsymbol{\xi}) = \frac{\sum_{\tau \in \Lambda} \hat{u}_\tau(\boldsymbol{\xi})}{\sum_{\tau \in \Lambda} A_\tau} \quad (5)$$
     For a triangle mesh, $\hat{u}_\tau(\boldsymbol{\xi})$ is computed analytically for each triangle [S1, unofficial].
   * **Cell-Cell Interfaces:** If modeling double membranes at cell-cell interfaces, scale the fluorophore density contribution by a factor of two [S1, unofficial].

3. **Spectral Narrow-Band Approximation (Optional Optimization):**
   To reduce computational cost, skip computing $\hat{u}_\Lambda(\boldsymbol{\xi})$ for frequencies where $\hat{h}(\boldsymbol{\xi})$ is negligible:
   1. Compute $\hat{h}(\boldsymbol{\xi})$ for the current PSF.
   2. Identify frequency components where $\hat{h}(\boldsymbol{\xi}) > 0.01 \times \max(\hat{h})$.
   3. Compute $\hat{u}_\Lambda(\boldsymbol{\xi})$ only for these frequencies.
   4. Multiply by $\hat{h}(\boldsymbol{\xi})$ and inverse transform [S1, unofficial].

4. **Convolution in Fourier Space:**
   Compute the Fourier transform of the image $\hat{I}(\boldsymbol{\xi})$ by element-wise multiplication:
   $$\hat{I}(\boldsymbol{\xi}) = \hat{u}_\Lambda(\boldsymbol{\xi}) \cdot \hat{h}(\boldsymbol{\xi}) \quad (4)$$
   [S1, unofficial]

5. **Inverse Fourier Transform:**
   Apply the Inverse Fourier Transform to $\hat{I}$ to obtain the rendered image $I(\mathbf{x})$ in the spatial domain [S1, unofficial].

6. **Optimization (Optional):**
   Minimize the distance between the rendered image $I$ and a ground-truth microscopy image $I_{GT}$ to infer optimal parameters for $u_\Lambda$ (mesh vertices) and $h$ (PSF covariance $\Sigma$) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_psf_fourier(xi, sigma_matrix):
    """Compute the Fourier transform of a Gaussian PSF."""
    inv_sigma = np.linalg.inv(sigma_matrix)
    exponent = -0.5 * xi @ inv_sigma @ xi
    return np.exp(exponent)

def triangle_fourier_transform(vertices, xi):
    """Compute the Fourier transform of a single triangle's contribution.
    Sources do not provide the closed-form FT for a single triangle;
    implement standard analytical integration over the triangle surface [G]."""
    # Placeholder for analytical triangle FT implementation
    return complex(0, 0)

def render_fluorescence(mesh_triangles, sigma_matrix, xi_grid, is_interface_mask=None):
    """Render fluorescence image in Fourier domain."""
    # 1. Compute PSF FT on grid
    h_hat = np.zeros(xi_grid.shape, dtype=complex)
    for idx in np.ndindex(xi_grid.shape):
        xi = xi_grid[idx]
        h_hat[idx] = gaussian_psf_fourier(xi, sigma_matrix)

    max_h = np.max(np.abs(h_hat))

    # 2. Compute total surface area for normalization
    total_area = 0.0
    for tri in mesh_triangles:
        v0, v1, v2 = tri
        area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        total_area += area

    # 3. Compute Geometry FT (Spectral Narrow-Band)
    u_hat = np.zeros(xi_grid.shape, dtype=complex)
    for idx in np.ndindex(xi_grid.shape):
        xi = xi_grid[idx]
        if np.abs(h_hat[idx]) > 0.01 * max_h:
            tri_sum = complex(0, 0)
            for i, tri in enumerate(mesh_triangles):
                weight = 2.0 if is_interface_mask and is_interface_mask[i] else 1.0
                tri_sum += weight * triangle_fourier_transform(tri, xi)
            u_hat[idx] = tri_sum / total_area

    # 4. Convolve in Fourier Space
    I_hat = u_hat * h_hat

    # 5. Inverse Fourier Transform
    I = np.fft.ifftn(I_hat).real
    return I
```

## Subtopics

### Spectral Narrow-Band Approximation
An optimization technique that skips the computation of the mesh's Fourier transform $\hat{u}_\Lambda(\xi)$ for frequencies where the PSF's Fourier transform $\hat{h}(\xi)$ is negligible (below 1% of its maximum value) [S1, unofficial]. This reduces computational cost by several orders of magnitude by ignoring far-field contributions that have minimal impact on the final image, unlike the exact method which computes all frequencies [S1, unofficial].

### Surface Fluorophore Density via Dirac Distribution
A geometric modeling approach where the fluorophore density $u_\Lambda$ is represented as a Dirac distribution supported on a surface $\Lambda$ (e.g., a triangle mesh) [S1, unofficial]. The density is weighted by the local surface element $a_\Lambda$ and normalized by the total surface area $|\Lambda|$ to ensure the total integrated intensity is one [S1, unofficial]. Cell-cell interfaces are modeled as double membranes, scaling their density by a factor of two [S1, unofficial].

## Operating characteristics
* **Complexity:** The dominant cost is computing the Fourier transform of the mesh, and the forward pass is approximately 10 times slower than the backward pass (gradient computation) [S1, unofficial].
* **Performance:** The spectral narrow-band approximation significantly accelerates rendering by skipping negligible frequency components [S1, unofficial].
* **Strengths:** Enables differentiable rendering, allowing for the optimization of both sample geometry and microscope parameters (PSF) [S1, unofficial].
* **Limitations:** Assumes translation-invariant PSF, which may not hold for all microscopy systems, and requires parameterization of geometry (e.g., mesh) and PSF (e.g., covariance matrix) [S1, unofficial].
* **When to use:** When the goal is to infer 3D structure and optical properties from 2D/3D microscopy images via optimization [S1, unofficial].
* **When not to use:** When the PSF is highly space-variant, violating the translation-invariance assumption [S1, unofficial].

## Background
This method was introduced in the paper "Differentiable Rendering for 3D Fluorescence Microscopy" (2023) [S1, unofficial]. It builds on the principle that fluorescence microscopy images can be modeled as the convolution of a fluorophore distribution with the microscope's Point Spread Function (PSF) [S1, unofficial]. By moving this convolution to the Fourier domain, the method leverages the efficiency of FFTs and enables gradient-based optimization of the underlying 3D geometry and optical parameters [S1, unofficial]. It is particularly relevant for computational microscopy and bio-image analysis [S1, unofficial].

## Sources
[S1] Differentiable Rendering for 3D Fluorescence Microscopy, https://doi.org/10.48550/arxiv.2303.10440, fetched 2026-10-27 (unofficial)
