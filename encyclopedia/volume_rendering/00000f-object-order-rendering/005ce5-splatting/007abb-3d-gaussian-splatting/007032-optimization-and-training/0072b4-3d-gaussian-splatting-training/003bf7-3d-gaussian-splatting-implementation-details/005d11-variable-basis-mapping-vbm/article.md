# Variable Basis Mapping (VBM)

## Overview
Variable Basis Mapping (VBM) is a framework that transforms volumetric fields into 3D Gaussian Splatting (3DGS) representations through wavelet-domain analysis, enabling real-time volumetric visualization by avoiding the prohibitively high computational costs of direct volume rendering [S1, unofficial]. Unlike iVR-GS, which uses randomly initialized Gaussians, or VEG, which uses heuristic density-based spheres, VBM establishes a direct, mathematical bridge using wavelet analysis to exploit structural and statistical information [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A physical volumetric field $F$ discretized into a uniform grid of resolution $G^3$, where $G$ is the volumetric data resolution [S1, unofficial].
*   **Intermediate:** A radiance field $RF \in \mathbb{R}^{G \times G \times G \times 4}$ obtained by applying a transfer function $T_F: \mathbb{R}^r \to \mathbb{R}^4$ to $F$, producing RGBA vectors (color $c$, opacity $\alpha$) [S1, unofficial].
*   **Output:** A set of $N$ anisotropic 3D Gaussian primitives, each defined by center $\mu_i \in \mathbb{R}^3$, covariance matrix $\Sigma_i \in \mathbb{R}^{3\times3}$, color $c_i$, and opacity $\alpha_i$ [S1, unofficial].

**Data Structures**
1.  **Wavelet-to-Gaussian Transition Bank:** A precomputed lookup structure mapping canonical wavelet atoms to optimal Gaussian surrogates [S1, unofficial]. It stores the parameters $(\mu, \Sigma, c, \alpha)$ for the canonical kernel $\psi_{j,k=(0,0,0)}$ at each decomposition level $j$ [S1, unofficial].
2.  **Gaussian Primitive:** Defined by the tuple $(\mu_i, \Sigma_i, c_i, \alpha_i)$ [S1, unofficial]. The radiance field is approximated by:
    $$ RF(x) \approx \sum_{i=1}^{N} c_i \frac{\alpha_i}{\sqrt{\det(\Sigma_i)}} \exp\left(-\frac{1}{2}(x - \mu_i)^\top \Sigma_i^{-1} (x - \mu_i)\right) $$
    where $\mu_i$ is the center, $\Sigma_i$ is the covariance matrix, $c_i$ is the color, and $\alpha_i$ is the opacity [S1, unofficial].

**Steps**
1.  **Precompute Transition Bank:** Compute optimal Gaussian surrogates for canonical wavelet atoms across multiple scales [S1, unofficial]. To avoid cubic complexity ($J \times G^3$ fittings), only the canonical kernel $\psi_{j,k=(0,0,0)}$ is computed for each level $j$ [S1, unofficial]. Remaining kernels are derived analytically via translation and scaling, guaranteed by the group representation theorem [S1, unofficial].
2.  **Wavelet Decomposition:** Express the radiance field $RF$ in a compact multi-scale form using the 3D Discrete Wavelet Transform (DWT) [S1, unofficial]. The field is decomposed into low-frequency coefficients $c_{0,k}$ and high-frequency coefficients $d_{j,k}$:
    $$ RF(x) \approx \sum_{k} c_{0,k} \phi(x - k) + \sum_{j=0}^{J-1} \sum_{k} d_{j,k} \psi_{j,k}(x) $$
    where $J$ is the number of decomposition levels, $\phi$ is the scaling function, and $\psi_{j,k}$ are dyadic wavelet atoms defined as $\psi_{j,k}(x) = 2^{3j/2} \psi(2^j x - k)$ [S1, unofficial].
3.  **Analytical Gaussian Construction:** Map the discrete wavelet coefficients directly to 3DGS parameters using the precomputed Transition Bank [S1, unofficial]. Each wavelet basis $\psi_{j,k}$ is mapped to a Gaussian basis, and the associated coefficients $c_{j,k}$ (color) and $\alpha_{j,k}$ (opacity) are translated into the corresponding 3DGS parameters $(\mu, \Sigma, c, \alpha)$ [S1, unofficial].
4.  **Image-Space Fine-Tuning:** Apply a lightweight optimization stage in image space to refine the representation and improve rendering fidelity [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def variable_basis_mapping(radiance_field, resolution_G, num_levels_J, transition_bank):
    # radiance_field: numpy array of shape (G, G, G, 4)
    # transition_bank: dict mapping scale j to (mu_base, Sigma_base, c_base, alpha_base)
    gaussians = []

    # Step 1: Low-frequency scaling function coefficients
    # c0,k corresponds to the coarsest approximation. Mapped to Gaussians centered at grid points.
    coarse_res = resolution_G // (2 ** (num_levels_J - 1)) if num_levels_J > 0 else resolution_G
    for kx in range(coarse_res):
        for ky in range(coarse_res):
            for kz in range(coarse_res):
                # Extract low-frequency coefficients for this grid cell
                c_low = radiance_field[kx::coarse_res, ky::coarse_res, kz::coarse_res, :3].mean()
                alpha_low = radiance_field[kx::coarse_res, ky::coarse_res, kz::coarse_res, 3].mean()
                # Map to Gaussian: center at k, covariance scaled by grid spacing
                mu = (kx, ky, kz)
                Sigma = compute_scaling_covariance(coarse_res)
                gaussians.append((mu, Sigma, c_low, alpha_low))

    # Step 2: High-frequency wavelet coefficients
    for j in range(num_levels_J):
        scale = 2 ** j
        grid_size = resolution_G // scale
        base_mu, base_Sigma, _, _ = transition_bank[j]

        for kx in range(grid_size):
            for ky in range(grid_size):
                for kz in range(grid_size):
                    # Translate and scale the canonical Gaussian
                    # Wavelet support shrinks by 2^j, so covariance divides by 4^j
                    mu = (kx, ky, kz) / scale + base_mu
                    Sigma = base_Sigma / (scale ** 2)

                    # Extract wavelet coefficients for this atom
                    c_high = wavelet_coeffs[j][kx, ky, kz, :3]
                    alpha_high = wavelet_coeffs[j][kx, ky, kz, 3]

                    gaussians.append((mu, Sigma, c_high, alpha_high))

    # Step 3: Image-space fine-tuning
    # Optimize parameters to minimize rendering loss against target views [G]
    gaussians = fine_tune(gaussians, radiance_field)
    return gaussians

def compute_scaling_covariance(grid_size):
    # Standard Gaussian approximation for the scaling function support
    return [[1.0/grid_size**2, 0, 0], [0, 1.0/grid_size**2, 0], [0, 0, 1.0/grid_size**2]]

def fine_tune(gaussians, target):
    # Standard differentiable rasterization optimization loop [G]
    return gaussians
```

**Parameters**
*   $G$: Volumetric data resolution. The dataset is discretized into a uniform grid of resolution $G^3$ [S1, unofficial].
*   $J$: Number of decomposition levels in the wavelet transform [S1, unofficial].
*   $N$: Number of Gaussian primitives in the 3DGS representation [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Representational Gap:** There is a substantial representational gap between wavelet and Gaussian bases, making direct conversion nontrivial [S1, unofficial].
*   **Computational Complexity:** A naïve implementation of Wavelet-to-Gaussian transitions incurs cubic computational complexity ($J \times G^3$ fittings), resulting in prohibitive computational cost [S1, unofficial]. The VBM method avoids this by computing only canonical kernels and deriving others analytically [S1, unofficial].

## Subtopics

### Human Gaussian Splatting
Specialized for human avatars. Choose for character reconstruction.

### Differentiable DOF Rendering
Adds depth-of-field effects. Choose for cinematic volumetric visualization.

### ParetoGS Continuous-Budget Decoding
Continuous quality-budget trade-offs. Choose for adaptive streaming.

### Gaussian Splatting Training with SDS Loss
Uses score distillation sampling. Choose for text-to-3D volumetric generation.

### CC-4DGS Training Schedule and Hash Encoding Configuration
Optimized training schedules. Choose for fast 4D convergence.

### Gaussian Splatting in Style
Style transfer for Gaussians. Choose for artistic volumetric rendering.

### HDR Gaussian Splatting
High dynamic range support. Choose for scenes with extreme lighting.

### Laplacian Frequency Hierarchies
Frequency-aware hierarchy. Choose for multi-resolution control.

### Fisheye-GS
Fisheye lens correction. Choose for wide-angle volumetric capture.

### Surface-Aware Splat Graph Construction
Surface-aware graph. Choose for mesh-aligned rendering.

## Operating characteristics
*   **Time Complexity:** The precomputation step is reduced from $O(J \times G^3)$ to $O(J)$ by leveraging translation covariance and computing only canonical kernels [S1, unofficial]. The mapping step complexity is Not given in the sources. Fine-tuning is comparable to standard 3DGS optimization [S1, unofficial].
*   **Memory Complexity:** Stores $N$ Gaussian primitives. The Transition Bank size is Not given in the sources.
*   **Performance:** Significantly accelerates convergence and enhances rendering quality compared to heuristic initialization methods like iVR-GS and VEG [S1, unofficial]. Enables real-time volumetric visualization [S1, unofficial].
*   **Strengths:** Principled mathematical bridge between volumetric analysis and 3DGS; exploits structural and statistical information; efficient precomputation [S1, unofficial].
*   **Limitations:** Representational gap between wavelet and Gaussian bases requires careful approximation; relies on the quality of the wavelet transform and transfer function [S1, unofficial].
*   **When to use:** Real-time visualization of large-scale volumetric data where direct volume rendering is too slow [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Variable Basis Mapping (VBM) was proposed in 2026 by Cai Yucheng et al. from USTC [S1, unofficial]. It addresses the challenge of real-time visualization of large-scale volumetric data, which suffers from prohibitively high computational costs with direct volume rendering and voxel-based methods [S1, unofficial]. The method builds on 3D Gaussian Splatting (3DGS) [S1, unofficial] and integrates concepts from wavelet analysis [S1, unofficial]. It is the first framework to establish a direct, mathematical bridge between volumetric analysis and 3DGS [S1, unofficial].

## Sources
[S1] Variable Basis Mapping for Real-Time Volumetric Visualization, https://doi.org/10.48550/arxiv.2601.09417, fetched 2026-10-26 (unofficial)
