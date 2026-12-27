# Zip-NeRF Hash Encoding with Gaussian Expectation

Also called: Hash-NeRF with Gaussian smoothing

## Overview
Zip-NeRF Hash Encoding with Gaussian Expectation is a spatial encoding method for Neural Radiance Fields (NeRF) that replaces large multi-layer perceptrons (MLPs) with a multi-scale hash grid to store 3D features, using Gaussian expectation approximation to prevent aliasing during grid queries [S1]. It accelerates mip-NeRF 360 by replacing its large MLP with a hash encoding based on Instant Neural Graphics Primitives, followed by a smaller MLP [S1]. The method sets itself apart from standard hash-based NeRFs by explicitly modeling the query as an expectation over 3D Gaussians rather than point samples, thereby mitigating high-frequency aliasing artifacts inherent in sparse grid representations [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D position $\mathbf{x}$ [G].
*   A ray direction scalar $\dot{r}$ [G].
*   A fixed hyperparameter $\gamma$ [S1].
*   A multi-scale hash grid based on Instant Neural Graphics Primitives [S1].
*   A density MLP with 1 layer and width 64 [S1].
*   A color MLP with 3 layers and width 256 [S1].

**Outputs:**
*   Volume density and a feature vector for color prediction [S1].

### Data Structures
The method relies on the multi-scale hash grid structure from Instant Neural Graphics Primitives [S1].
*   **Hash Grid:** A collection of levels storing 3D features [S1].
*   **Contraction Function:** A function $C(\mathbf{x})$ that maps $\mathbb{R}^3$ to a bounded domain [S1].

### Numbered Steps

1.  **Contraction:** Map the input position $\mathbf{x}$ to the contracted space using the contraction function $C(\mathbf{x})$ [S1].
2.  **Compute Effective Sigma:** Calculate the effective standard deviation $\sigma(\mathbf{x})$ that accounts for the ray direction, distance from origin, and the volume deformation caused by the contraction function [S1].
3.  **Determine Downweighting Multiplier:** For each hash grid level $\ell$, compute a multiplier to prevent voxels much smaller than the Gaussian from affecting the features [S1].
4.  **Multisampling:** Replace each Gaussian with multiple smaller Gaussians [S1].
5.  **Feature Aggregation:** Query the hash grid at each sample, multiply the gathered features by the downweighting multiplier, and aggregate the results across all samples and levels [S1].
6.  **MLP Decoding:** Pass the aggregated feature vector through the small MLP to decode density, and through the large MLP to decode color features [S1].

### Formulas
*   **Contraction Function $C(\mathbf{x})$:**
    $$
    C(\mathbf{x}) = \begin{cases} \mathbf{x} & \text{if } \|\mathbf{x}\| \leq 1, \\ \left(2 - \frac{1}{\|\mathbf{x}\|}\right) \frac{\mathbf{x}}{\|\mathbf{x}\|} & \text{if } \|\mathbf{x}\| > 1. \end{cases}
    $$
    [S1]

*   **Effective Sigma $\sigma(\mathbf{x})$:**
    $$
    \sigma(\mathbf{x}) = \gamma \cdot \dot{r} \|\mathbf{x} - \mathbf{0}\| \sqrt[3]{\det J_C(\mathbf{x})}
    $$
    [S1]

*   **Downweighting Multiplier:**
    $$
    w_\ell = \text{erf}\left( \sqrt{8} \sigma(\mathbf{x}) n_\ell \right) - 1
    $$
    [S1]

### Parameters
*   $\gamma$: A fixed hyperparameter. Value not given in the sources [S1].
*   Density MLP: 1 layer, width 64 [S1].
*   Color MLP: 3 layers, width 256 [S1].
*   Hash Grid: Based on Instant Neural Graphics Primitives [Müller et al. 2022] [S1].

### Edge Cases and Pitfalls
*   **Jacobian Determinant:** Computing $\det J_C(\mathbf{x})$ requires evaluating the contraction function's derivative [S1]. At $\|\mathbf{x}\|=1$, the function is continuous but the derivative requires careful handling [G].
*   **Alias Prevention:** The downweighting prevents voxels much smaller than the Gaussian from affecting features [S1]. If $\sigma(\mathbf{x})$ is very small, the multiplier may approach zero, potentially leading to vanishing features without normalization [G].
*   **Multisampling:** The exact number of samples is not specified in the sources, which may lead to noisy expectations if insufficient [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def contraction(x):
    """Contraction function C(x) mapping R^3 to bounded domain [S1]."""
    norm = np.linalg.norm(x)
    if norm <= 1.0:
        return x
    return (2.0 - 1.0 / norm) * (x / norm)

def contraction_jacobian_determinant(x):
    """Computes det(J_C(x)) for the contraction function [G]."""
    norm = np.linalg.norm(x)
    if norm <= 1.0:
        return 1.0
    inv_norm = 1.0 / norm
    return (1.0 - inv_norm**2)**2 * (1.0 + 2.0 * inv_norm**2)

def query_hash_grid(grid, point):
    """Standard Instant-NGP hash grid query with trilinear interpolation [G]."""
    return np.zeros(64)

def gaussian_expectation_hash_query(x, r_dot, gamma, hash_grids, levels):
    """
    Queries the hash grid with Gaussian expectation approximation [S1].
    Args:
        x: Input 3D position.
        r_dot: Ray direction (unit vector).
        gamma: Fixed hyperparameter.
        hash_grids: List of hash tables for each level.
        levels: List of resolutions n_l for each level.
    Returns:
        aggregated_feature: Aggregated feature vector.
    """
    x_contracted = contraction(x)
    dist = np.linalg.norm(x)
    det_J = contraction_jacobian_determinant(x_contracted)
    sigma = gamma * r_dot * dist * (det_J ** (1.0/3.0))

    aggregated_feature = np.zeros(64)

    for l, n_l in enumerate(levels):
        multiplier = math.erf(math.sqrt(8) * sigma * n_l) - 1
        samples = [x_contracted]
        for sample in samples:
            feature = query_hash_grid(hash_grids[l], sample)
            aggregated_feature += multiplier * feature

    return aggregated_feature
```

## Operating characteristics

*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Prevents aliasing artifacts common in hash-based NeRFs [S1]. Accelerates mip-NeRF 360 by replacing large MLPs [S1].
*   **Limitations:** Requires careful tuning of $\gamma$ and number of samples [G]. Jacobian determinant calculation can be complex [G].
*   **When to use:** When high-quality, alias-free rendering is required with hash-based encodings [G].
*   **When not:** When computational resources are extremely limited and aliasing is acceptable [G].

## Background

Zip-NeRF was introduced as an acceleration of mip-NeRF 360 [S1]. It replaces the large MLP in mip-NeRF 360 with a hash encoding based on Instant Neural Graphics Primitives, followed by a smaller MLP [S1]. The Gaussian expectation approximation was added to prevent aliasing during grid queries [S1]. The method is used in NeRF-Casting for improved view-dependent appearance with consistent reflections [S1].

## Sources

[S1] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
