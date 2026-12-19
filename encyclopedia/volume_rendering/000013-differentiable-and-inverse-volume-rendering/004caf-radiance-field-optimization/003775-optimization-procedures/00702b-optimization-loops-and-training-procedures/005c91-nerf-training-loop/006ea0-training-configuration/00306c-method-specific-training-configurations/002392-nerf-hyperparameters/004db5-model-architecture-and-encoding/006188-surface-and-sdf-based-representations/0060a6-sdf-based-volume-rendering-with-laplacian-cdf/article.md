# SDF-based Volume Rendering with Laplacian CDF

Also called: Laplacian opacity transformation, VolSDF variant

## Overview
This method renders geometry by outputting a Signed Distance Function (SDF) value $s$ and a variance parameter $\beta$ from a neural network, then transforming $s$ into volume opacity $\sigma$ using a Laplacian Cumulative Distribution Function (CDF) [S1]. It enables tight surface extraction and inverse CDF sampling, distinguishing itself from standard NeRF by explicitly modeling the zero-crossing of the SDF as the surface [S1]. It builds on [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md) but differs from [I2-SDF](18170-i2-sdf.md) by using a Laplacian CDF rather than a softplus or exponential mapping, and from [NeuralUDF](20281-neuraludf.md) by predicting spatially varying $\beta$ rather than a fixed or global parameter [S1]. It builds upon VolSDF by replacing the exponential/softplus opacity mapping with a Laplacian CDF [S1]. It differs from StyleSDF by using triplane conditioning and spatially varying $\beta$ [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D coordinate $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{v}$ [S1].
*   **Output:** Radiance color $\mathbf{c}$, opacity $\sigma$, SDF value $s$, variance $\beta$, and geometry features $\mathbf{f}_{geo}$ [S1].

**Data Structures:**
*   **Triplane Features ($\mathbf{T}_x$):** Three aligned 2D feature grids of spatial resolution $512 \times 512$ and feature size 32 [S1]. For a point $\mathbf{x}$, features are gathered by projecting $\mathbf{x}$ to each of the three axis-aligned planes (XY, YZ, XZ) and taking the Hadamard product of the three resultant vectors [S1].
*   **MLP Architecture:**
    *   `MLPSDF`: Takes concatenated positional encoding of $\mathbf{x}$ and triplane features $\mathbf{T}_x$. Outputs tuple $(s, \beta, \mathbf{f}_{geo})$ [S1].
    *   `MLPc`: Takes concatenated positional encoding of $\mathbf{v}$ and geometry features $\mathbf{f}_{geo}$. Outputs radiance $\mathbf{c}$ [S1].

**Numbered Steps:**
1.  **Positional Encoding:** Compute $\text{PosEnc}(\mathbf{x})$ using the standard NeRF positional encoding scheme [S1].
2.  **Feature Gathering:** Project $\mathbf{x}$ onto the three axis-aligned planes to retrieve feature vectors from $\mathbf{T}_x$. Compute $\mathbf{T}_x$ as the Hadamard product of these three vectors [S1].
3.  **SDF and Variance Prediction:** Pass $(\text{PosEnc}(\mathbf{x}), \mathbf{T}_x)$ to `MLPSDF` to obtain the SDF value $s$, the variance $\beta$, and geometry features $\mathbf{f}_{geo}$ [S1]. Initialize `MLPSDF` ReLU weights as in SAL to ensure an approximately spherical SDF in early training [S1].
4.  **Opacity Transformation:** Transform $s$ and $\beta$ into opacity $\sigma$ using the Laplacian CDF formula (see Formulas) [S1].
5.  **Radiance Prediction:** Compute radiance $\mathbf{c} = \text{MLPc}(\text{PosEnc}(\mathbf{v}), \mathbf{f}_{geo})$ [S1].
6.  **Sampling:**
    *   Generate random numbers $u_i \in [0, 1]$ [S1].
    *   **Stratification:** During training, stratify $u_i$ by dividing the unit interval into bins and taking one sample from each bin to lower rendering variance at low sample counts [S1].
    *   **Inverse CDF Sampling:** Compute sample distances $t_i$ along the ray using the inverse CDF $\Phi^{-1}$ derived from the Laplacian distribution defined by $s$ and $\beta$ [S1].
7.  **Volume Rendering:** Approximate the volumetric rendering integral $\hat{C}(\mathbf{r})$ by summing contributions from samples $t_i$ with corresponding $\sigma_i$ and $\mathbf{c}_i$ [S1].

**Formulas:**
The opacity $\sigma$ is computed from the SDF value $s$ and variance $\beta$ as [S1]:

$$
\sigma = 
\begin{cases} 
\frac{1}{2} \exp\left(\frac{s}{\beta}\right) & \text{if } s \le 0 \\
1 - \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s > 0 
\end{cases}
$$

where:
*   $s$ is the SDF value.
*   $\beta$ is the variance of the Laplacian distribution, governing the "tightness" of the representation [S1].
*   $\sigma$ is the resulting opacity, ranging from 0 to 1 [S1].

Sample distances $t_i$ are determined by inverse CDF sampling [S1]:

$$
t_i = \Phi^{-1}(u_i)
$$

where:
*   $u_i$ is a random number from 0 to 1, sorted to be an increasing sequence [S1].
*   $\Phi$ is the CDF derived from the Laplacian distribution defined by $s$ and $\beta$ [S1].

**Parameters:**
*   $\beta$: The variance of the Laplacian distribution. Unlike [StyleSDF](18170-i2-sdf.md) or [VolSDF](18411-surface-and-sdf-based-representations.md), $\beta$ varies spatially in the volume as it is output by `MLPSDF` [S1].
*   Triplane Resolution: $512 \times 512$ [S1].
*   Feature Size: 32 [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The formula is continuous at $s=0$ where $\sigma = 0.5$ [S1].
*   **Degenerate Input:** If $\beta$ approaches 0, the opacity becomes a step function, potentially causing gradient issues during training [S1]. Regularization on $\beta$ values is suggested to prevent this [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_freqs=10):
    """Standard NeRF positional encoding [G]."""
    scales = np.array([2**i for i in range(num_freqs)])
    xb = (x * np.pi * scales).reshape(x.shape[0], -1)
    return np.concatenate([np.sin(xb), np.cos(xb)], axis=-1)

def gather_triplane_features(x, triplanes):
    """Project x to XY, YZ, XZ planes and take Hadamard product [S1]."""
    xy = x[:, [0, 1]]
    yz = x[:, [1, 2]]
    zx = x[:, [2, 0]]
    # Normalize to [0, 511] for grid indexing (assuming triplanes cover [-1, 1]^3)
    xy = np.clip((xy + 1.0) / 2.0 * 511.0, 0, 511).astype(int)
    yz = np.clip((yz + 1.0) / 2.0 * 511.0, 0, 511).astype(int)
    zx = np.clip((zx + 1.0) / 2.0 * 511.0, 0, 511).astype(int)
    # Nearest-neighbor sampling; standard bilinear interpolation applies [G]
    feat_xy = np.take(triplanes[0], xy, axis=1)
    feat_yz = np.take(triplanes[1], yz, axis=1)
    feat_zx = np.take(triplanes[2], zx, axis=1)
    return feat_xy * feat_yz * feat_zx

def laplacian_cdf_opacity(s, beta):
    """Computes opacity sigma from SDF s and variance beta using Laplacian CDF [S1]."""
    beta = np.maximum(beta, 1e-6)
    sigma = np.where(s <= 0, 0.5 * np.exp(s / beta), 1.0 - 0.5 * np.exp(-s / beta))
    return sigma

def render_ray(ray_origin, ray_direction, triplane_features, mlp_sdf, mlp_c, num_samples, t_near, t_far):
    """Renders a single ray using SDF-based volume rendering with Laplacian CDF [S1]."""
    if num_samples <= 0:
        return np.zeros(3)

    # 1. Stratified sampling along the ray
    u = np.linspace(0, 1, num_samples + 1)[:-1]
    u = u + np.random.uniform(0, 1.0 / num_samples, num_samples)
    u.sort()
    t = t_near + (t_far - t_near) * u

    # 2. Evaluate points
    points = ray_origin + t[:, np.newaxis] * ray_direction

    # 3. Get SDF and Beta
    pos_enc_x = positional_encoding(points)
    triplane_feat = gather_triplane_features(points, triplane_features)
    s, beta, f_geo = mlp_sdf(pos_enc_x, triplane_feat)

    # 4. Compute Opacity
    sigma = laplacian_cdf_opacity(s, beta)

    # 5. Compute Radiance
    pos_enc_v = positional_encoding(np.tile(ray_direction, (num_samples, 1)))
    color = mlp_c(pos_enc_v, f_geo)

    # 6. Volume Rendering
    # Correctly compute interval lengths including the tail to t_far
    delta_t = np.zeros_like(t)
    delta_t[:-1] = t[1:] - t[:-1]
    delta_t[-1] = t_far - t[-1]

    alpha = 1.0 - np.exp(-sigma * delta_t)
    transmittance = np.cumprod(1.0 - alpha + 1e-10)
    transmittance = np.roll(transmittance, 1)
    transmittance[0] = 1.0
    weights = alpha * transmittance

    final_color = np.sum(weights[:, np.newaxis] * color, axis=0)
    return final_color
```

## Subtopics

### Triplane Conditioning
Uses axis-aligned 2D feature grids to encode 3D geometry efficiently [S1].

### Stratified Sampling
Divides the unit interval into bins to reduce variance [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Depends on the triplane size ($512 \times 512 \times 32 \times 3$ floats) plus MLP weights [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:** Tight surface extraction due to SDF formulation; spatially varying $\beta$ allows adaptive tightness; lower variance with stratified sampling [S1].
*   **Limitations:** Requires careful initialization (SAL) to avoid bad local minima; $\beta$ regularization is needed to prevent degenerate cases [S1].
*   **When to use:** High-fidelity geometry generation in 3D GANs where surface extraction is critical [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The method originates from "What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs" (CVPR 2024) [S1]. It builds upon VolSDF by replacing the exponential/softplus opacity mapping with a Laplacian CDF [S1]. It differs from StyleSDF by using triplane conditioning and spatially varying $\beta$ [S1]. It is used in the context of 3D GANs to render high-fidelity geometry [S1].

## Sources
[S1] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
