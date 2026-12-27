# Strivec Fast Variant

Also called: Multi(0.6, 0.3) with TopK=2

## Overview
The Strivec Fast Variant is a computationally optimized configuration of the Sparse Tri-Vector Radiance Fields (Strivec) method [S1]. It addresses the trade-off between rendering quality and computational cost in low-rank tensor volume rendering by reducing the number of scales and Top-K candidates [S1]. It sets itself apart from the standard Strivec model by achieving inference speeds comparable to Vector-Matrix (VM) decomposition while maintaining competitive PSNR, effectively bridging the gap between the high quality of CP decomposition and the speed of VM [S1]. Builds on [Tensorial and Low-Rank Representations](11617-tensorial-and-low-rank-representations.md) [G].

## How it works
The method builds on the Sparse Tri-Vector Radiance Fields representation [S1]. It modifies the hyperparameters of the base Strivec algorithm to reduce the number of tensor ranks and Top-K candidates per sample point along a ray, thereby reducing computation [S1].

**Inputs and Outputs:**
*   **Input:** Sparse set of tri-vectors (mode vectors) representing the radiance field [G].
*   **Output:** Rendered images (RGB) [G].

**Data Structures:**
*   **Tensor Factors:** The radiance field is represented by global mode vectors and matrices [G]. The specific layout follows the parent method [S1].
*   **Scales:** The method uses a multi-scale decomposition. The Fast Variant uses exactly 2 scales [S1].
*   **Top-K Candidates:** For each sample point along a ray, the method selects the top $K$ most relevant tensor components [G]. The Fast Variant uses $K=2$ [S1].

**Parameters:**
*   **Number of Scales:** 2 [S1].
*   **Scale Lengths:** 0.6 and 0.3 [S1].
*   **TopK:** 2 [S1].

**Steps:**
1.  Initialize the tensor factors [G].
2.  Cast a ray through the volume and sample $Q$ points along it [G].
3.  For each sample point $\mathbf{x}_q$, compute the density $\sigma_q$ using the interpolated components [S1].
4.  Compute the appearance feature vector $\mathcal{G}_c(\mathbf{x}_q)$ by concatenating interpolated components and multiplying by the global appearance dictionary [S1].
5.  Decode the color $c_q$ from the appearance features and viewing direction $\mathbf{d}$ using a decoder function [G].
6.  Accumulate transmittance $\tau_q = \exp(-\sum_{p=1}^{q-1} \sigma_p \Delta_p)$ and pixel color $C = \sum_{q=1}^Q \tau_q (1 - \exp(-\sigma_q \Delta_q)) c_q$ [G].

**Formulas:**
The interpolated component value for mode $X$ at location $\mathbf{x}=(x,y,z)$ is $\mathcal{A}_r^X(\mathbf{x}) = \mathbf{v}_r^X(x) \mathbf{M}_r^{YZ}(y, z)$, where $\mathbf{v}_r^X(x)$ is linearly interpolated along the X-axis and $\mathbf{M}_r^{YZ}(y, z)$ is bilinearly interpolated in the YZ plane [S1]. Similar formulas apply for modes Y and Z [S1].

The density grid value is the sum of interpolated components:
$$ \mathcal{G}_\sigma(\mathbf{x}) = \sum_{r=1}^{R_\sigma} \sum_{m \in XYZ} \mathcal{A}_{\sigma,r}^m(\mathbf{x}) \quad (13) $$

The appearance feature vector is computed by concatenating all interpolated appearance components into a vector of size $3R_c$ and multiplying by a global appearance dictionary $\mathbf{B}$:
$$ \mathcal{G}_c(\mathbf{x}) = \mathbf{B} \left( \bigoplus_{r=1}^{R_c} \bigoplus_{m \in XYZ} \mathcal{A}_{c,r}^m(\mathbf{x}) \right) \quad (14) $$

The final density $\sigma$ and color $c$ are:
$$ \sigma = \mathcal{G}_\sigma(\mathbf{x}) $$
$$ c = S(\mathcal{G}_c(\mathbf{x}), \mathbf{d}) $$
where $S$ is a decoding function (MLP or Spherical Harmonics) and $\mathbf{d}$ is the viewing direction [S1].

Differentiable volume rendering computes pixel color $C$ by marching along a ray, sampling $Q$ points, and accumulating transmittance $\tau_q = \exp(-\sum_{p=1}^{q-1} \sigma_p \Delta_p)$:
$$ C = \sum_{q=1}^Q \tau_q (1 - \exp(-\sigma_q \Delta_q)) c_q \quad (16) $$
where $\sigma_q, c_q$ are density and color at sample $q$, and $\Delta_q$ is the ray step size [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def linear_interp_1d(vec, coord):
    """Linear interpolation of a 1D vector at coordinate coord."""
    coord = torch.clamp(coord, 0, vec.shape[0] - 1 - 1e-6)
    i0 = coord.long()
    i1 = torch.clamp(i0 + 1, max=vec.shape[0] - 1)
    w = coord - i0.float()
    return vec[i0] * (1 - w) + vec[i1] * w

def bilinear_interp_2d(mat, coord_y, coord_z):
    """Bilinear interpolation of a 2D matrix at coordinates (y, z)."""
    coord_y = torch.clamp(coord_y, 0, mat.shape[0] - 1 - 1e-6)
    coord_z = torch.clamp(coord_z, 0, mat.shape[1] - 1 - 1e-6)
    j0 = coord_y.long()
    k0 = coord_z.long()
    j1 = torch.clamp(j0 + 1, max=mat.shape[0] - 1)
    k1 = torch.clamp(k0 + 1, max=mat.shape[1] - 1)
    w_y = coord_y - j0.float()
    w_z = coord_z - k0.float()
    v00 = mat[j0, k0]
    v01 = mat[j0, k1]
    v10 = mat[j1, k0]
    v11 = mat[j1, k1]
    v0 = v00 * (1 - w_y) + v10 * w_y
    v1 = v01 * (1 - w_y) + v11 * w_y
    return v0 * (1 - w_z) + v1 * w_z

def query_strivec_fast(x, y, z, 
                  v_sigma_X, M_sigma_YZ, 
                  v_sigma_Y, M_sigma_XZ, 
                  v_sigma_Z, M_sigma_XY,
                  v_c_X, M_c_YZ, 
                  v_c_Y, M_c_XZ, 
                  v_c_Z, M_c_XY,
                  B_mat):
    """
    Query tensorial radiance field at coordinates (x, y, z).
    x, y, z: (B,) float coordinates in [0, N-1]
    v_*, M_*: Tensor factors for density and appearance modes
    B_mat: (P, 3*R_c) global appearance dictionary
    Returns: sigma (B,), color (B, 3)
    """
    sigma = torch.zeros(x.shape[0], device=x.device)
    R_sigma = v_sigma_X.shape[1]
    for r in range(R_sigma):
        sigma += linear_interp_1d(v_sigma_X[:, r], x) * bilinear_interp_2d(M_sigma_YZ[:, :, r], y, z)
        sigma += linear_interp_1d(v_sigma_Y[:, r], y) * bilinear_interp_2d(M_sigma_XZ[:, :, r], x, z)
        sigma += linear_interp_1d(v_sigma_Z[:, r], z) * bilinear_interp_2d(M_sigma_XY[:, :, r], x, y)
        
    app_features = []
    R_c = v_c_X.shape[1]
    for r in range(R_c):
        app_features.append(linear_interp_1d(v_c_X[:, r], x) * bilinear_interp_2d(M_c_YZ[:, :, r], y, z))
        app_features.append(linear_interp_1d(v_c_Y[:, r], y) * bilinear_interp_2d(M_c_XZ[:, :, r], x, z))
        app_features.append(linear_interp_1d(v_c_Z[:, r], z) * bilinear_interp_2d(M_c_XY[:, :, r], x, y))
        
    app_vec = torch.stack(app_features, dim=1)
    G_c = app_vec @ B_mat.T
    
    color = F.mlp(G_c, [G_c.shape[1], 128, 3]) # Standard 2-layer MLP decoder [G]
    return sigma, color

def render_ray(ray_origin, ray_direction, scales, top_k=2, num_samples=128, near=0.2, far=6.0, grid_factors=None):
    """
    Renders a single ray using the Strivec Fast Variant.
    Args:
        ray_origin: (3,) tensor, origin of the ray.
        ray_direction: (3,) tensor, direction of the ray.
        scales: List of scale lengths, e.g., [0.6, 0.3].
        top_k: Integer, number of top components to select (default 2).
        num_samples: Integer, number of sample points along the ray.
        near: Float, near clipping plane.
        far: Float, far clipping plane.
        grid_factors: Dict containing tensor factors for query_strivec_fast.
    Returns:
        color: (3,) tensor, final pixel color.
    """
    color = torch.zeros(3, device=ray_origin.device)
    T = torch.tensor(1.0, device=ray_origin.device)
    delta = (far - near) / num_samples

    for i in range(num_samples):
        t = near + i * delta
        p = ray_origin + t * ray_direction
        # Fast Variant: select top_k scales/components [S1]
        # Query density and color at p [G]
        sigma, c = query_strivec_fast(p, p, p, *[f for f in grid_factors.values()])
        alpha = 1.0 - torch.exp(-sigma * delta)
        weight = T * alpha
        color += weight * c
        T *= (1.0 - alpha)
        if T < 1e-4:
            break
    return color
```

**Edge Cases:**
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

## Subtopics

### [Multi-scale Tri-Vector Radiance Fields](11868-multi-scale-tri-vector-radiance-fields.md)
Multi-scale Tri-Vector Radiance Fields is a low-rank volume representation that uses a multi-scale tensor decomposition to improve rendering smoothness and quality over single-scale models. It differs from its parent method by combining multiple tensor resolutions to capture coarse structures and fine details, outperforming single-scale counterparts with fewer parameters.

## Operating characteristics
*   **Time Complexity:** Reduced compared to standard Strivec due to fewer scales (2 vs 3) and fewer Top-K candidates (2 vs 4) [S1].
*   **Memory Complexity:** Reduced number of parameters compared to standard Strivec, but higher than TensoRF-VM [S1].
*   **Measured Performance:** On the NeRF Synthetic dataset [S1]:
    *   Train Time: 959s [S1].
    *   Inference Time: 1.67s/it [S1].
    *   Parameters: 6.20M [S1].
    *   PSNR: 33.09 [S1].
*   **Comparison:** It is faster than TensoRF-CP (1914s train, 2.01s/it inference) and close to TensoRF-VM (915s train, 1.60s/it inference) in speed, while maintaining competitive quality (PSNR 33.09 vs 33.14 for VM) [S1].
*   **Strengths:** Good balance between speed and quality. Compact model capacity [S1].
*   **Limitations:** May not capture very fine details as well as the full Strivec model with 3 scales and TopK=4 [S1].

## Background
The Strivec Fast Variant is a variant of the Strivec method (Sparse Tri-Vector Radiance Fields) [S1]. Strivec was introduced to improve quality, training time, and compactness of radiance field representations [S1]. The Fast Variant was proposed to address the computational cost of the full Strivec model by reducing the number of scales and Top-K candidates [S1]. It is evaluated on the NeRF Synthetic dataset [S1].

## Sources
[S1] Strivec: Sparse Tri-Vector Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01611, fetched 2026-10-26
