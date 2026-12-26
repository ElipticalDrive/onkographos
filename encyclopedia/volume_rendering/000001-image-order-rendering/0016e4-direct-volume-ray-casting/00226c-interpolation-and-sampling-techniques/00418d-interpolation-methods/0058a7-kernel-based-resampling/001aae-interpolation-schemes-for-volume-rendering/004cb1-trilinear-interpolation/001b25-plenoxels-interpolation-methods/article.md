# Plenoxels Interpolation Methods

Also called: Plenoxel Grid with Trilinear Interpolation, Plenoxel Trilinear Interpolation, Trilinear Plenoxel, Trilinear Plenoxel Interpolation

## Overview
Plenoxels Interpolation Methods define a continuous plenoptic function throughout a sparse 3D voxel grid by trilinearly interpolating density and spherical harmonic (SH) coefficients stored at voxel centers [S1][S2, unofficial]. Unlike its sibling [Trilinear Interpolation](1531-trilinear-interpolation.md) which handles general rectilinear grids, this method specifically targets the optimization stability and effective resolution of radiance field representations [S1][S2, unofficial]. The primary advantage is that trilinear interpolation produces a continuous function approximation critical for stable gradient-based optimization, outperforming nearest-neighbor approaches even at lower resolutions [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse 3D voxel grid containing optimized parameters; a ray origin $\mathbf{o}$ and direction $\mathbf{d}$; the viewing direction $\mathbf{d}$ for SH evaluation [S1][G].
*   **Output:** Transmittance $T$, density $\sigma$, and color $\mathbf{c}$ at sample points along the ray [G].

**Data Structures:**
The grid stores values at voxel centers. For each active voxel, the following data is stored:
1.  **Density (or opacity) $\sigma$:** A single scalar value stored at each voxel center [S1][S2, unofficial].
2.  **Spherical Harmonic Coefficients:** For each of the 3 color channels (RGB), 9 coefficients are stored (Degree 2 SH) [S2, unofficial]. Total: 27 coefficients per voxel.
    *   Layout: A flat array of 28 floats per voxel (1 density + 27 SH coefficients).
    *   Bit packing: Not given in the sources.

**Numbered Steps:**
1.  **Ray Marching Setup:** Define sample points along the ray [G].
2.  **Voxel Lookup:** For a sample point $\mathbf{p}$, identify the 8 nearest voxel centers surrounding $\mathbf{p}$ in the 3D grid [S1].
3.  **Barycentric Weights:** Compute the trilinear interpolation weights based on the relative position of $\mathbf{p}$ within the voxel cell. Let $\mathbf{w} = (w_x, w_y, w_z)$ be the fractional coordinates of $\mathbf{p}$ within the voxel cell, where $0 \le w_i < 1$ [G]. The weight for a corner voxel at offset $(i, j, k)$ where $i,j,k \in \{0,1\}$ is calculated [G].
4.  **Interpolate Density:** Compute the density $\sigma(\mathbf{p})$ by trilinear interpolation of the density scalars $\sigma_v$ stored at the 8 nearest voxels [S1].
5.  **Interpolate SH Coefficients:** For each color channel $c \in \{R, G, B\}$, compute the interpolated SH coefficients $\mathbf{a}_{c}(\mathbf{p})$ by trilinear interpolation of the 9-element coefficient vectors $\mathbf{a}_{c,v}$ stored at the 8 nearest voxels [S2, unofficial].
6.  **Evaluate Color:** Compute the color $\mathbf{c}(\mathbf{p})$ by evaluating the spherical harmonic basis functions $\mathbf{Y}(\mathbf{d})$ for the viewing direction $\mathbf{d}$ and dotting with the interpolated coefficients [S1].
7.  **Volume Rendering:** Use $\sigma(\mathbf{p})$ and $\mathbf{c}(\mathbf{p})$ in the standard volume rendering integral (e.g., front-to-back compositing) to compute the final pixel color [G].

**Formulas:**
*   **Trilinear Weights:** $W_{ijk} = (1-w_x)^{1-i} w_x^i (1-w_y)^{1-j} w_y^j (1-w_z)^{1-k} w_z^k$, where $w_x, w_y, w_z$ are the fractional distances from the sample point to the lower corner of the voxel cell along each axis [G].
*   **Interpolated Density:** $\sigma(\mathbf{p}) = \sum_{v \in \mathcal{N}_8} W_v \cdot \sigma_v$, where $\mathcal{N}_8$ denotes the 8 nearest voxels and $\sigma_v$ is the density scalar at voxel $v$ [S1].
*   **Interpolated SH Coefficients:** $\mathbf{a}_{c}(\mathbf{p}) = \sum_{v \in \mathcal{N}_8} W_v \cdot \mathbf{a}_{c,v}$, where $\mathbf{a}_{c,v}$ is the vector of 9 SH coefficients for channel $c$ at voxel $v$ [S2, unofficial].
*   **Color Evaluation:** $\mathbf{c}(\mathbf{p}) = \sum_{c \in \{R,G,B\}} \left( \mathbf{a}_{c}(\mathbf{p}) \cdot \mathbf{Y}(\mathbf{d}) \right) \hat{e}_c$, where $\mathbf{Y}(\mathbf{d})$ is the vector of 9 SH basis functions evaluated at viewing direction $\mathbf{d}$, and $\hat{e}_c$ is the basis vector for the color channel [S1][G].

**Parameters:**
*   **Spherical Harmonics Degree:** 2. This requires 9 coefficients per color channel, totaling 27 harmonic coefficients per voxel [S1][S2, unofficial]. Higher orders confer minimal benefit [S1][S2, unofficial].
*   **Grid Resolution:** Variable (e.g., $128^3$, $256^3$). Coarse-to-fine strategies may start at lower resolutions and upsample [S1].

**Edge Cases and Pitfalls:**
*   **Nearest Neighbor Instability:** Using nearest neighbor interpolation creates a discontinuous model that is difficult to optimize and less stable with respect to learning rate variations [S1][S2, unofficial].
*   **Tricubic Cost:** Tricubic interpolation offers continuous and smooth approximation but incurs substantial computation with negligible quality gain compared to trilinear [S1].
*   **Boundary Conditions:** The method assumes a bounded grid; out-of-bounds samples return zero density and color [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_plenoxel_trilinear(grid_data, grid_origin, grid_size, voxel_size, ray_direction, sample_points):
    """
    Evaluates the plenoptic function at sample points along a ray using trilinear interpolation.
    grid_data: numpy array of shape (Nx, Ny, Nz, 28) storing [density, R0..R8, G0..G8, B0..B8]
    grid_origin: (x, y, z) of the first voxel center
    grid_size: (Nx, Ny, Nz)
    voxel_size: float, physical size of one voxel along each axis
    """
    Y_d = compute_sh_basis_degree_2(ray_direction)
    densities = np.zeros(len(sample_points))
    colors = np.zeros((len(sample_points), 3))

    for i, p in enumerate(sample_points):
        # Convert point to grid coordinates
        rel_pos = p - grid_origin
        idx_float = rel_pos / voxel_size
        idx = np.floor(idx_float).astype(int)
        frac = idx_float - idx

        # Clamp indices to grid bounds
        idx = np.clip(idx, 0, np.array(grid_size) - 1)

        # Compute trilinear weights for 8 corners
        wx0, wx1 = 1 - frac[0], frac[0]
        wy0, wy1 = 1 - frac[1], frac[1]
        wz0, wz1 = 1 - frac[2], frac[2]

        # Fetch neighbor data (density + 27 SH coeffs)
        neighbors = np.zeros((8, 28))
        for k, (dx, dy, dz) in enumerate([(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)]):
            ni = np.clip(idx + np.array([dx, dy, dz]), 0, np.array(grid_size) - 1)
            neighbors[k] = grid_data[ni[0], ni[1], ni[2]]

        # Interpolate Density
        w000 = wx0*wy0*wz0; w100 = wx1*wy0*wz0
        w010 = wx0*wy1*wz0; w110 = wx1*wy1*wz0
        w001 = wx0*wy0*wz1; w101 = wx1*wy0*wz1
        w011 = wx0*wy1*wz1; w111 = wx1*wy1*wz1
        weights = np.array([w000, w100, w010, w110, w001, w101, w011, w111])
        densities[i] = np.dot(weights, neighbors[:, 0])

        # Interpolate SH Coefficients
        sh_coeffs = neighbors[:, 1:].reshape(8, 3, 9)
        interp_sh = np.einsum('n,ncm->cm', weights, sh_coeffs)

        # Evaluate Color
        colors[i, 0] = np.dot(interp_sh[0, :], Y_d)
        colors[i, 1] = np.dot(interp_sh[1, :], Y_d)
        colors[i, 2] = np.dot(interp_sh[2, :], Y_d)

    return densities, colors

def compute_sh_basis_degree_2(direction):
    x, y, z = direction
    y0 = 1.0 / np.sqrt(4 * np.pi)
    y1 = np.sqrt(3.0 / (4 * np.pi)) * z
    y2 = np.sqrt(3.0 / (4 * np.pi)) * x
    y3 = np.sqrt(3.0 / (4 * np.pi)) * y
    y4 = np.sqrt(15.0 / (4 * np.pi)) * x * z
    y5 = np.sqrt(15.0 / (4 * np.pi)) * y * z
    y6 = np.sqrt(5.0 / (16 * np.pi)) * (3 * z**2 - 1)
    y7 = np.sqrt(15.0 / (4 * np.pi)) * (x**2 - y**2)
    y8 = np.sqrt(15.0 / (4 * np.pi)) * 2 * x * y
    return np.array([y0, y1, y2, y3, y4, y5, y6, y7, y8])
```

## Subtopics

### [Unbounded Scene Handling (NDC and Background Model)](1391-unbounded-scene-handling-ndc-and-background-model.md)
Extends Plenoxels to unbounded scenes using NDC for forward-facing views or Multisphere Images for 360° scenes. Choose this when rendering outside the bounded voxel grid.

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Scales linearly with the number of active voxels. Each voxel stores 28 floats (1 density + 27 SH coefficients) [S1][S2, unofficial].
*   **Time:** Per sample point, the cost is dominated by the lookup of 8 neighbors and the dot product of 9-element vectors [G].

**Measured Performance:**
*   On 8 NeRF synthetic scenes, Trilinear Plenoxels at $128^3$ resolution achieves PSNR 28.46, SSIM 0.926, LPIPS 0.100 [S1][S2, unofficial].
*   Trilinear at $256^3$ achieves PSNR 30.57, SSIM 0.950, LPIPS 0.065 [S1][S2, unofficial].
*   Nearest Neighbor at $256^3$ achieves PSNR 27.17, SSIM 0.914, LPIPS 0.119 [S1][S2, unofficial].
*   Nearest Neighbor at $128^3$ achieves PSNR 23.73, SSIM 0.866, LPIPS 0.176 [S1][S2, unofficial].
*   Trilinear interpolation at $128^3$ outperforms Nearest Neighbor at $256^3$ [S1][S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Increases effective resolution by representing sub-voxel variations; produces a continuous function approximation critical for successful optimization; more stable with respect to learning rate variations than nearest neighbor [S1][S2, unofficial].
*   **Limitations:** Tricubic interpolation, while smoother, is computationally expensive with negligible quality gain [S1].

**When to Use:**
*   Use when optimizing a radiance field representation and stability/convergence is a concern [S1].
*   Use when higher effective resolution is needed without increasing the grid size significantly [S1].

## Background
Plenoxels were introduced as a sparse voxel-based alternative to Neural Radiance Fields (NeRF) [S1][S2, unofficial]. The method was developed to eliminate the need for neural networks in radiance field representation [S1][S2, unofficial]. It builds on the concept of PlenOctrees but uses a regular grid with trilinear interpolation to define a continuous plenoptic function, contrasting with PlenOctrees which assumes constant values inside each voxel [S1][S2, unofficial]. The trilinear interpolation of SH coefficients is a key innovation of Plenoxels [S1][S2, unofficial].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)
