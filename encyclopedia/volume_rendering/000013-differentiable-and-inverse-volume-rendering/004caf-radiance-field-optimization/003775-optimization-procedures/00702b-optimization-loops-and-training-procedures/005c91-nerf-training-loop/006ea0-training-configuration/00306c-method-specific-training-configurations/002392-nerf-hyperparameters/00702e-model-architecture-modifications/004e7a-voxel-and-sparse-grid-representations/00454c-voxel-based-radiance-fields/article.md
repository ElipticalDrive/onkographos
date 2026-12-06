# Voxel-based Radiance Fields

Also called: Voxel NeRF, Voxel Radiance Fields

## Overview
Voxel-based Radiance Fields replace the multi-layer perceptron (MLP) decoder of standard Neural Radiance Fields with structured voxel grids to store volume density and spherical harmonic (SH) coefficients, enabling real-time volume rendering by eliminating heavy feed-forward neural computations [S1]. Unlike MLP-based NeRF which requires evaluating fully-connected layers for every sample point, this method computes color directly from interpolated grid values, offering a memory-efficient framework that limits learnable parameters to the voxel grid values [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D spatial location $\mathbf{X}_k$ and a viewing direction $\mathbf{d}$ for the $k$-th sample point on a ray [S1].
*   **Output:** Volume density $\sigma_k$ and view-dependent color $\mathbf{c}_k$ [S1].

**Data Structures:**
The representation consists of two distinct voxel grids [S1]:
1.  **Density Grid ($G_\sigma$):** Maps $\mathbb{R}^3 \rightarrow \mathbb{R}$ and stores scalar volume density values [S1].
2.  **SH Coefficient Grid ($G_{sh}$):** Maps $\mathbb{R}^3 \rightarrow \mathbb{R}^{9 \times 3}$ and stores degree 2 spherical harmonic coefficients for RGB color [S1]. Each spatial location holds a vector of 9 coefficients per color channel (R, G, B), totaling 27 values per voxel [S1].

**Method Steps:**
1.  **Density Retrieval:** For a query point $\mathbf{X}_k$, perform trilinear interpolation using the values from the nearest 8 voxels in $G_\sigma$ to obtain the volume density $\sigma_k$ [S1].
2.  **SH Coefficient Retrieval:** For the same query point $\mathbf{X}_k$, perform trilinear interpolation using the values from the nearest 8 voxels in $G_{sh}$ to obtain a vector of SH coefficients $\mathbf{v}_k$ [S1].
3.  **Direction Mapping:** Map the viewing direction $\mathbf{d}$ to a 9-dimensional vector $S(\mathbf{d})$ using the degree 2 spherical harmonic basis functions [S1].
4.  **Color Computation:** Compute the color $\mathbf{c}_k$ by taking the dot product of the SH direction vector and the interpolated coefficients [S1].

**Formulas:**
The volume density $\sigma_k$ at sample point $\mathbf{X}_k$ is defined as [S1]:
$$
\sigma_k = \mathcal{G}_\sigma(\mathbf{X}_k)
$$
where $\mathcal{G}_\sigma$ denotes trilinear interpolation from the nearest 8 voxels in $G_\sigma$ [S1].

The color $\mathbf{c}_k$ is defined as [S1]:
$$
\mathbf{c}_k = S(\mathbf{d})^\intercal \cdot \mathcal{G}_{sh}(\mathbf{X}_k)
$$
where:
*   $\mathbf{c}_k$ is the resulting RGB color vector [S1].
*   $\mathbf{d}$ is the viewing direction [S1].
*   $S(\mathbf{d})$ is the SH function mapping direction $\mathbf{d}$ to $\mathbb{R}^9$ [S1].
*   $\mathcal{G}_{sh}(\mathbf{X}_k)$ is the trilinearly interpolated vector of SH coefficients from the nearest 8 voxels in $G_{sh}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_radiance_field_query(X_k, d, G_sigma, G_sh):
    """
    Query voxel-based radiance field for density and color.
    
    Args:
        X_k: 3D spatial coordinate (float[3])
        d: Viewing direction vector (float[3])
        G_sigma: Density grid, shape [D, D, D], stores scalar density
        G_sh: SH coefficient grid, shape [D, D, D, 27], stores degree-2 SH coeffs for RGB
        
    Returns:
        sigma: Volume density (float)
        c: RGB color (float[3])
    """
    # 1. Retrieve density via trilinear interpolation
    sigma = trilinear_interpolate(G_sigma, X_k)
    
    # 2. Retrieve SH coefficients via trilinear interpolation
    sh_coeffs = trilinear_interpolate(G_sh, X_k)
    
    # 3. Map direction to SH basis vector [G]
    sh_basis = evaluate_sh_basis(d, degree=2)
    
    # 4. Compute color by dot product per channel
    sh_coeffs_r = sh_coeffs[0:9]
    sh_coeffs_g = sh_coeffs[9:18]
    sh_coeffs_b = sh_coeffs[18:27]
    
    r = sum(a * b for a, b in zip(sh_basis, sh_coeffs_r))
    g = sum(a * b for a, b in zip(sh_basis, sh_coeffs_g))
    b = sum(a * b for a, b in zip(sh_basis, sh_coeffs_b))
    
    c = [r, g, b]
    
    return sigma, c

def trilinear_interpolate(grid, point):
    """
    Perform trilinear interpolation on a 3D or 4D grid.
    grid: N-dimensional array-like object
    point: 3D coordinate in continuous space
    """
    x, y, z = point
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    
    # Handle boundary clamping [G]
    ix = max(0, min(ix, grid.shape[0] - 2))
    iy = max(0, min(iy, grid.shape[1] - 2))
    iz = max(0, min(iz, grid.shape[2] - 2))
    
    # Extract 8 corners. grid may be 3D (scalars) or 4D (vectors).
    v000 = grid[ix, iy, iz]
    v100 = grid[ix + 1, iy, iz]
    v010 = grid[ix, iy + 1, iz]
    v110 = grid[ix + 1, iy + 1, iz]
    v001 = grid[ix, iy, iz + 1]
    v101 = grid[ix + 1, iy, iz + 1]
    v011 = grid[ix, iy + 1, iz + 1]
    v111 = grid[ix + 1, iy + 1, iz + 1]
    
    # Interpolate along x
    v00 = lerp(v000, v100, fx)
    v01 = lerp(v010, v110, fx)
    v10 = lerp(v001, v101, fx)
    v11 = lerp(v011, v111, fx)
    
    # Interpolate along y
    v0 = lerp(v00, v01, fy)
    v1 = lerp(v10, v11, fy)
    
    # Interpolate along z
    result = lerp(v0, v1, fz)
    
    return result

def lerp(a, b, t):
    if isinstance(a, (list, tuple)):
        return [x + t * (y - x) for x, y in zip(a, b)]
    return a + t * (b - a)

def evaluate_sh_basis(d, degree):
    """
    Evaluate spherical harmonic basis functions for a direction d.
    Returns a list of size (degree+1)^2.
    For degree 2, size is 9. [G]
    """
    norm = (d[0]**2 + d[1]**2 + d[2]**2)**0.5
    x, y, z = d[0]/norm, d[1]/norm, d[2]/norm
    
    y0 = 0.282096
    y1 = 0.488603 * y
    y2 = 0.488603 * z
    y3 = 0.488603 * x
    y4 = 1.092548 * x * y
    y5 = 1.092548 * y * z
    y6 = 0.315392 * (3 * z**2 - 1)
    y7 = 1.092548 * x * z
    y8 = 0.546274 * (x**2 - y**2)
    
    return [y0, y1, y2, y3, y4, y5, y6, y7, y8]
```

**Parameters:**
*   **Grid Resolution:** Not given in the sources.
*   **SH Degree:** 2 [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** Trilinear interpolation requires handling points outside the grid bounds. Standard practice clamps coordinates or uses padding, but specific boundary handling is not detailed in the source [G].
*   **Precision:** Trilinear interpolation is differentiable, allowing gradient flow through the grid for training [S1].

## Subtopics

### Sparse Voxel Variants
Uses coarse-to-fine sparse voxel reconstruction combined with pruning strategies to further enhance memory efficiency during training [S1].

### Neural Multi-View Image Reconstruction with Hash Encoding (Sibling)
Uses hash tables instead of structured grids for spatial indexing [G]. Link: [Neural Multi-View Image Reconstruction with Hash Encoding](13013-neural-multi-view-image-reconstruction-with-hash-encoding.md).

### G-NeLF (Sibling)
Incorporates geometric constraints into the radiance field optimization [G]. Link: [G-NeLF](13480-g-nelf.md).

### SCALAR-NeRF (Sibling)
Focuses on scalar field representations for specific optimization properties [G]. Link: [SCALAR-NeRF](14267-scalar-nerf.md).

### TriDF (Sibling)
Utilizes tri-plane representations, which are a compressed form of 3D feature storage [G]. Link: [TriDF](14761-tridf.md).

### Tile and Slide Framework (Sibling)
Processes the scene in tiles to manage memory [G]. Link: [Tile and Slide Framework](15219-tile-and-slide-framework.md).

## Operating characteristics
*   **Time Complexity:** Rendering is significantly faster than MLP-based NeRF because it eliminates the feed-forward neural network computation [S1].
*   **Memory Complexity:** Memory usage is proportional to the number of voxels, with the density grid requiring 1 value per voxel and the SH grid requiring 27 values per voxel (degree 2, 3 channels) [S1].
*   **Performance:** Achieves real-time volume rendering [S1].
*   **Strengths:** Memory-efficient framework; limits learnable parameters to grid values; enables real-time rendering by avoiding heavy MLP computations [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When real-time rendering is required and memory efficiency is critical [S1].
*   **When not to use:** Not given in the sources.

## Background
Voxel-based Radiance Fields were introduced as an optimization of NeRF to address the computational bottleneck of MLP-based decoders [S1]. The method was notably applied in ExBluRF for efficient radiance field optimization in the presence of extreme motion blur [S1]. By replacing the MLP with voxel grids, the approach leverages differentiable volume rendering while achieving real-time performance through direct grid lookups and interpolation [S1].

## Sources
[S1] ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images, https://arxiv.org/abs/2309.08957v3, fetched 2026-10-27
