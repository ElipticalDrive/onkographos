# Multi-Scale Tri-Plane Architecture

Also called: MSA, Multi-Scale Architecture, Multi-resolution Tri-Planes

## Overview
The Multi-Scale Tri-Plane Architecture (MSA) is a neural representation method that uses learnable feature planes at multiple resolutions to encode scene geometry and appearance, serving as an alternative to Self-Attention Convolution (SAC) for handling multi-frequency information [S1]. It differs from single-resolution tri-plane methods by explicitly constructing a hierarchy of planes to mimic frequency bands, allowing the network to capture details across different scales through feature concatenation [S1, S2].

## How it works
**Inputs:** A 3D point $\mathbf{x} \in \mathbb{R}^3$ and a set of learnable tri-planes at $L$ resolution levels [S2].
**Outputs:** A multi-scale feature vector $\mathbf{F}(\mathbf{x})$ [S2].

**Data Structures:**
The architecture maintains a set of $L$ independent tri-planes $\{P_l\}_{l=1}^L$ [S2]. Each tri-plane $P_l$ consists of three orthogonal 2D feature grids: $P_{xy}^l, P_{yz}^l, P_{zx}^l$ [S2].
*   **Resolution:** The baseline implementation uses four fixed resolution levels [S1]:
    *   Level 1 (Highest Frequency): $512 \times 512$ [S1]
    *   Level 2: $256 \times 256$ [S1]
    *   Level 3: $128 \times 128$ [S1]
    *   Level 4 (Lowest Frequency): $64 \times 64$ [S1]
*   **Feature Dimension:** Each level stores a feature vector of dimensionality $D$ after concatenating the three planes [S2].
*   **Layout:** The planes form a 3D cube centered at the origin $(0,0,0)$ [S2].

**Algorithm:**
1.  **Initialization:** Initialize $L$ tri-planes with learnable weights [S2].
2.  **Projection:** For a query point $\mathbf{x} = (x, y, z)$, project it onto the three orthogonal planes for each level $l$:
    *   $P_{xy}^l$: Project to $(x, y)$
    *   $P_{yz}^l$: Project to $(y, z)$
    *   $P_{zx}^l$: Project to $(z, x)$ [S2].
3.  **Interpolation:** Gather features from each plane using bilinear interpolation [S2]. Let $f_{xy}^l, f_{yz}^l, f_{zx}^l$ be the interpolated features from level $l$ [S2].
4.  **Concatenation:** Concatenate the features from the three planes for each level:
    $$ \mathbf{F}_l = \text{Concat}(f_{xy}^l, f_{yz}^l, f_{zx}^l) \in \mathbb{R}^{D} $$
5.  **Multi-Scale Aggregation:** Concatenate the original input coordinates $\mathbf{x}$ with the features from all $L$ levels to form the final feature vector [S2]:
    $$ \mathbf{F}(\mathbf{x}) = \text{Concat}(\mathbf{x}, \mathbf{F}_1, \mathbf{F}_2, \dots, \mathbf{F}_L) $$
    The resulting vector has length $3 + L \times D$ [S2].

**Parameters:**
*   $L$: Number of resolution levels. Typical value: 4 [S1].
*   $D$: Dimensionality of the feature vector per level (after concatenating 3 planes) [S2].
*   Resolutions: $512, 256, 128, 64$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_scale_tri_plane_forward(x, tri_planes):
    """
    x: Tensor of shape (N, 3), query points in world coordinates.
    tri_planes: List of L dictionaries, each containing 'xy', 'yz', 'zx' tensors.
                Each tensor is shape (H, W, D_per_plane).
    Returns: Tensor of shape (N, 3 + L * D)
    """
    L = len(tri_planes)
    features = [x]  # x is (N, 3)
    
    for l in range(L):
        plane_xy = tri_planes[l]['xy']
        plane_yz = tri_planes[l]['yz']
        plane_zx = tri_planes[l]['zx']
        
        H, W, D_per_plane = plane_xy.shape
        D = 3 * D_per_plane  # Total dimension per level as defined in [S2]
        
        # Normalize coordinates from [-1, 1] to [0, 1] for grid indexing [G]
        x_n = (x[:, 0] + 1.0) / 2.0
        y_n = (x[:, 1] + 1.0) / 2.0
        z_n = (x[:, 2] + 1.0) / 2.0
        
        # Clamp to grid bounds to handle out-of-bounds queries [G]
        x_n = clamp(x_n, 0.0, 1.0)
        y_n = clamp(y_n, 0.0, 1.0)
        z_n = clamp(z_n, 0.0, 1.0)
        
        # Project and sample using bilinear interpolation
        f_xy = bilinear_sample(plane_xy, x_n, y_n)
        f_yz = bilinear_sample(plane_yz, y_n, z_n)
        f_zx = bilinear_sample(plane_zx, z_n, x_n)
        
        # Concatenate features from 3 planes for this level
        f_level = concatenate([f_xy, f_yz, f_zx], axis=-1)
        
        features.append(f_level)
        
    return concatenate(features, axis=-1)

def bilinear_sample(grid, u, v):
    """
    grid: Tensor (H, W, C)
    u, v: Tensors (N,) in [0, 1]
    Returns: Tensor (N, C)
    """
    H, W, C = grid.shape
    # Map [0, 1] to grid indices [0, W-1] and [0, H-1]
    u_idx = u * (W - 1)
    v_idx = v * (H - 1)
    
    u0 = floor(u_idx)
    v0 = floor(v_idx)
    u1 = u0 + 1
    v1 = v0 + 1
    
    # Clamp indices to valid grid range
    u0 = clamp(u0, 0, W - 1)
    u1 = clamp(u1, 0, W - 1)
    v0 = clamp(v0, 0, H - 1)
    v1 = clamp(v1, 0, H - 1)
    
    # Bilinear interpolation weights
    w00 = (u1 - u_idx) * (v1 - v_idx)
    w10 = (u_idx - u0) * (v1 - v_idx)
    w01 = (u1 - u_idx) * (v_idx - v0)
    w11 = (u_idx - u0) * (v_idx - v0)
    
    # Gather and interpolate
    val = (w00[:, None] * grid[v0, u0] +
           w10[:, None] * grid[v0, u1] +
           w01[:, None] * grid[v1, u0] +
           w11[:, None] * grid[v1, u1])
    return val

def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def concatenate(tensors, axis=-1):
    # Standard tensor concatenation along the specified axis
    import torch
    return torch.cat(tensors, dim=axis)
```

**Edge Cases:**
*   **Discretization Discontinuities:** Single-resolution tri-planes suffer from discretization artifacts; multi-scale helps mitigate this by providing lower-frequency context [S1].

## Subtopics

### Multi-scale Tri-plane Encoding
A specific application of the architecture where the multi-scale tri-planes replace traditional frequency position encoding [S2]. It constructs a set of tri-planes $\{P_l\}_{l=1}^L$ and defines a position encoding function $E(\mathbf{x})$ that concatenates the input $\mathbf{x}$ with features from every level, forming $\mathbf{F}(\mathbf{x}) = (\mathbf{x}, \mathbf{F}_1, \dots, \mathbf{F}_L)$ [S2]. This provides explicit representation while guaranteeing different levels of detail [S2].

## Operating characteristics
*   **Memory Complexity:** Scales linearly with the number of levels $L$ and the square of the resolution [G].
*   **Performance:** In comparisons on the DTU dataset, the proposed method (PET-NeuS with SAC) outperformed the MSA baseline by 7% on average [S1]. The MSA was found to be less effective than Self-Attention Convolution (SAC) because the smoothing kernel in SAC handles noise influence more effectively [S1].
*   **Strengths:** Explicit multi-resolution representation; mimics frequency bands without complex attention mechanisms [S1].
*   **Limitations:** Less effective than SAC at suppressing noise interference; discretization discontinuities can still occur if not properly modulated (e.g., with positional encoding) [S1].

## Background
The Multi-Scale Tri-Plane Architecture was introduced as a baseline comparison in the PET-NeuS paper [S1] to evaluate the effectiveness of Self-Attention Convolution (SAC) [S1]. It was designed to mimic the multi-frequency bands of SAC using a multi-resolution data structure [S1]. The concept of using tri-planes for 3D representation was further developed in Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail [S2], which applied multi-scale tri-planes to replace traditional frequency position encoding for anti-aliasing purposes [S2].

## Sources
[S1] PET-NeuS: Positional Encoding Tri-Planes for Neural Surfaces, http://arxiv.org/abs/2305.05594v1, fetched 2026-10-27
[S2] Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail, https://doi.org/10.1145/3610548.3618197, fetched 2026-10-27
