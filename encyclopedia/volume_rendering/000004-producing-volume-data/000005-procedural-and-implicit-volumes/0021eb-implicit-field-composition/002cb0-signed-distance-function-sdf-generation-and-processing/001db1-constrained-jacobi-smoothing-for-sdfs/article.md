# Constrained Jacobi Smoothing for SDFs

Also called: Constrained Jacobi Smoothing for Signed Distance Functions, constrained smoothing, energy minimization via Jacobi iteration

## Overview
Constrained Jacobi Smoothing converts a binary volume into a smooth signed distance function (SDF) by minimizing an energy functional using Jacobi iteration, subject to constraints that preserve the binary topology [S1, unofficial]. Unlike Gaussian smoothing, which may alter topology and does not guarantee a signed distance function, this method preserves the exact sign of the level set and produces a valid SDF [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 2D or 3D binary array $B$ (values typically 0 and 1, or boolean) [S1, unofficial].
- Output: A 2D or 3D array $d$ of float64 values representing the signed distance function [S1, unofficial].
- Parameters: `max_iters` (default 500), `jacobi_weight` (default 0.5) [S1, unofficial].

**Data Structures**
- **Jacobi Stencil ($J$)**: A convolution kernel [S1, unofficial].
  - For 2D: The exact layout is not specified in the sources [S1, unofficial].
  - For 3D: A $5 \times 5 \times 5$ float64 array [S1, unofficial]. Center at $(0,0,0)$ is $-4$ [S1, unofficial]. Neighbors at distance 1 along axes (e.g., $(\pm 1, 0, 0)$) are $-4$ [S1, unofficial]. Neighbors at distance 1 along two axes (face diagonals, e.g., $(\pm 1, \pm 1, 0)$) are $1$ [S1, unofficial]. All other entries are $0$ [S1, unofficial].
- **Scaling Factors**: $D_{2D} = 1/12$, $D_{3D} = 1/18$ [S1, unofficial].

**Algorithm Steps**
1. **Initial SDF Construction**: Convert the binary input $B$ to an initial signed distance field $d_{init}$ [S1, unofficial]. Set positive values to 1.0 and others to 0.0, compute the Euclidean distance transform (EDT) for positive regions, subtract 0.5, and negate the distance transform for negative regions, adding 0.5 [S1, unofficial].
2. **Constraint Initialization**: Compute bounds for the Jacobi iteration to preserve topology [S1, unofficial]. For each voxel $\mathbf{x}$, if $d_{init}[\mathbf{x}] < 0$, set $upper[\mathbf{x}] = d_{init}[\mathbf{x}]$ and $lower[\mathbf{x}] = -\infty$; otherwise, set $upper[\mathbf{x}] = \infty$ and $lower[\mathbf{x}] = d_{init}[\mathbf{x}]$ [S1, unofficial].
3. **Clamp Bounds**: If $|upper[\mathbf{x}]| < 1$, set $upper[\mathbf{x}] = 0$; if $|lower[\mathbf{x}]| < 1$, set $lower[\mathbf{x}] = 0$ [S1, unofficial].
4. **Iterative Smoothing**: Iterate up to `max_iters` times [S1, unofficial]. Compute residual $r$ by convolving the current array with the Jacobi stencil ($J_{2D}$ or $J_{3D}$) using nearest-neighbor padding [S1, unofficial]. Compute update $\Delta d = -D_{dim} \cdot r$ [S1, unofficial]. Update $d$ using weighted average: $d \leftarrow \text{jacobi\_weight} \cdot \Delta d + (1 - \text{jacobi\_weight}) \cdot d$ [S1, unofficial].
5. **Apply Constraints**: Clamp $d$ to be at least $lower$ and at most $upper$ after each update [S1, unofficial].

**Edge Cases and Pitfalls**
- The method requires 2D or 3D input arrays; 1D or 4D+ arrays raise a ValueError [S1, unofficial].
- The EDT step is a standard operation not detailed in the sources [G].
- Boundary handling uses nearest-neighbor extension during convolution [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def constrained_jacobi_smoothing(binary_volume, max_iters=500, jacobi_weight=0.5):
    if binary_volume.ndim not in (2, 3):
        raise ValueError("Input must be 2D or 3D array.")
    dim = binary_volume.ndim
    shape = binary_volume.shape

    # Step 1: Initial SDF Construction
    pos_mask = (binary_volume > 0).astype(float)
    # Standard Euclidean Distance Transform implementation [G]
    dist_pos = compute_edt(pos_mask)
    sdf = dist_pos - 0.5
    neg_mask = 1.0 - pos_mask
    dist_neg = compute_edt(neg_mask)
    sdf = np.where(pos_mask > 0, sdf, -dist_neg + 0.5)

    # Step 2 & 3: Constraint Initialization and Clamping
    upper_bound = np.full(shape, np.inf)
    lower_bound = np.full(shape, -np.inf)
    mask_neg = sdf < 0
    upper_bound[mask_neg] = sdf[mask_neg]
    mask_pos = sdf >= 0
    lower_bound[mask_pos] = sdf[mask_pos]
    upper_bound[np.abs(upper_bound) < 1] = 0.0
    lower_bound[np.abs(lower_bound) < 1] = 0.0

    # Step 4: Define Stencil and Scaling
    if dim == 2:
        jacobi_d = 1.0 / 12.0
        # 2D stencil layout not given in sources [S1, unofficial]
        stencil = np.zeros((3, 3))
    else:
        jacobi_d = 1.0 / 18.0
        stencil = np.zeros((5, 5, 5))
        center = (2, 2, 2)
        stencil[center] = -4
        for axis in range(3):
            idx = [2, 2, 2]
            idx[axis] = 1
            stencil[tuple(idx)] = -4
            idx[axis] = 3
            stencil[tuple(idx)] = -4
        for a in range(3):
            for b in range(a + 1, 3):
                for da in [-1, 1]:
                    for db in [-1, 1]:
                        idx = [2, 2, 2]
                        idx[a] += da
                        idx[b] += db
                        stencil[tuple(idx)] = 1

    current_sdf = sdf.copy()

    # Step 4 & 5: Iterative Smoothing with Constraints
    for _ in range(max_iters):
        residual = convolve(current_sdf, stencil, mode='nearest')
        update = -jacobi_d * residual
        next_sdf = jacobi_weight * update + (1.0 - jacobi_weight) * current_sdf
        next_sdf = np.maximum(lower_bound, np.minimum(upper_bound, next_sdf))
        current_sdf = next_sdf

    return current_sdf

def compute_edt(mask):
    # Standard Euclidean Distance Transform implementation [G]
    # Computes distance to nearest zero for each voxel
    pass

def convolve(arr, stencil, mode='nearest'):
    # Manual convolution with nearest padding
    pad_sizes = [s // 2 for s in stencil.shape]
    pad_widths = [(p, p) for p in pad_sizes]
    padded = np.pad(arr, pad_widths, mode='edge')
    out = np.zeros_like(arr)
    for idx in np.ndindex(arr.shape):
        val = 0.0
        for stencil_idx in np.ndindex(stencil.shape):
            val += stencil[stencil_idx] * padded[tuple(i + s for i, s in zip(idx, pad_sizes))]
        out[idx] = val
    return out
```

## Operating characteristics
- Time complexity: Not specified in the sources [S1, unofficial].
- Memory complexity: Not specified in the sources [S1, unofficial].
- Performance: Iteration count defaults to 500, with a fixed weight of 0.5 and scaling factors of 1/12 (2D) or 1/18 (3D) [S1, unofficial].
- Strengths: Preserves exact binary topology (sign of the level set) and produces a valid SDF, whereas Gaussian smoothing may alter the topology and does not guarantee a signed distance function [S1, unofficial].
- Limitations: Requires strictly 2D or 3D input arrays; 1D or 4D+ arrays raise a ValueError [S1, unofficial].
- When to use: When converting binary volumes to SDFs while strictly preserving topology [S1, unofficial].
- When not to use: For input arrays with dimensions other than 2 or 3 [S1, unofficial].

## Background
- Origin: Not specified in the sources [S1, unofficial].
- History: Not specified in the sources [S1, unofficial].
- Usage: Applied to convert binary volumes into smooth signed distance functions via energy minimization [S1, unofficial].

## Sources
[S1] pmneila/PyMCubes, https://github.com/pmneila/PyMCubes, fetched 2026-10-26 (unofficial)
