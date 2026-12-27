# Hartley-Hartley Tangent Vector Formula

Also called: HH formula, HH technique, Householder (HH) Formula, Householder formula for tangential vector orthogonalization, Householder transformation

## Overview
The Hartley-Hartley (HH) Tangent Vector Formula computes tangent and bitangent vectors from a given surface normal vector using Householder reflections [S1]. It builds on [Weyrich et al. Splat Extent Calculation](1440-weyrich-et-al-splat-extent-calculation.md) by providing the local orthonormal reference frame required for splat orientation in point cloud rendering without requiring neighborhood data [S1]. Unlike the Covariance Matrix (CM) technique, which is shape-aware and rotationally invariant, HH is non-shape aware and extrinsic, meaning stroke directions depend on the embedding space rather than the point cloud shape [S1]. It is chosen when computational efficiency is prioritized over local geometric coherence, particularly for noisy, under-sampled, or sparse data where CM fails [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A unit normal vector $\mathbf{n} = [n_x, n_y, n_z]^T$ [S1].
*   **Output:** A tangent vector $\mathbf{t}$ and a bitangent (binormal) vector $\mathbf{b}$, such that $\{\mathbf{n}, \mathbf{t}, \mathbf{b}\}$ form an orthonormal basis [S1].

**Data Structures:**
*   The vectors are represented as 3-component floating-point arrays [G].
*   The calculation is performed in a geometry shader to avoid storing three extra vertices per point, which is more effective for large datasets [S1].

**Steps:**
1. Evaluate the sign of the first component of the normal vector, $n_x$ [S1].
2. Compute the tangent vector $\mathbf{t}$ using the conditional formula corresponding to the sign of $n_x$ [S1].
3. Compute the bitangent vector $\mathbf{b}$ using the conditional formula corresponding to the sign of $n_x$ [S1].

**Formulas:**
The source provides conditional component formulas derived from the collinearity and orthogonality conditions of the Householder matrix [S1]. The source's LaTeX is garbled, but the conditional logic based on $n_x$ ensures the resulting tangent vector formulas are continuous and smooth functions of the normal components [S1]. Reconstructed from the source's conditional structure:
If $n_x \ge 0$:
$$\mathbf{t} = \left[ -n_y,\ 1 - \frac{n_z^2}{n_y+1},\ -\frac{n_y n_z}{n_y+1} \right]^T$$
$$\mathbf{b} = \left[ -n_z,\ -\frac{n_y n_z}{n_y+1},\ 1 - \frac{n_y^2}{n_y+1} \right]^T$$
If $n_x < 0$:
$$\mathbf{t} = \left[ n_y,\ 1 + \frac{n_z^2}{n_y-1},\ \frac{n_y n_z}{n_y-1} \right]^T$$
$$\mathbf{b} = \left[ n_z,\ \frac{n_y n_z}{n_y-1},\ 1 + \frac{n_y^2}{n_y-1} \right]^T$$
The computational cost sums to 1 order operation, 3 summations/subtractions, 10–12 multiplications, and 1 division [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hh_tangent_bitangent(n_x, n_y, n_z):
    """
    Computes tangent and bitangent vectors from a unit normal vector
    using the Hartley-Hartley (Householder) formula.
    
    Args:
        n_x, n_y, n_z: Components of the unit normal vector n.
        
    Returns:
        t: Tangent vector [tx, ty, tz]
        b: Bitangent vector [bx, by, bz]
    """
    if n_x >= 0.0:
        denom = n_y + 1.0
        t = [-n_y, 1.0 - (n_z * n_z) / denom, -(n_y * n_z) / denom]
        b = [-n_z, -(n_y * n_z) / denom, 1.0 - (n_y * n_y) / denom]
    else:
        denom = n_y - 1.0
        t = [n_y, 1.0 + (n_z * n_z) / denom, (n_y * n_z) / denom]
        b = [n_z, (n_y * n_z) / denom, 1.0 + (n_y * n_y) / denom]
        
    return t, b
```

**Parameters:**
*   The calculation is performed in the geometry shader [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The formula is designed to be continuous and smooth in most of its domain [S1].
*   **Degenerate Input:** If the normal vector is zero, the method fails [G]. The source assumes unit normal vectors [S1].
*   **Assumption:** The advantage of real-time computation holds under the assumption that normal vectors have been estimated by a more efficient technique than the CM method [S1].

## Operating characteristics
*   **Time Complexity:** The HH formula calculations sum up to 1 order operation, 3 summations/subtractions, 10–12 multiplications, and 1 division [S1]. This is much less demanding than solving the eigenvalue problem for a 3x3 matrix required by the Covariance Matrix (CM) technique [S1].
*   **Memory Complexity:** It requires no additional storage for neighborhood data, unlike CM which needs neighboring points [S1]. It is performed in the geometry shader to avoid storing three extra vertices per point, which is more effective for large datasets [S1].
*   **Strengths:**
    *   Computationally cheap, allowing for real-time tangent computation [S1].
    *   Works with noisy, under-sampled, or sparse data with holes, where CM fails [S1].
    *   Applicable to diverse input types: depth maps, implicit surfaces, meshes, and point clouds [S1].
    *   Produces "virtual paint brush strokes" that flow smoothly and continuously, providing local and global coherence [S1].
*   **Limitations:**
    *   Non-shape aware: Tangent directions depend on the embedding space, not the local point cloud shape [S1].
    *   Extrinsic: Rotating the point cloud changes the stroke directions [S1].
    *   Uses an isotropic radius, ignoring local anisotropic density [S1].
    *   Not rotationally invariant [S2, unofficial].
    *   Always requires predefined splat dimensions as it does not produce eigenvalues for resizing [S2, unofficial].
*   **When to use:** Use when rendering noisy, sparse, or low-quality data, or when computational efficiency is critical and shape-aware orientation is not required [S1].
*   **When not to use:** Avoid when rotational invariance or shape-aware orientation is required, as HH depends on the embedding space [S1].

## Background
*   **Origin:** The method is described in "Stroke-based splatting: an efficient multi-resolution point cloud visualization technique" [S1]. It is based on the Householder formula for orthogonalization [S1].
*   **History:** The technique was compared to Eberly (EB), Square Plate (SQP), and Covariance Matrix (CM) techniques [S1]. It was chosen for its analyticity, continuity, and low computational cost [S1].
*   **Usage:** It is used in stroke-based splatting to provide virtual paint brush strokes that carry first-order differential information of the estimated surface normal plane [S1].

## Sources
[S1] Stroke-based splatting: an efficient multi-resolution point cloud visualization technique, https://doi.org/10.1007/s00371-017-1420-7, fetched 2026-10-26
[S2] To Splat Straight with Crooked Points: Rendering Noisy Meshes and Point Clouds using Coherent Tangent Vector Fields, https://doi.org/10.2312/egp.20211028, fetched 2026-10-26 (unofficial)
