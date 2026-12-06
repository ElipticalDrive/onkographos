# Local Volume Orientation Estimation

Also called: Local Rotation Estimation via Heuristic

## Overview
Local Volume Orientation Estimation is a heuristic method for computing the local rotation matrix of a point in a dynamic volume by analyzing its two nearest neighbors [S1]. It ensures that the estimated orientation transforms equivariantly with the input points [S1]. It differs from [Local Rotation Estimation via SVD](14864-local-rotation-estimation-via-svd.md) by using a direct geometric construction (cross products) rather than singular value decomposition, offering a computationally lighter alternative for establishing local coordinate frames [G].

## How it works
**Inputs and Outputs:**
*   **Input:** The positions of a central point $i$ and its two closest neighbors $j$ and $k$ at a specific time step [S1]. Let these positions be denoted as $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$ respectively, where $\mathbf{p}_1$ corresponds to point $i$ [S1].
*   **Output:** A $3 \times 3$ rotation matrix $\mathbf{T}$, where each row $\mathbf{T}_{m,\cdot}$ represents a basis vector of the local orientation frame [S1].

**Data Structures:**
*   Point positions: 3D vectors ($\mathbb{R}^3$) [S1].
*   Orientation Matrix: $3 \times 3$ matrix where rows are orthonormal basis vectors [S1].

**Steps:**
1.  **Neighbor Selection:** Identify the central point $i$ and its two closest neighbors $j$ and $k$ in the spatial neighborhood at the current time step [S1]. Assign $\mathbf{p}_1 = \text{pos}(i)$, $\mathbf{p}_2 = \text{pos}(j)$, $\mathbf{p}_3 = \text{pos}(k)$ [S1].
2.  **First Basis Vector ($\mathbf{T}_{1,\cdot}$):** Compute the normalized cross product of the normalized edge vectors $(\mathbf{p}_2 - \mathbf{p}_1)$ and $(\mathbf{p}_3 - \mathbf{p}_1)$ [S1].
    $$ \mathbf{T}_{1,\cdot} = \frac{\mathbf{p}_2 - \mathbf{p}_1}{\|\mathbf{p}_2 - \mathbf{p}_1\|_2} \times \frac{\mathbf{p}_3 - \mathbf{p}_1}{\|\mathbf{p}_3 - \mathbf{p}_1\|_2} $$
3.  **Second Basis Vector ($\mathbf{T}_{2,\cdot}$):** Compute the normalized vector from the central point $\mathbf{p}_1$ to the centroid of the triangle formed by $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$ [S1].
    $$ \mathbf{T}_{2,\cdot} = \frac{\frac{\mathbf{p}_1 + \mathbf{p}_2 + \mathbf{p}_3}{3} - \mathbf{p}_1}{\left\| \frac{\mathbf{p}_1 + \mathbf{p}_2 + \mathbf{p}_3}{3} - \mathbf{p}_1 \right\|_2} $$
4.  **Third Basis Vector ($\mathbf{T}_{3,\cdot}$):** Compute the cross product of the first two basis vectors to complete the orthonormal frame [S1].
    $$ \mathbf{T}_{3,\cdot} = \mathbf{T}_{1,\cdot} \times \mathbf{T}_{2,\cdot} $$
5.  **Matrix Assembly:** Construct the rotation matrix $\mathbf{T}$ by stacking the basis vectors as rows [S1].
    $$ \mathbf{T} = \begin{bmatrix} \mathbf{T}_{1,\cdot} \\ \mathbf{T}_{2,\cdot} \\ \mathbf{T}_{3,\cdot} \end{bmatrix} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_local_orientation(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    # Step 1: Compute edge vectors
    vec_12 = p2 - p1
    vec_13 = p3 - p1

    # Step 2: Compute T1 (Normalized cross product of normalized edges)
    norm_12 = np.linalg.norm(vec_12)
    norm_13 = np.linalg.norm(vec_13)

    # Guard against division by zero if points coincide [G]
    if norm_12 < 1e-8 or norm_13 < 1e-8:
        return np.eye(3)

    unit_12 = vec_12 / norm_12
    unit_13 = vec_13 / norm_13
    T1 = np.cross(unit_12, unit_13)

    # Step 3: Compute T2 (Vector from p1 to centroid, normalized)
    centroid = (p1 + p2 + p3) / 3.0
    vec_to_centroid = centroid - p1
    norm_centroid = np.linalg.norm(vec_to_centroid)

    if norm_centroid < 1e-8:
        return np.eye(3)

    T2 = vec_to_centroid / norm_centroid

    # Step 4: Compute T3 (Cross product of T1 and T2)
    T3 = np.cross(T1, T2)

    # Step 5: Assemble matrix
    T = np.stack([T1, T2, T3], axis=0)
    return T
```

**Parameters:**
*   Neighbor count: Fixed at 2 neighbors [S1].
*   Distance metric: Euclidean distance ($L_2$ norm) is implied by the normalization steps [S1].

**Edge Cases and Pitfalls:**
*   **Degeneracy:** If points $p_1, p_2, p_3$ are collinear or coincident, the cross products in Step 2 or Step 3 may yield zero vectors, leading to undefined orientations [S1]. The source notes that degenerate cases are not explicitly handled in the formulas, relying on the heuristic of finding "closest neighbors" which implies distinct points in typical usage [S1]. Implementers must add guards for zero-length vectors [G].
*   **Equivariance:** The method guarantees equivariance: if the input points are rotated by a matrix $R$, the resulting orientation matrix $\mathbf{T}$ rotates by $R$ as well ($\mathbf{T}' = R\mathbf{T}$) [S1].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per point, assuming neighbor lookup is pre-computed or provided [G]. The calculation involves a constant number of vector operations (subtractions, norms, cross products) [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per point [G].
*   **Strengths:** Computationally efficient compared to SVD-based methods [G]. It provides a robust local frame that respects the geometric structure of the point cloud neighborhood [G].
*   **Limitations:** Sensitive to the quality of neighbor selection [G]. If neighbors are not well-distributed or if the local geometry is flat (collinear points), the orientation estimate may be unstable [G]. It does not enforce a specific global consistency, relying on local geometry [G].
*   **When to use:** Suitable for real-time or resource-constrained dynamic volume rendering where full SVD decomposition is too expensive, and the local geometry is sufficiently non-degenerate [G].

## Background
The method was introduced in [S1] as a deformation basis component for non-rigid object reconstruction. It serves to handle non-rigid motion, specifically addressing artifacts arising from large rotations in dynamic scenes [S1]. The heuristic approach was chosen to provide an equivariant local coordinate frame without the computational overhead of more complex decomposition techniques [G].

## Sources
[S1] Neural Parametric Gaussians for Monocular Non-Rigid Object Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01019, fetched 2026-10-26
