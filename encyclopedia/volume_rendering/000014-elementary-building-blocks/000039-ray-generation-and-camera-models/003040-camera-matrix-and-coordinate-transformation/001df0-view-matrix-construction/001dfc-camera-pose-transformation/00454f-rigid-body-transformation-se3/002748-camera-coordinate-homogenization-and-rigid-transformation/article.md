# Camera Coordinate Homogenization and Rigid Transformation

Also called: Homogenize and Transform Points/Vectors, Rigid Body Transformation via Homogeneous Coordinates

## Overview
This method applies a rigid body transformation from the Special Euclidean group $SE(3)$ to 3D points and vectors by embedding them into homogeneous coordinates and multiplying by a $4 \times 4$ transformation matrix [G]. It solves the problem of combining rotation and translation into a single linear operation, ensuring that points are translated while vectors are rotated only [G]. It builds on [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md) by providing the specific computational steps for coordinate embedding and matrix application [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A batch of 3D points $P \in \mathbb{R}^{N \times 3}$ or vectors $V \in \mathbb{R}^{N \times 3}$, and a rigid transformation matrix $T \in \mathbb{R}^{4 \times 4}$ defined as $T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$, where $R \in SO(3)$ and $t \in \mathbb{R}^3$ [G].
*   **Outputs:** Transformed points $P' \in \mathbb{R}^{N \times 3}$ or vectors $V' \in \mathbb{R}^{N \times 3}$ [G].

**Data Structures:**
*   **Homogeneous Coordinates:** For points, a column of ones is appended to the last dimension, resulting in shape $(N, 4)$ with $w=1$ [S1, unofficial]. For vectors, a column of zeros is appended, resulting in shape $(N, 4)$ with $w=0$ [S1, unofficial].

**Steps:**
1.  **Homogenize Points:** Append a 1 to the last coordinate of each point $p_i = [x, y, z]^T$ to form $p_{h,i} = [x, y, z, 1]^T$ [S1, unofficial].
2.  **Homogenize Vectors:** Append a 0 to the last coordinate of each vector $v_i = [x, y, z]^T$ to form $v_{h,i} = [x, y, z, 0]^T$ [S1, unofficial].
3.  **Apply Transformation:** Multiply the homogeneous coordinates by the transformation matrix $T$ [G]. For a batch of points/vectors, this is computed as $result_h = T \cdot coords_h$ [G]. In implementation, this is done via tensor contraction to handle batched inputs efficiently: `einsum(transformation, homogeneous_coordinates, "... i j, ... j -> ... i")` [S1, unofficial].
4.  **De-homogenize:** Extract the first three components of the result [G]. For points, the result is $[x', y', z']^T$ [G]. For vectors, the result is $[x', y', z']^T$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_rigid(coords_batch, transformation_matrix, is_point=True):
    # coords_batch: sequence of 3D points/vectors, each shape (3,)
    # transformation_matrix: 4x4 matrix, shape (4, 4)
    # Returns transformed coordinates of shape (..., 3)
    
    # Step 1: Homogenize
    w = 1.0 if is_point else 0.0
    results = []
    for coords in coords_batch:
        homogeneous = [coords[0], coords[1], coords[2], w]
        
        # Step 2: Apply transformation via matrix multiplication
        # Matches einsum("...ij,...j->...i", T, coords_h)
        transformed = [0.0] * 4
        for i in range(4):
            for j in range(4):
                transformed[i] += transformation_matrix[i][j] * homogeneous[j]
                
        # Step 3: De-homogenize
        results.append([transformed[0], transformed[1], transformed[2]])
    return results
```

**Parameters:**
*   `is_point`: Determines the homogeneous coordinate $w$, with typical values of `True` for camera origins (points) and `False` for camera directions (vectors) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors in $R$ can cause it to drift from orthogonality, requiring renormalization if $R$ is updated iteratively [G].
*   **Degenerate Input:** Input tensors must have the correct shape $(..., 3)$ before homogenization to avoid indexing errors [G].

## Subtopics

### [3D Coordinate Transformation (Translation + Rotation)](6721-3d-coordinate-transformation-translation-rotation.md)
Applies a rigid body transformation to 3D points using explicit $3 \times 3$ rotation matrices and a translation vector, explicitly avoiding $4 \times 4$ homogeneous matrices. It sets itself apart by preserving explicit control over the transformation order. Choose it when avoiding homogeneous coordinate overhead is preferred.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Not given in the sources. [G]
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]

## Background
This method implements the computational steps for homogeneous coordinate embedding and matrix application as used in the referenced codebase [S1, unofficial].

## Sources
[S1] dcharatan/pixelsplat, https://github.com/dcharatan/pixelsplat, fetched 2026-10-27 (unofficial)
