# Homogeneous Coordinate Transformation

Also called: Homogeneous Transformation, Homogenization

## Overview
Homogeneous Coordinate Transformation maps points, origins, and directions between coordinate systems (e.g., world to object space) by embedding 3D coordinates into 4D homogeneous vectors and applying $4 \times 4$ matrices [S1, unofficial]. It sets itself apart from sibling methods like [NDC Ray Transformation](905-ndc-ray-transformation.md) by handling general affine mappings of geometry and ray parameters rather than projecting to a canonical normalized cube.

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D points $\mathbf{p} = (x, y, z)$ or directions $\mathbf{d} = (d_x, d_y, d_z)$, and a $4 \times 4$ transformation matrix $M$ [S1, unofficial].
*   **Output:** Transformed 3D coordinates $\mathbf{p}'$ or $\mathbf{d}'$ [S1, unofficial].

**Data Structures:**
*   **Homogeneous Vector:** A 4-element vector $\mathbf{v}_h = (x, y, z, w)$ [S1, unofficial].
    *   For points and ray origins: $w = 1.0$ [S1, unofficial].
    *   For directions and vectors: $w = 0.0$ [S1, unofficial].
*   **Transformation Matrix:** A $4 \times 4$ matrix $M$ representing an affine transformation [G].

**Steps:**
1.  **Homogenization:** Convert the 3D input into a 4D homogeneous vector by appending $w = 1.0$ for points/origins or $w = 0.0$ for directions [S1, unofficial].
2.  **Matrix Multiplication:** Compute the product $\mathbf{v}'_h = M \times \mathbf{v}_h$ [S1, unofficial].
3.  **De-homogenization:** Extract the first three components $(x', y', z')$ as the result [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_homogeneous(points_or_directions: list, matrix: list, is_direction: bool = False) -> list:
    """
    Transform 3D points or directions using a 4x4 homogeneous matrix.
    
    Args:
        points_or_directions: List of 3D coordinates [(x,y,z), ...].
        matrix: 4x4 transformation matrix [[m00, m01, m02, m03], [m10, ...], [m20, ...], [m30, ...]].
        is_direction: If True, treats input as vectors (w=0); if False, as points (w=1).
        
    Returns:
        List of transformed 3D coordinates.
    """
    result = []
    w = 0.0 if is_direction else 1.0
    
    for p in points_or_directions:
        # 1. Homogenization
        v_h = [p[0], p[1], p[2], w]
        
        # 2. Matrix Multiplication
        v_prime_h = [
            matrix[0][0]*v_h[0] + matrix[0][1]*v_h[1] + matrix[0][2]*v_h[2] + matrix[0][3]*v_h[3],
            matrix[1][0]*v_h[0] + matrix[1][1]*v_h[1] + matrix[1][2]*v_h[2] + matrix[1][3]*v_h[3],
            matrix[2][0]*v_h[0] + matrix[2][1]*v_h[1] + matrix[2][2]*v_h[2] + matrix[2][3]*v_h[3],
            matrix[3][0]*v_h[0] + matrix[3][1]*v_h[1] + matrix[3][2]*v_h[2] + matrix[3][3]*v_h[3]
        ]
        
        # 3. De-homogenization
        result.append([v_prime_h[0], v_prime_h[1], v_prime_h[2]])
        
    return result
```

**Parameters:**
*   **Matrix Inversion:** To transform from object space to world space, multiply by the inverse transformation matrix $M^{-1}$ instead of $M$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Direction vs. Point:** Failing to set $w=0$ for directions causes translation to incorrectly affect the direction vector [S1, unofficial].
*   **Degenerate Input:** Ensure the input array is not empty and the matrix is valid (non-singular if inversion is required) [G].

## Subtopics

### [Coordinate Transformations](22961-coordinate-transformations.md)
Coordinate transformations are deterministic functions $\boldsymbol{\gamma}_i : \mathbb{R}^D \rightarrow \mathbb{R}^{F_i}$ that map input spatial coordinates to a transformed domain before evaluation by factor fields. They solve the problem of defining the geometric relationship between the input space and the basis functions or feature grids, enabling the reuse of basis patterns across different locations and scales. What sets them apart from sibling methods is their role as a pre-processing step within the Factor Fields framework; unlike [Homogeneous Coordinate Transformation](21412-homogeneous-coordinate-transformation.md) which handles camera-to-world projection, coordinate transformations here handle the internal mapping for neural representation factors, such as positional encoding or hash lookups.

### Homogeneous Texture Mapping
#### definition
A technique that projects texture coordinates into homogeneous space to correctly handle perspective distortion and non-linear stretching during zoom operations, ensuring accurate interpolation across warped surfaces [S2].

#### step
1. Compute affine texture coordinates for the zoom region [S2].
2. Project these coordinates into homogeneous space by appending a weight component ($w$) equal to the zoom factor or depth-dependent value [S2].
3. Perform perspective division (divide $x, y, z$ by $w$) during rasterization or ray marching to recover correct interpolated texture coordinates [S2].
4. Sample the volume texture using the corrected coordinates [S2].

#### pitfall
Affine texture mapping causes incorrect interpolation when the zoom region is stretched non-uniformly (e.g., in perspective or trapezoidal mappings) [S2]. Homogeneous projection fixes this by applying perspective-correct division [S2].

## Operating characteristics

## Background
Homogeneous coordinates were introduced by Julius Plücker in the 19th century for projective geometry [G]. In computer graphics, they became standard for representing affine transformations in a unified matrix form, allowing translation to be composed with rotation and scaling.

## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
[S2] A magnification lens for interactive volume visualization, https://doi.org/10.1109/pccga.2001.962877, fetched 2026-10-26
