# Rotation Transformation

Also called: Model Rotation

## Overview
Rotation Transformation is a geometric primitive that rotates a point, vector, or shape around a specified coordinate axis by a given angle [S1, unofficial][S2, unofficial][S3, unofficial]. In volume rendering pipelines, it constructs camera poses, aligns voxel data, or deforms Signed Distance Fields (SDFs) [G]. Unlike [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md), which combines rotation with translation, this method isolates the orientation component $R \in SO(3)$ [G]. It differs from [Quaternion Rotation](2302-quaternion-rotation.md) by operating directly on matrix algebra rather than quaternion algebra, and from [Twist](1722-twist.md) by applying a uniform angle to the entire object rather than a spatially varying one [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `coords`: A set of 3D points (positions or directions) to be transformed [S2, unofficial].
    *   `theta`: The rotation angle in radians [S2, unofficial].
    *   `axis`: The axis of rotation, specified as an integer index ($0$: x, $1$: y, $2$: z) [S1, unofficial] or a string ('x', 'y', 'z') [S2, unofficial].
*   **Outputs:**
    *   `rotated_coords`: The transformed coordinates [S2, unofficial].
    *   Alternatively, a $4 \times 4$ homogeneous rotation matrix $R$ [S1, unofficial][S4, unofficial].

**Data Structures:**
*   **Rotation Matrix ($R$):** A $4 \times 4$ homogeneous matrix where the top-left $3 \times 3$ submatrix contains the orthogonal rotation components, and the last row and column are $[0, 0, 0, 1]$ to support homogeneous coordinate arithmetic [G].

**Steps:**
1.  Initialize a $4 \times 4$ matrix `mat` with zeros [S1, unofficial].
2.  Map `axis` to index $i \in \{0, 1, 2\}$ [S1, unofficial]. Compute $j = (i + 1) \pmod 3$ and $k = (j + 1) \pmod 3$ [S1, unofficial].
3.  Set `mat[i][i] = 1`, `mat[j][j] = \cos(\theta)`, `mat[j][k] = -\sin(\theta)`, `mat[k][j] = \sin(\theta)`, `mat[k][k] = \cos(\theta)`, and set all other entries in rows and columns $i, j, k$ to $0$ [S1, unofficial].
4.  Apply transformation: For a point $p$, compute $p' = R p$ [G]. In homogeneous coordinates, $p'_h = R p_h$ [G].

**Formulas:**
For rotation around axis $i$ with angle $\theta$:
$$
R_{ii} = 1
$$
$$
R_{jj} = \cos\theta, \quad R_{jk} = -\sin\theta
$$
$$
R_{kj} = \sin\theta, \quad R_{kk} = \cos\theta
$$
All other $R_{mn}$ where $m,n \in \{i,j,k\}$ are $0$ [S1, unofficial].

**Specific Axis Matrices:**
*   **X-axis ($i=0, j=1, k=2$):**
    $$
    R_x = \begin{bmatrix}
    1 & 0 & 0 & 0 \\
    0 & \cos\theta & -\sin\theta & 0 \\
    0 & \sin\theta & \cos\theta & 0 \\
    0 & 0 & 0 & 1
    \end{bmatrix}
    $$
    [S4, unofficial]
*   **Y-axis ($i=1, j=2, k=0$):**
    $$
    R_y = \begin{bmatrix}
    \cos\theta & 0 & \sin\theta & 0 \\
    0 & 1 & 0 & 0 \\
    -\sin\theta & 0 & \cos\theta & 0 \\
    0 & 0 & 0 & 1
    \end{bmatrix}
    $$
    [S4, unofficial]
*   **Z-axis ($i=2, j=0, k=1$):**
    $$
    R_z = \begin{bmatrix}
    \cos\theta & -\sin\theta & 0 & 0 \\
    \sin\theta & \cos\theta & 0 & 0 \\
    0 & 0 & 1 & 0 \\
    0 & 0 & 0 & 1
    \end{bmatrix}
    $$
    [S4, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotation_matrix(axis: str, theta: float) -> list:
    """
    Constructs a 4x4 rotation matrix for rotation by a given angle about a specified axis.
    
    Args:
        axis: 'x', 'y', or 'z'.
        theta: Rotation angle in radians.
        
    Returns:
        A 4x4 list of lists representing the homogeneous rotation matrix.
    """
    # Initialize 4x4 matrix with zeros
    mat = [[0.0 for _ in range(4)] for _ in range(4)]
    
    # Map axis string to index
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    i = axis_map[axis]
    
    # Calculate indices for the plane perpendicular to the axis
    j = (i + 1) % 3
    k = (j + 1) % 3
    
    # Calculate trigonometric values
    c = math.cos(theta)
    s = math.sin(theta)
    
    # Set matrix elements according to the right-hand rule
    mat[i][i] = 1.0
    mat[j][j] = c
    mat[j][k] = -s
    mat[k][j] = s
    mat[k][k] = c
    
    # The last row and column are fixed for homogeneous coordinates
    mat[3][3] = 1.0
    
    return mat

def apply_rotation(coords: list, axis: str, theta: float) -> list:
    """
    Rotates a list of 3D points around a specified axis.
    
    Args:
        coords: List of [x, y, z] points.
        axis: 'x', 'y', or 'z'.
        theta: Rotation angle in radians.
        
    Returns:
        List of rotated [x, y, z] points.
    """
    R = rotation_matrix(axis, theta)
    rotated_coords = []
    
    for p in coords:
        x, y, z = p
        # Apply 3x3 rotation part of the matrix
        x_new = R[0][0]*x + R[0][1]*y + R[0][2]*z
        y_new = R[1][0]*x + R[1][1]*y + R[1][2]*z
        z_new = R[2][0]*x + R[2][1]*y + R[2][2]*z
        rotated_coords.append([x_new, y_new, z_new])
        
    return rotated_coords
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors in repeated rotations can cause the matrix to lose orthogonality. Renormalization may be required if the matrix is used in iterative optimization [G].
*   **Identity:** If $\theta = 0$, the matrix becomes the identity matrix [G].
*   **Degenerate Alignment:** When deriving rotation from two vectors instead of an axis-angle, a zero cross product indicates parallel vectors. Check the dot product: if positive, vectors are identical (use identity matrix); if negative, vectors are opposite (use negative identity matrix) [S5, unofficial].

## Subtopics

### RotateY
RotateY is a geometric transformation primitive that rotates a point or shape around the Y-axis in 3D space [S7, unofficial]. It serves as a fundamental building block for constructing camera poses and deforming Signed Distance Fields (SDFs) [G]. Unlike [Rotation Transformation](2279-rotation-transformation.md), which may imply a general rotation matrix, RotateY specifically isolates the Y-axis component [G]. Unlike [Twist](1722-twist.md), it applies a uniform rotation angle to the entire object rather than a spatially varying one [G]. It is a sibling to [RotateX](2278-rotatex.md) and [RotateZ](2280-rotatez.md) [S7, unofficial].

### [Rotation Matrix Computation](2280-rotation-matrix-computation.md)
Computes a $3 \times 3$ rotation matrix from a rotation axis and angle. It provides a direct algebraic mapping from axis-angle parameters to matrix form. Unlike [Rotation Alignment Matrix](2699-rotation-alignment-matrix.md), which derives rotation from two vectors, this method requires an explicit axis-angle pair.

### [Quaternion Rotation](2302-quaternion-rotation.md)
Quaternion Rotation computes the rotation of a 3D vector $v$ by a quaternion $q$, producing a rotated 3D vector $v'$. It applies rigid body rotations to points or directions in volume rendering pipelines. It operates directly in quaternion algebra, avoiding intermediate matrix construction [G].

### [SE2 Lie Group Implementation](3144-se2-lie-group-implementation.md)
The SE2 Lie group implementation parameterizes 2D rigid body transformations using a tangent parameterization of $(v_x, v_y, \omega)$ and an internal parameterization of $(\cos, \sin, x, y)$. It operates in 2D rather than 3D like [Quaternion Rotation](2302-quaternion-rotation.md), and includes translation components unlike [2D Rotation](3357-2d-rotation.md) [G].

### [2D Rotation](3357-2d-rotation.md)
2D Rotation rotates a 2D vector by a specified angle in the plane perpendicular to a specified axis. It differs from [Quaternion Rotation](2302-quaternion-rotation.md) and [SE2 Lie Group Implementation](3144-se2-lie-group-implementation.md) by operating directly on the two vector components rather than constructing a full 3×3 matrix or quaternion representation [G].

### RotateZ
RotateZ is a geometric transformation primitive that rotates a point or shape around the Z-axis in 3D space [S7, unofficial]. It is similar to RotateX but operates on the z-axis instead [S7, unofficial]. It takes a float input representing the angle of rotation [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ for matrix construction (constant number of trigonometric operations). $O(N)$ for applying the rotation to $N$ points, where each point requires 9 multiplications and 6 additions [G].
*   **Memory Complexity:** $O(1)$ for the matrix storage (16 floats). $O(N)$ for storing the input and output coordinates [G].
*   **Strengths:** Simple to implement; computationally inexpensive; provides a clear geometric interpretation [G].
*   **Limitations:** Requires explicit axis specification; not suitable for smooth interpolation between orientations without additional steps (e.g., SLERP for quaternions); suffers from gimbal lock if used in Euler angle sequences without care [G].
*   **When to use:** When a single, fixed-axis rotation is required for camera alignment, voxel manipulation, or SDF deformation [G].
*   **When not to use:** When interpolating between multiple orientations (use Quaternions); when combining with translation in a single efficient operation (use SE3) [G].

## Background
Rotation transformations are a fundamental concept in linear algebra and computer graphics, forming the basis of the Special Orthogonal Group $SO(3)$ [G]. In volume rendering, they are essential for defining camera poses, aligning voxel grids, and manipulating implicit surfaces [G].

## Sources
[S1] chloearluck/volume_rendering, https://github.com/chloearluck/volume_rendering, fetched 2026-10-24 (unofficial)
[S2] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S4] indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, https://github.com/indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, fetched 2026-10-26 (unofficial)
[S5] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S6] Blocky terrains - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/blocky_terrain/, fetched 2026-10-27
[S7] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
