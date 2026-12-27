# Transformation Matrix Construction

Also called: TRS Matrix Construction, TTRS Matrix Construction

## Overview
Computes a 4x4 homogeneous transformation matrix from translation, rotation (Euler angles), and scale factors for 3D geometry [S1, unofficial]. It combines scaling and rotation (from [Scaling and Rotation Matrix Construction](7986-scaling-and-rotation-matrix-construction.md)) with translation to produce a complete model-space transform [S1, unofficial].

## How it works
**Inputs:**
- `translation`: 3D vector $(t_x, t_y, t_z)$ [S1, unofficial]
- `rotation`: Euler angles $(x, y, z)$ [S1, unofficial]
- `scale`: 3D vector $(s_x, s_y, s_z)$ [S1, unofficial]

**Outputs:**
- `M`: 4x4 homogeneous matrix [S1, unofficial]

**Data Structures:**
- Matrices are 4x4 arrays of floats indexed by `[row][col]` [S1, unofficial].

**Steps:**
1. Construct rotation matrix $R_x$ for angle $x$ around the X-axis:
   $$R_x(x) = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & \cos x & -\sin x & 0 \\ 0 & \sin x & \cos x & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$ [S1, unofficial]
2. Construct rotation matrix $R_y$ for angle $y$ around the Y-axis:
   $$R_y(y) = \begin{bmatrix} \cos y & 0 & \sin y & 0 \\ 0 & 1 & 0 & 0 \\ -\sin y & 0 & \cos y & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$ [S1, unofficial]
3. Construct rotation matrix $R_z$ for angle $z$ around the Z-axis:
   $$R_z(z) = \begin{bmatrix} \cos z & -\sin z & 0 & 0 \\ \sin z & \cos z & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$ [S1, unofficial]
4. Multiply rotation matrices in order: $R = R_z R_y R_x$ [S1, unofficial].
5. Construct scale matrix $S$ with scale factors on the diagonal:
   $$S = \begin{bmatrix} s_x & 0 & 0 & 0 \\ 0 & s_y & 0 & 0 \\ 0 & 0 & s_z & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$ [S1, unofficial]
6. Multiply the combined rotation by the scale matrix: $M_{rs} = R S$ [S1, unofficial].
7. Set translation components in the last column: $M[0][3] = t_x$, $M[1][3] = t_y$, $M[2][3] = t_z$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transformation_matrix(translation, rotation, scale):
    tx, ty, tz = translation
    rx, ry, rz = rotation
    sx, sy, sz = scale

    cx, sin_x = math.cos(rx), math.sin(rx)
    cy, sin_y = math.cos(ry), math.sin(ry)
    cz, sin_z = math.cos(rz), math.sin(rz)

    Rx = [
        [1, 0, 0, 0],
        [0, cx, -sin_x, 0],
        [0, sin_x, cx, 0],
        [0, 0, 0, 1]
    ]

    Ry = [
        [cy, 0, sin_y, 0],
        [0, 1, 0, 0],
        [-sin_y, 0, cy, 0],
        [0, 0, 0, 1]
    ]

    Rz = [
        [cz, -sin_z, 0, 0],
        [sin_z, cz, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ]

    S = [
        [sx, 0, 0, 0],
        [0, sy, 0, 0],
        [0, 0, sz, 0],
        [0, 0, 0, 1]
    ]

    def mat_mul(A, B):
        C = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    C[i][j] += A[i][k] * B[k][j]
        return C

    R = mat_mul(Rz, mat_mul(Ry, Rx))
    M = mat_mul(R, S)

    M[0][3] = tx
    M[1][3] = ty
    M[2][3] = tz

    return M
```

**Parameters:**
- Rotation order is X, then Y, then Z [S1, unofficial].

**Edge Cases:**
- Gimbal lock occurs when the Y-axis rotation angle is $\pm \pi/2$, causing loss of one degree of freedom [G].
- Zero scale factors produce a singular (degenerate) matrix [G].

## Subtopics

### [Pivot-based Geometry Transformation](12896-pivot-based-geometry-transformation.md)
Applies a homogeneous transformation matrix to geometric primitives relative to a specific pivot point rather than the world origin, ensuring that rotation and scaling occur around the object's local center or a designated anchor. It distinguishes itself from standard matrix multiplication by explicitly subtracting the pivot vector before transformation and adding it back afterward, while also scaling geometric radii and thicknesses by the maximum scale factor to preserve visual proportions. Choose this when transformations must be anchored to an object-specific center rather than the global origin.

### [Model Matrix Construction with Coordinate Flip](14056-model-matrix-construction-with-coordinate-flip.md)
Constructs a 4x4 homogeneous model matrix from translation and rotation, then optionally applies a coordinate flip (reflection) to ensure consistent alignment between volume rendering, overlays, and ray-marching. It differs from standard Transformation Matrix Construction by explicitly post-multiplying by a reflection matrix when `flip_coords` is True. Choose this when rendering pipelines require handedness conversion or overlay alignment.

### Rotation Matrix Generation
Generates a 4x4 rotation matrix from an Euler angle around a specified axis, handling different scipy versions [S2, unofficial]. If scipy version is greater than or equal to 1.4.0, it uses `Rotation.from_euler(axis, angle).as_matrix()` [S2, unofficial]. Otherwise (scipy < 1.4.0), it uses `Rotation.from_euler(axis, angle).as_dcm()` [S2, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources. [G]
- Memory complexity: Not given in the sources. [G]
- Strengths: Provides simple, explicit control over individual transformation components [G].
- Limitations: Euler angles suffer from gimbal lock and order-dependence [G].

## Background
Originated in computer graphics for transforming 3D geometry in model space [G]. The specific implementation details are documented in the Volumetric-display repository [S1, unofficial].

## Sources
[S1] quertzuiop/Volumetric-display, https://github.com/quertzuiop/Volumetric-display, fetched 2026-10-26 (unofficial)
[S2] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
