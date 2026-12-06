# Model Matrix Construction with Coordinate Flip

Also called: Model Matrix with Reflection, TRS Matrix Construction with Flip

## Overview
Constructs a 4x4 homogeneous model matrix from translation and rotation, then optionally applies a coordinate flip (reflection) to ensure consistent alignment between volume rendering, overlays, and ray-marching [S1, unofficial]. It differs from standard [Transformation Matrix Construction](12879-transformation-matrix-construction.md) by explicitly post-multiplying by a reflection matrix when `flip_coords` is True [S1, unofficial].

## How it works
**Inputs:**
- Translation components $t_x, t_y$ (with $t_z = 0$) [S1, unofficial].
- Rotation represented as a quaternion [S1, unofficial].
- Boolean flag `flip_coords` [S1, unofficial].

**Outputs:**
- A 4x4 model matrix $\mathbf{M}$ [S1, unofficial].

**Data Structures:**
- 4x4 matrix stored as a 2D array of floats [G].
- Quaternion stored as four components $(w, x, y, z)$ [G].

**Steps:**
1. **Construct Translation Matrix ($\mathbf{T}$):** Initialize a 4x4 identity matrix and set the last column to $[t_x, t_y, 0, 1]^T$ [S1, unofficial].
2. **Construct Rotation Matrix ($\mathbf{R}$):** Convert the input quaternion to a 4x4 rotation matrix using standard quaternion-to-matrix conversion [S1, unofficial].
3. **Combine Base Transformation:** Compute $\mathbf{M}_{\text{base}} = \mathbf{T} \times \mathbf{R}$ [S1, unofficial].
4. **Apply Coordinate Flip:** If `flip_coords` is True, post-multiply by a diagonal reflection matrix $\mathbf{F} = \text{diag}(-1.0, -1.0, -1.0, 1.0)$ to reflect the volume through its center [S1, unofficial].
5. **Cast to Float32:** Convert the resulting matrix to 32-bit floating point precision [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_model_matrix_with_flip(tx, ty, rotation_quat, flip_coords):
    # Step 1: Translation Matrix (Identity with tx, ty in last column, tz=0)
    T = [[1.0, 0.0, 0.0, tx],
         [0.0, 1.0, 0.0, ty],
         [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]]

    # Step 2: Rotation Matrix from Quaternion
    R = quaternion_to_matrix4(rotation_quat)

    # Step 3: Combine (T @ R)
    M_base = matrix_multiply(T, R)

    # Step 4: Apply Coordinate Flip
    if flip_coords:
        F = [[-1.0, 0.0, 0.0, 0.0],
             [0.0, -1.0, 0.0, 0.0],
             [0.0, 0.0, -1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]]
        M = matrix_multiply(M_base, F)
    else:
        M = M_base

    # Step 5: Cast to float32
    return [[float(x) for x in row] for row in M]

def quaternion_to_matrix4(q):
    # Standard quaternion-to-rotation-matrix conversion [G]
    w, x, y, z = q
    norm = w*w + x*x + y*y + z*z
    if norm == 0.0:
        return [[1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]]
    inv_norm = 1.0 / norm
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return [[1.0 - 2.0*(yy + zz), 2.0*(xy - wz),     2.0*(xz + wy),     0.0],
            [2.0*(xy + wz),     1.0 - 2.0*(xx + zz), 2.0*(yz - wx),     0.0],
            [2.0*(xz - wy),     2.0*(yz + wx),     1.0 - 2.0*(xx + yy), 0.0],
            [0.0,               0.0,               0.0,               1.0]]

def matrix_multiply(A, B):
    # Standard 4x4 matrix multiplication [G]
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C
```

**Edge Cases and Pitfalls:**
- **Misalignment:** Failing to apply the flip when required causes misalignment between the box overlay, axis overlay, and ray-marching results [S1, unofficial].

## Subtopics

### 3D Tiles Root Matrix Construction
Constructs a 4x4 transformation matrix to convert source PLY coordinates to glTF Y-up space before the 3D Tiles runtime applies its standard Y-up to Z-up rotation [S2, unofficial]. Steps: Transform translation vector $t_0$ by rotation matrix $R$ to get $t = R \times t_0$ [S2, unofficial]. Assemble 4x4 matrix $M$ with $R$ in the upper-left 3x3, $t$ in the upper-right 3x1, and $[0, 0, 0, 1]$ in the bottom row [S2, unofficial]. Flatten $M$ into a column-major list and return it [S2, unofficial].

## Operating characteristics
- Strengths: Ensures consistent alignment between box overlay, axis overlay, and ray-marching by applying a uniform coordinate flip [S1, unofficial].

## Background
Origin: Derived from implementations in volume rendering toolkits [S1, unofficial].
Usage: Used in volume rendering visualization pipelines [S1, unofficial].

## Sources
[S1] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S2] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
