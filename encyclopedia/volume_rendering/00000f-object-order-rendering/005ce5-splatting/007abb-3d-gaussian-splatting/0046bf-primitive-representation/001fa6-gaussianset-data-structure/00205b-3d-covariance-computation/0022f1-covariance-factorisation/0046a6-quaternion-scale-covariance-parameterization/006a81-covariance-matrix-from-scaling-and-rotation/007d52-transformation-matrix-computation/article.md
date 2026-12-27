# Transformation Matrix Computation

Also called: 2D Gaussian Transformation Matrix Computation, computeTransMat

## Overview
Computes the 2D-to-2D mapping matrix $T$ that transforms coordinates from a Gaussian's local tangent plane to the image pixel coordinates, along with the transformed normal vector [S1, S2, S3, unofficial]. It bridges the 3D world-space covariance (derived from [Covariance Matrix from Scaling and Rotation](20620-covariance-matrix-from-scaling-and-rotation.md)) and the 2D rasterization process [S2, S3, unofficial]. It is distinct from the 3D covariance construction by handling the perspective projection and pixel-space scaling required for splatting [S1, S2, unofficial].

## How it works
**Inputs:**
- `rot`: Rotation quaternion $(w, x, y, z)$.
- `scale`: Scaling vector $(s_x, s_y, s_z)$.
- `p_orig`: Gaussian center position in world space $(x, y, z)$.
- `viewmatrix`: 4x4 view matrix (column-major).
- `projmatrix`: 4x4 projection matrix (column-major).
- `intrins`: Intrinsics vector $(f_x, f_y, c_x, c_y)$.
- `W`, `H`: Image width and height in pixels.

**Outputs:**
- `T`: 3x3 transformation matrix mapping tangent plane to pixel coordinates.
- `normal`: Transformed normal vector in camera space.

**Data Structures:**
- Matrices are stored as 1D arrays or 2D arrays. `projmatrix` and `viewmatrix` are column-major; conversions to row-major are implied by indexing order in some implementations [S1, S2, unofficial].
- Vectors are 3D floats.

**Steps:**
1. **Extract Camera Matrices**: Extract camera rotation matrix $W_{cam}$ (3x3) from `viewmatrix`: $W_{cam} = \text{viewmatrix}[0..2, 4..6, 8..10]$ [S1, unofficial]. Extract camera position: $\text{cam\_pos} = \text{viewmatrix}[12..14]$ [S1, unofficial].
2. **Compute Rotation Matrix $R$**: Convert quaternion `rot` to a 3x3 rotation matrix $R$ [S1, S2, unofficial].
   $$ R = \begin{bmatrix} 1 - 2y^2 - 2z^2 & 2xy - 2wz & 2xz + 2wy \\ 2xy + 2wz & 1 - 2x^2 - 2z^2 & 2yz - 2wx \\ 2xz - 2wy & 2yz + 2wx & 1 - 2x^2 - 2y^2 \end{bmatrix} $$
3. **Compute Scale Matrix $S$**: Construct a 3x3 diagonal matrix from `scale` [S1, S2, unofficial].
   $$ S = \begin{bmatrix} s_x & 0 & 0 \\ 0 & s_y & 0 \\ 0 & 0 & s_z \end{bmatrix} $$
4. **Compute Basis Matrix $L$**: Multiply rotation and scale: $L = R \times S$ [S2, S3, unofficial]. Let columns of $L$ be $L[0], L[1], L[2]$.
5. **Construct `splat2world`**: Create a 3x4 matrix where the first two columns are $L[0]$ and $L[1]$, and the third column is the translation `p_orig` [S2, unofficial].
   $$ \text{splat2world} = \begin{bmatrix} L[0]_x & L[1]_x & p_{orig,x} & 0 \\ L[0]_y & L[1]_y & p_{orig,y} & 0 \\ L[0]_z & L[1]_z & p_{orig,z} & 0 \end{bmatrix} $$
6. **Construct Projection Matrix $P$**: Build $P$ from `intrins`: $P = \text{mat4}(f_x, 0, 0, 0, 0, f_y, 0, 0, c_x, c_y, 1, 1, 0, 0, 0, 0)$ [S1, unofficial].
7. **Construct `world2ndc`**: Convert the 4x4 column-major `projmatrix` to a row-major format to form a 4x4 matrix that maps world coordinates to NDC [S1, S2, unofficial].
8. **Construct `ndc2pix`**: Create a 3x4 matrix for NDC to pixel conversion [S2, unofficial].
   $$ \text{ndc2pix} = \begin{bmatrix} W/2 & 0 & 0 & W/2 \\ 0 & H/2 & 0 & H/2 \\ 0 & 0 & 0 & 1 \end{bmatrix} $$
9. **Compute Transformation Matrix $T$**: Apply the source formula $T = \text{transpose}(\text{splat2world}) \times \text{world2ndc} \times \text{ndc2pix}$ [S2, S3, unofficial]. The result is truncated to the top-left 3x3 block to yield the 2D Jacobian [S2, S3, unofficial].
10. **Compute Normal**: Transform the third column of $R$ ($R[2]$) by the camera rotation $W_{cam}$ to get the normal in camera space: $\text{tn} = W_{cam} \times R[2]$ [S1, unofficial]. (Alternative implementations transform $L[2]$ by `viewmatrix` [S2, unofficial]).
11. **Adjust Normal Direction**: If `RENDER_AXUTILITY` and `DUAL_VISIABLE` are defined, adjust normal direction based on the sign of the cosine of the angle between the view direction and normal: $\text{multiplier} = \cos > 0 ? 1 : -1; \text{tn} *= \text{multiplier}$ [S1, unofficial].
12. **Transform Position to View Space**: Compute $\text{p\_view} = W_{cam} \times \text{p\_world} + \text{cam\_pos}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_transmat(rot, scale, p_orig, viewmatrix, projmatrix, intrins, W, H):
    # 1. Extract camera rotation (3x3) and position from viewmatrix (column-major)
    W_cam = [
        [viewmatrix[0], viewmatrix[4], viewmatrix[8]],
        [viewmatrix[1], viewmatrix[5], viewmatrix[9]],
        [viewmatrix[2], viewmatrix[6], viewmatrix[10]]
    ]
    cam_pos = [viewmatrix[12], viewmatrix[13], viewmatrix[14]]

    # 2. Quaternion to Rotation Matrix R
    w, x, y, z = rot
    R = [
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ]

    # 3. Scale Matrix S
    S = [
        [scale[0], 0, 0],
        [0, scale[1], 0],
        [0, 0, scale[2]]
    ]

    # 4. Basis Matrix L = R * S
    L = mat_mul(R, S)
    L0, L1, L2 = L[0], L[1], L[2]

    # 5. Construct splat2world (3x4)
    splat2world = [
        [L0[0], L1[0], p_orig[0], 0],
        [L0[1], L1[1], p_orig[1], 0],
        [L0[2], L1[2], p_orig[2], 0]
    ]

    # 6. Construct projection matrix P from intrins (column-major)
    fx, fy, cx, cy = intrins
    P = [
        [fx, 0, 0, 0],
        [0, fy, 0, 0],
        [cx, cy, 1, 1],
        [0, 0, 0, 0]
    ]

    # 7. Construct world2ndc (4x4) from projmatrix (column-major to row-major)
    proj = projmatrix
    world2ndc = [
        [proj[0], proj[4], proj[8], proj[12]],
        [proj[1], proj[5], proj[9], proj[13]],
        [proj[2], proj[6], proj[10], proj[14]],
        [proj[3], proj[7], proj[11], proj[15]]
    ]

    # 8. Construct ndc2pix (3x4)
    ndc2pix = [
        [W / 2.0, 0, 0, W / 2.0],
        [0, H / 2.0, 0, H / 2.0],
        [0, 0, 0, 1]
    ]

    # 9. Compute T = transpose(splat2world) * world2ndc * ndc2pix
    # Note: Source formula implies specific layout; we compute the product and extract the 3x3 Jacobian.
    temp = mat_mul(ndc2pix, world2ndc)
    T_full = mat_mul(mat_transpose(splat2world), temp)
    T = [row[:3] for row in T_full[:3]]

    # 10. Compute normal: tn = W_cam * R[2]
    tn = mat_mul_vec(W_cam, R[2])

    # 11. Adjust normal direction if flags are set (placeholder for runtime flags)
    # multiplier = 1.0 if cos > 0 else -1.0
    # tn = [tn[i] * multiplier for i in range(3)]

    # 12. Transform world position to view space
    p_view = [sum(W_cam[i][j] * p_orig[j] for j in range(3)) + cam_pos[i] for i in range(3)]

    return T, tn

def mat_mul(A, B):
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])
    assert cols_A == rows_B
    C = [[0.0] * cols_B for _ in range(rows_A)]
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                C[i][j] += A[i][k] * B[k][j]
    return C

def mat_transpose(A):
    rows, cols = len(A), len(A[0])
    return [[A[j][i] for j in range(rows)] for i in range(cols)]

def mat_mul_vec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]
```

**Edge Cases:**
- If the Gaussian is viewed edge-on, the determinant of $T$ may approach zero, causing numerical instability [S2, unofficial].
- `p_front.z == 0` check in [S1, unofficial] indicates handling of degenerate projections.
- `RENDER_AXUTILITY` and `DUAL_VISIABLE` flags require runtime checks to flip the normal direction based on the cosine sign [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Constant time $O(1)$ per Gaussian, involving a fixed number of matrix multiplications [S2, S3, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory [S2, S3, unofficial].
- **Strengths:** Provides the exact Jacobian for differentiable rasterization of 3D Gaussians [S2, S3, unofficial].
- **Limitations:** Sensitive to perspective distortion; requires careful handling of near-plane clipping [S1, S2, unofficial].

## Background
Originated in the context of differentiable Gaussian splatting rasterization, specifically in implementations like `diff_surfel_rasterization` [S1, S2, unofficial]. It enables gradient propagation from 2D image space back to 3D Gaussian parameters [S3, unofficial].

## Sources
[S1] david-svitov/diff-bbsplat-rasterization, https://github.com/david-svitov/diff-bbsplat-rasterization, fetched 2026-11-04 (unofficial)
[S2] XiaoXinyyx/diff_surfel_rasterization, https://github.com/XiaoXinyyx/diff_surfel_rasterization, fetched 2026-11-08 (unofficial)
[S3] Zhaoyibinn/diff-surfel-rasterization_study, https://github.com/Zhaoyibinn/diff-surfel-rasterization_study, fetched 2026-11-08 (unofficial)
