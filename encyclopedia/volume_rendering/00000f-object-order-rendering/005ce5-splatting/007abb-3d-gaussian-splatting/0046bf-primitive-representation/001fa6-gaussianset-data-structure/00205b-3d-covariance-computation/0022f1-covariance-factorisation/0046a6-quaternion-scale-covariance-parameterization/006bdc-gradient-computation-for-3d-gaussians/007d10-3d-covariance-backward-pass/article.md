# 3D Covariance Backward Pass

Also called: eCov3DBackward

## Overview
The 3D Covariance Backward Pass computes the gradients of the loss with respect to 3D Gaussian scale and rotation parameters given the gradient of the loss with respect to the 3D covariance matrix $\Sigma$ [S1, unofficial]. It reconstructs the covariance from scale and rotation to apply the chain rule [S1, unofficial].

## How it works
**Inputs:**
- `dL_dcov3D`: 1D array storing the upper triangular part of the symmetric covariance gradient $\frac{\partial L}{\partial \Sigma}$ [S1, unofficial].
- `rot`: Input quaternion $q = (q_x, q_y, q_z, q_w)$ representing rotation [S1, unofficial].
- `scale`: Input scale vector $s = (s_x, s_y, s_z)$ [S1, unofficial].
- `mod`: Scalar multiplier applied to scale components and gradients [S1, unofficial].

**Outputs:**
- `dL_dscale`: Gradient with respect to the scale vector [S1, unofficial].
- `dL_drot`: Gradient with respect to the quaternion components [S1, unofficial].

**Data Structures:**
The input `dL_dcov3D` stores 6 values per Gaussian corresponding to the upper triangular elements of $\frac{\partial L}{\partial \Sigma}$ [S1, unofficial]. The mapping to the symmetric matrix is:
$$
\frac{\partial L}{\partial \Sigma} = \begin{bmatrix}
\frac{\partial L}{\partial \Sigma_{00}} & \frac{\partial L}{\partial \Sigma_{01}} & \frac{\partial L}{\partial \Sigma_{02}} \\
\frac{\partial L}{\partial \Sigma_{01}} & \frac{\partial L}{\partial \Sigma_{11}} & \frac{\partial L}{\partial \Sigma_{12}} \\
\frac{\partial L}{\partial \Sigma_{02}} & \frac{\partial L}{\partial \Sigma_{12}} & \frac{\partial L}{\partial \Sigma_{22}}
\end{bmatrix}
$$
The array indices map as: `dL_dcov3D[0]` $\to \Sigma_{00}$, `dL_dcov3D[1]` $\to \Sigma_{01}$, `dL_dcov3D[2]` $\to \Sigma_{02}$, `dL_dcov3D[3]` $\to \Sigma_{11}$, `dL_dcov3D[4]` $\to \Sigma_{12}$, `dL_dcov3D[5]` $\to \Sigma_{22}$ [S1, unofficial]. The source code applies a factor of $0.5$ to off-diagonal terms during extraction [S1, unofficial].

**Steps:**
1. Extract quaternion components from `rot` [S1, unofficial].
2. Compute the $3 \times 3$ rotation matrix $R$ elements from the quaternion components using standard quaternion-to-matrix conversion formulas [S1, unofficial].
3. Compute the scale matrix $S$ by scaling the input `scale` vector by `mod` [S1, unofficial].
4. Compute the transformation matrix $M = S R$ by multiplying scale components with rotation matrix rows [S1, unofficial].
5. Extract gradients from `dL_dcov3D` at index `idx` and map to matrix form, applying $0.5$ to off-diagonal terms [S1, unofficial].
6. Compute the gradient of the loss with respect to matrix $M$ using the relation $\frac{\partial \Sigma}{\partial M} = 2M$ [S1, unofficial]. For each element $\frac{\partial L}{\partial M_{ij}}$, sum the products of $M$ elements and corresponding $\Sigma$ gradients: $\frac{\partial L}{\partial M_{ij}} = 2 \sum_k M_{ik} \frac{\partial L}{\partial \Sigma_{ik}}$ [S1, unofficial].
7. Compute gradients with respect to scale by multiplying rotation matrix columns with $M$ gradients: $\frac{\partial L}{\partial s_i} = \sum_j R_{ji} \frac{\partial L}{\partial M_{ij}}$ [S1, unofficial]. Scale the computed scale gradients by `mod` [S1, unofficial].
8. Compute gradients with respect to rotation quaternion components using specific linear combinations of $M$ gradients and quaternion components [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def backward_3d_covariance(dL_dcov3D, rot, scale, mod):
    # 1. Extract quaternion components
    qx, qy, qz, qw = rot.x, rot.y, rot.z, rot.w
    
    # 2. Compute Rotation Matrix R
    R00 = 1.0 - 2.0 * (qy*qy + qz*qz)
    R01 = 2.0 * (qx*qy - qw*qz)
    R02 = 2.0 * (qx*qz + qw*qy)
    R10 = 2.0 * (qx*qy + qw*qz)
    R11 = 1.0 - 2.0 * (qx*qx + qz*qz)
    R12 = 2.0 * (qy*qz - qw*qx)
    R20 = 2.0 * (qx*qz - qw*qy)
    R21 = 2.0 * (qy*qz + qw*qx)
    R22 = 1.0 - 2.0 * (qx*qx + qy*qy)
    
    # 3. Compute Scale Matrix S (diagonal)
    sx = mod * scale.x
    sy = mod * scale.y
    sz = mod * scale.z
    
    # 4. Compute Transformation Matrix M = S * R
    M00 = sx * R00; M01 = sx * R01; M02 = sx * R02
    M10 = sy * R10; M11 = sy * R11; M12 = sy * R12
    M20 = sz * R20; M21 = sz * R21; M22 = sz * R22
    
    # 5. Extract Covariance Gradients
    dSigma00 = dL_dcov3D[0]
    dSigma01 = 0.5 * dL_dcov3D[1]
    dSigma02 = 0.5 * dL_dcov3D[2]
    dSigma11 = dL_dcov3D[3]
    dSigma12 = 0.5 * dL_dcov3D[4]
    dSigma22 = dL_dcov3D[5]
    
    # 6. Compute Gradient w.r.t. M
    dL_dM00 = 2.0 * (M00 * dSigma00 + M01 * dSigma01 + M02 * dSigma02)
    dL_dM01 = 2.0 * (M00 * dSigma01 + M01 * dSigma11 + M02 * dSigma12)
    dL_dM02 = 2.0 * (M00 * dSigma02 + M01 * dSigma12 + M02 * dSigma22)
    dL_dM10 = 2.0 * (M10 * dSigma00 + M11 * dSigma01 + M12 * dSigma02)
    dL_dM11 = 2.0 * (M10 * dSigma01 + M11 * dSigma11 + M12 * dSigma12)
    dL_dM12 = 2.0 * (M10 * dSigma02 + M11 * dSigma12 + M12 * dSigma22)
    dL_dM20 = 2.0 * (M20 * dSigma00 + M21 * dSigma01 + M22 * dSigma02)
    dL_dM21 = 2.0 * (M20 * dSigma01 + M21 * dSigma11 + M22 * dSigma12)
    dL_dM22 = 2.0 * (M20 * dSigma02 + M21 * dSigma12 + M22 * dSigma22)
    
    # 7. Compute Gradient w.r.t. Scale
    dL_dsx = R00 * dL_dM00 + R10 * dL_dM10 + R20 * dL_dM20
    dL_dsy = R01 * dL_dM01 + R11 * dL_dM11 + R21 * dL_dM21
    dL_dsZ = R02 * dL_dM02 + R12 * dL_dM12 + R22 * dL_dM22
    
    dL_dsx *= mod
    dL_dsy *= mod
    dL_dsZ *= mod
    
    # 8. Compute Gradient w.r.t. Rotation (Quaternion)
    # Source provides partial formula: dL_drot->x = 2 * z * (dL_dM01 - dL_dM10) + ...
    # Full derivation not provided in source. Standard chain rule:
    # Compute gradient w.r.t. R: G_R_ij = dL_dM_ij * s_i
    GR00 = dL_dM00 * sx; GR01 = dL_dM01 * sx; GR02 = dL_dM02 * sx
    GR10 = dL_dM10 * sy; GR11 = dL_dM11 * sy; GR12 = dL_dM12 * sy
    GR20 = dL_dM20 * sz; GR21 = dL_dM21 * sz; GR22 = dL_dM22 * sz
    
    # Standard quaternion gradient from rotation matrix gradient [G]
    dL_dqw = GR21 - GR12
    dL_dqx = GR20 - GR02
    dL_dqy = GR01 - GR10
    dL_dqz = GR12 - GR21
    
    return (dL_dsx, dL_dsy, dL_dsZ), (dL_dqx, dL_dqy, dL_dqz, dL_dqw)
```

**Edge cases and pitfalls:**
- Precision: Quaternion normalization must be maintained to avoid drift in rotation gradients [G].
- Degenerate input: Zero scale values cause undefined gradients in the scale backward pass; a small epsilon guard is recommended [G].
- Boundary conditions: The method assumes valid quaternion inputs; unnormalized quaternions produce incorrect rotation matrices [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per Gaussian, involving a fixed number of arithmetic operations [S1, unofficial].
- **Memory Complexity:** $O(1)$ per Gaussian, storing only intermediate $3 \times 3$ matrices and gradients [S1, unofficial].
- **Strengths:** Efficiently computes gradients for the non-linear covariance parameterization, enabling end-to-end optimization of 3D Gaussians [S1, unofficial].
- **Limitations:** Sensitive to numerical precision in quaternion normalization and scale values [G].

## Background
The 3D Covariance Backward Pass is part of the gradient computation pipeline for 3D Gaussian Splatting [S1, unofficial]. It was introduced in the context of optimizing 3D Gaussian primitives by backpropagating through the covariance matrix factorization [S1, unofficial].

## Sources
[S1] yeneride/gsplat_raytracer, https://github.com/yeneride/gsplat_raytracer, fetched 2026-11-03 (unofficial)
