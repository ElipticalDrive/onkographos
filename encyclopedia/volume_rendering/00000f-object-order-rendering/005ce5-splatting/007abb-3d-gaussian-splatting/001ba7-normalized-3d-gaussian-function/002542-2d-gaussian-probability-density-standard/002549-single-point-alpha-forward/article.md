# Single Point Alpha Forward

Also called: Gaussian Alpha Computation, Single Point Alpha

## Overview
Computes the alpha value for a single 3D Gaussian projected onto a 2D pixel by evaluating the 2D Gaussian probability density function (PDF) at the pixel center [S1, unofficial]. It transforms the Gaussian to camera space, computes the projected 2D covariance, and combines the PDF value with the Gaussian's opacity [S1, unofficial]. It differs from [Gradient of 2D Gaussian PDF (Conic)](3472-gradient-of-2d-gaussian-pdf-conic.md) by returning a scalar alpha rather than its gradient, and from [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md) by explicitly incorporating the opacity parameter and the full projection pipeline [S1, unofficial].

## How it works
**Inputs:**
- $xyz$: 3D position of the Gaussian center.
- $q$: Quaternion $(w, x, y, z)$ representing rotation.
- $s$: Scale vector $(s_x, s_y, s_z)$.
- $point\_alpha$: Learned opacity scalar.
- $T_{camera}$: $4 \times 4$ camera transformation matrix.
- $K$: $3 \times 3$ camera intrinsic matrix.
- $uv_{center}$: 2D pixel center coordinates $(u, v)$.

**Outputs:**
- $\alpha$: Scalar alpha value for the Gaussian at the pixel.

**Data Structures:**
Not given in the sources.

**Steps:**

1.  **Homogenize Position:**
    Construct the homogeneous coordinate vector:
    $$ xyz1 = [x, y, z, 1]^T $$ [S1, unofficial].

2.  **Transform to Camera Space:**
    Apply the camera transformation matrix:
    $$ xyz1_{camera} = T_{camera} \cdot xyz1 $$ [S1, unofficial].

3.  **Extract Camera Coordinates:**
    Extract the Euclidean camera coordinates:
    $$ xyz_{camera} = [x_c, y_c, z_c]^T $$ [S1, unofficial].

4.  **Project to UV:**
    Apply intrinsic matrix $K$:
    $$ uv1 = K \cdot xyz_{camera} $$ [S1, unofficial].
    Perform perspective division to obtain normalized screen coordinates:
    $$ uv = \left[ \frac{uv1_0}{uv1_2}, \frac{uv1_1}{uv1_2} \right]^T $$ [S1, unofficial].

5.  **Compute Scale Matrix:**
    Compute the scale matrix $S$ from the scale vector $s$:
    $$ S = \text{diag}(\exp(s_x), \exp(s_y), \exp(s_z)) $$ [S1, unofficial].

6.  **Compute Rotation Matrix:**
    Compute the rotation matrix $R$ from the quaternion $q$ [G].

7.  **Compute 3D Covariance:**
    Compute the 3D covariance matrix $\Sigma$:
    $$ \Sigma = R S S R^T $$ [S1, unofficial].

8.  **Compute Jacobian of Projection:**
    Compute the Jacobian $J$ of the projection operation from camera space to screen space at $xyz_{camera}$ [S1, unofficial].

9.  **Compute 2D Covariance:**
    Let $W$ be the $3 \times 3$ rotation part of $T_{camera}$ (the upper-left $3 \times 3$ submatrix) [S1, unofficial].
    Transform the 3D covariance to 2D screen space:
    $$ cov = J W \Sigma W^T J^T $$ [S1, unofficial].

10. **Compute Probability Density:**
    Calculate the Mahalanobis distance vector from the pixel center to the projected mean:
    $$ \Delta = uv_{center} - uv $$ [S1, unofficial].
    Evaluate the Gaussian PDF value $p$:
    $$ p = \exp\left( -0.5 \cdot \Delta^T \cdot cov^{-1} \cdot \Delta \right) $$ [S1, unofficial].

11. **Compute Alpha:**
    Apply the sigmoid function $\sigma$ to the learned opacity:
    $$ \alpha = \sigma(point\_alpha) \cdot p $$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def single_point_alpha_forward(xyz, q, s, point_alpha, T_camera, K, uv_center):
    """
    Computes the alpha value for a single 3D Gaussian projected onto a 2D pixel.
    
    Args:
        xyz: np.array([x, y, z]), 3D position.
        q: np.array([w, x, y, z]), quaternion.
        s: np.array([sx, sy, sz]), scale.
        point_alpha: float, learned opacity.
        T_camera: np.array(4x4), camera transformation matrix.
        K: np.array(3x3), camera intrinsics.
        uv_center: np.array([u, v]), pixel center coordinates.
        
    Returns:
        alpha: float, computed alpha value.
    """
    # 1. Homogenize position
    xyz1 = np.array([xyz[0], xyz[1], xyz[2], 1.0])
    
    # 2. Transform to camera space
    xyz1_camera = T_camera @ xyz1
    
    # 3. Extract camera coordinates
    xyz_camera = xyz1_camera[:3]
    x_c, y_c, z_c = xyz_camera
    
    # 4. Project to UV
    uv1 = K @ xyz_camera
    uv = np.array([uv1[0] / uv1[2], uv1[1] / uv1[2]])
    
    # 5. Compute scale matrix S
    S = np.diag(np.exp(s))
    
    # 6. Compute rotation matrix R from quaternion q [G]
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),     1 - 2*(x**2 + y**2)]
    ])
    
    # 7. Compute 3D covariance Sigma = R S S R^T
    Sigma = R @ S @ S @ R.T
    
    # 8. Compute Jacobian J of projection [G]
    fx = K[0, 0]
    fy = K[1, 1]
    z_c_sq = z_c * z_c
    J = np.array([
        [fx / z_c, 0, -fx * x_c / z_c_sq],
        [0, fy / z_c, -fy * y_c / z_c_sq]
    ])
    
    # 9. Compute 2D covariance cov = J W Sigma W^T J^T
    W = T_camera[:3, :3]
    cov = J @ W @ Sigma @ W.T @ J.T
    
    # 10. Compute probability density p
    delta = uv_center - uv
    
    # Inverse of 2x2 matrix cov
    det_cov = cov[0,0]*cov[1,1] - cov[0,1]*cov[1,0]
    if det_cov == 0:
        p = 0.0
    else:
        inv_cov = np.array([
            [cov[1,1]/det_cov, -cov[0,1]/det_cov],
            [-cov[1,0]/det_cov, cov[0,0]/det_cov]
        ])
        exponent = -0.5 * (delta @ inv_cov @ delta)
        p = np.exp(exponent)
        
    # 11. Compute alpha = sigma(point_alpha) * p
    alpha_base = 1.0 / (1.0 + np.exp(-point_alpha))
    alpha = alpha_base * p
    
    return alpha
```

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md)
Computes alpha for all Gaussians and pixels in a batch. It sets itself apart by processing the full image plane simultaneously rather than iteratively per pixel, and from [Per-Gaussian Alpha Computation](24180-per-gaussian-alpha-computation.md) by utilizing global meshgrid generation instead of per-gaussian bounding box culling. Choose it when rendering performance is bottlenecked by per-pixel Python/loop overhead.

### [3D Gaussian Point Spread Function Model](5086-3d-gaussian-point-spread-function-model.md)
Defines the spatial response of an imaging system using a 3D Gaussian kernel parameterized by a covariance matrix. It sets itself apart by serving as a baseline differentiable model for blur in volumetric rendering rather than a rasterization alpha computation. Choose it when optimizing blur levels during inference.

### [RoofGS Range-Aware Fast Exponential Evaluation](9821-roofgs-range-aware-fast-exponential-evaluation.md)
Replaces the transcendental exponential function in the Gaussian blending loop with a range-aware bit-level approximation. It sets itself apart by leveraging the bounded exponent range resulting from opacity culling to reduce special-function-unit pressure. Choose it when arithmetic overhead and SFU pressure limit throughput.

### [Per-Gaussian Alpha Computation](24180-per-gaussian-alpha-computation.md)
Determines the effective alpha for a single 3D Gaussian along a specific viewing ray by combining the Gaussian's learned opacity with the peak value of its 3D PDF along that ray. It sets itself apart by accounting for the ray's offset from the Gaussian's center, unlike this method which evaluates at a fixed pixel center. Choose it for ray-tracing-based splatting where rays do not necessarily align with pixel centers.

## Operating characteristics
- **Time Complexity**: $O(1)$ per Gaussian per pixel [G]. Dominated by matrix multiplications and inversion of a $2 \times 2$ matrix [G].
- **Memory Complexity**: $O(1)$ auxiliary memory [G].
- **Performance**: Very fast per-point evaluation. The bottleneck in full rendering is the number of Gaussians and pixels, not this step [G].
- **Strengths**: Simple, differentiable, standard approach for rasterization-based Gaussian Splatting [G].
- **Limitations**: Assumes the ray passes through the pixel center [G].

## Background
Not given in the sources.

## Sources
[S1] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
