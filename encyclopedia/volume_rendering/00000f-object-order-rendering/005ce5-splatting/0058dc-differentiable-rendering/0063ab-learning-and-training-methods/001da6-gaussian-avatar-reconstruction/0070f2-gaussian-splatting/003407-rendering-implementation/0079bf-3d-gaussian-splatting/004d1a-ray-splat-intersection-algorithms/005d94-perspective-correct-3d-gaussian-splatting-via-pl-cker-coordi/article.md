# Perspective-Correct 3D Gaussian Splatting via Plücker Coordinates

Also called: Hybrid 3D Gaussian Splatting intersection, Inversion-free splat evaluation, Matrix inversion-free ray-splat intersection, Perspective-Correct 3D Gaussian Splat Evaluation, Perspective-Correct Ray-Splat Intersection, Perspective-accurate 3D Gaussian splat evaluation, Plücker coordinate ray-splat intersection

## Overview
This method provides a differentiable, matrix-inversion-free approach to evaluating 3D Gaussian splats along per-pixel viewing rays, ensuring numerical stability and perspective-correct rendering [S1]. Unlike the affine approximation in standard 3D Gaussian Splatting (3DGS) which causes perspective distortion, or ray-tracing frameworks which are too slow, this method extends Weyrich et al.'s optimization to non-degenerate 3D Gaussians using Plücker coordinates [S1]. It eliminates the need for special handling of degenerate splats and avoids the catastrophic failures associated with matrix inversions during gradient descent optimization [S1].

## How it works
The method computes the contribution of a 3D Gaussian along a viewing ray by transforming the ray into the Gaussian's local normalized splat space and calculating the distance to the origin using dual Plücker coordinates [S1]. This avoids matrix inversion entirely [S1].

**Inputs:**
- Gaussian parameters: center $\mathbf{p}$, orientation quaternion $(t_u, t_v, t_w)$, scale $(s_u, s_v, s_w)$, opacity $\alpha$ [S1].
- Camera matrices: Model-view matrix $M \in \mathbb{R}^{4 \times 4}$, Projection matrix $P \in \mathbb{R}^{4 \times 4}$, Viewport transform $V \in \mathbb{R}^{4 \times 4}$ [S1].
- Pixel coordinates: $(x_s, y_s)$ in screen space [S1].
- Hyperparameter: $\tau_\alpha$ (minimum alpha value for fragment inclusion) [S1].

**Outputs:**
- Screen-space bounding box $[b_1, t_1] \times [b_2, t_2] \times [b_3, t_3]$ [S1].
- Gaussian value $\rho(x)^2$ at the point of maximum contribution along the ray [S1].

**Data Structures:**
- Homogeneous plane vector: $\mathbf{p} = (a, b, c, d)^\top$ representing plane equation $\mathbf{p}^\top \mathbf{x} = 0$ [S1].
- Dual Plücker coordinates: $\mathcal{L}_s^* = (\mathbf{d}, \mathbf{m})$ where $\mathbf{d}$ is direction and $\mathbf{m}$ is moment [S1].

**Steps:**

1.  **Compute Transformation Matrix $T'$:**
    Construct the transformation $T' \in \mathbb{R}^{4 \times 4}$ from normalized splat space (where the Gaussian is a unit sphere) to screen space [S1]. This combines the splat's local-to-world transformation (derived from $\mathbf{p}$, orientation, and scale), the model-view matrix $M$, the projection matrix $P$, and the viewport transform $V$ [S1].
    $$ T' = V P M T_{\text{splat}} $$
    where $T_{\text{splat}}$ maps the unit sphere to the Gaussian's ellipsoid in world space [S1].

2.  **Compute Screen-Space Bounding Box:**
    Calculate the tight 3D axis-aligned bounding box $[b_i, t_i]$ for $i \in \{1, 2, 3\}$ (corresponding to x, y, z) using the rows of $T'$ [S1]. Let $T'_i$ be the $i$-th row of $T'$ [S1]. Define $\mathbf{e}_{\text{min}}$ and $\mathbf{e}_{\text{max}}$ as vectors of $\pm 1$ determined by the signs of the first three components of $T'_i$ [S1]. Compute the bounds using the dot product:
    $$ b_i = \langle T'_i, \mathbf{e}_{\text{min}} \rangle, \quad t_i = \langle T'_i, \mathbf{e}_{\text{max}} \rangle $$
    where $\odot$ denotes component-wise multiplication and $\langle \cdot, \cdot \rangle$ denotes the dot product [S1]. If opacity $\alpha < 1$, compute an individual cutoff value using $\tau_\alpha$ to shrink the bounding box [S1].

3.  **Define Viewing Ray as Planes:**
    Represent the viewing ray passing through pixel $(x_s, y_s)$ as two perpendicular planes in screen space [S1]:
    $$ \pi_x = (1, 0, 0, -x_s)^\top $$
    $$ \pi_y = (0, 1, 0, -y_s)^\top $$
    These are homogeneous plane vectors where $\mathbf{p}^\top \mathbf{x} = 0$ defines the plane [S1].

4.  **Transform Planes to Splat Space:**
    Transform $\pi_x$ and $\pi_y$ into the normalized splat space using the inverse-transposed mapping $(VPMT_{\text{splat}})^{-\top}$ to obtain $\pi_{sx}$ and $\pi_{sy}$, avoiding matrix inversion [S1].
    $$ \pi_{sx} = (T')^{-\top} \pi_x $$
    $$ \pi_{sy} = (T')^{-\top} \pi_y $$

5.  **Compute Dual Plücker Coordinates:**
    The viewing ray in splat space is the intersection of $\pi_{sx}$ and $\pi_{sy}$ [S1]. Let $\pi_{sx} = (a_1, a_2, a_3, a_0)^\top$ and $\pi_{sy} = (b_1, b_2, b_3, b_0)^\top$ [S1]. Compute the dual Plücker coordinates $\mathcal{L}_s^* = (\mathbf{d}, \mathbf{m})$ [S1]:
    $$ \mathbf{d} = (a_2 b_3 - a_3 b_2, \ a_3 b_1 - a_1 b_3, \ a_1 b_2 - a_2 b_1)^\top $$
    $$ \mathbf{m} = (a_0 b_1 - a_1 b_0, \ a_0 b_2 - a_2 b_0, \ a_0 b_3 - a_3 b_0)^\top $$
    The dual Plücker coordinates $\mathcal{L}_s^*$ are numerically equivalent to primal Plücker coordinates $\mathcal{L}_s$ up to a scaling factor $\lambda$ [S1].

6.  **Compute Gaussian Value $\rho(x)^2$:**
    Calculate the squared distance from the ray to the origin in splat space, which corresponds to the exponent term in the Gaussian evaluation [S1]:
    $$ \rho(x)^2 = \frac{|m|^2}{|d|^2} $$
    This formulation is numerically stable [S1].

7.  **Final Contribution:**
    The value $\rho(x)^2$ is used in the Gaussian function to determine the splat's contribution at the point of maximum density along the ray [S1].

**Parameters:**
- $\tau_\alpha$: Hyperparameter defining the minimum alpha value of a fragment for it not to be skipped during blending [S1].

**Edge Cases and Pitfalls:**
- A vanishing denominator $|d|^2 \approx 0$ indicates the ray misses the splat and is easily detected [S1].
- Degenerate splats (where one or more main axes vanish) are handled stably without special cases or matrix inversions [S1].
- The operations are exclusively additions and multiplications, except for the division in the distance formula, making them fast and trivial to differentiate [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def perspective_correct_gaussian_splat(p_center: np.ndarray, quat: np.ndarray, scale: np.ndarray, 
                                       opacity: float, M: np.ndarray, P: np.ndarray, V: np.ndarray, 
                                       x_s: float, y_s: float, tau_alpha: float) -> tuple:
    """
    Computes the perspective-correct evaluation of a 3D Gaussian splat.
    
    Args:
        p_center: (3,) Gaussian center in world space.
        quat: (4,) Quaternion (w, x, y, z) for orientation.
        scale: (3,) Scale factors (s_u, s_v, s_w).
        opacity: Scalar opacity alpha.
        M: (4,4) Model-view matrix.
        P: (4,4) Projection matrix.
        V: (4,4) Viewport transform.
        x_s: Screen x coordinate.
        y_s: Screen y coordinate.
        tau_alpha: Hyperparameter for cutoff.
        
    Returns:
        bounding_box: Tuple of ((b1, t1), (b2, t2), (b3, t3))
        rho_sq: Scalar squared distance value for Gaussian evaluation.
    """
    # 1. Construct T_splat: Normalized Splat Space -> World Space
    w, x, y, z = quat
    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])
    S = np.diag(scale)
    T_splat_local = np.eye(4)
    T_splat_local[:3, :3] = R @ S
    T_splat_local[:3, 3] = p_center
    
    # 2. Construct T': Normalized Splat Space -> Screen Space
    T_prime = V @ P @ M @ T_splat_local
    
    # 3. Compute Bounding Box [b1, t1] x [b2, t2] x [b3, t3]
    # Using Weyrich et al. optimization extended to 3D
    def get_bounds(row: np.ndarray) -> tuple:
        linear = row[:3]
        offset = row[3]
        signs = np.where(linear >= 0, 1.0, -1.0)
        e_min = np.concatenate([-signs, [1.0]])
        e_max = np.concatenate([signs, [1.0]])
        b = np.dot(row, e_min)
        t = np.dot(row, e_max)
        return b, t

    b1, t1 = get_bounds(T_prime[0, :])
    b2, t2 = get_bounds(T_prime[1, :])
    b3, t3 = get_bounds(T_prime[2, :])
    
    bounding_box = ((b1, t1), (b2, t2), (b3, t3))
    
    # 4. Define Viewing Ray Planes in Screen Space
    pi_x = np.array([1.0, 0.0, 0.0, -x_s])
    pi_y = np.array([0.0, 1.0, 0.0, -y_s])
    
    # 5. Transform Planes to Splat Space
    T_prime_inv_T = np.linalg.inv(T_prime).T
    pi_sx = T_prime_inv_T @ pi_x
    pi_sy = T_prime_inv_T @ pi_y
    
    # 6. Compute Dual Plücker Coordinates
    a = pi_sx[:3]
    a0 = pi_sx[3]
    b = pi_sy[:3]
    b0 = pi_sy[3]
    
    d = np.array([a[1]*b[2] - a[2]*b[1], 
                  a[2]*b[0] - a[0]*b[2], 
                  a[0]*b[1] - a[1]*b[0]])
    m = np.array([a0*b[0] - a[0]*b0, 
                  a0*b[1] - a[1]*b0, 
                  a0*b[2] - a[2]*b0])
    
    # 7. Compute rho(x)^2
    d_norm_sq = np.dot(d, d)
    m_norm_sq = np.dot(m, m)
    
    if d_norm_sq < 1e-9:
        rho_sq = np.inf
    else:
        rho_sq = m_norm_sq / d_norm_sq
        
    return bounding_box, rho_sq
```

## Operating characteristics
- **Time Complexity:** Reduced setup costs per Gaussian compared to 3DGS, but slightly higher costs per pixel due to Plücker coordinate calculations [S1]. The operations are exclusively additions and multiplications, except for one division, making them fast and trivial to differentiate [S1].
- **Memory Complexity:** No additional large data structures required beyond standard Gaussian attributes [S1].
- **Performance:** Achieves up to 2× higher frame rates and 2× faster optimization compared to traditional 3DGS on common benchmarks [S1].
- **Strengths:** Numerically stable for degenerate splats (vanishing axes); perspective-correct rendering; no matrix inversion required for evaluation; compatible with rasterization pipelines for real-time performance [S1].
- **Limitations:** Compared to Kerbl et al. [KKLD23], this method incurs reduced setup costs per Gaussian but slightly higher costs per pixel, which is a desirable tradeoff whenever graphics primitives cover few pixels [S1].
- **When to use:** When perspective accuracy is critical (e.g., close-up views) and numerical stability during optimization is required, especially if degenerate Gaussians are expected [S1].

## Background
This method was introduced by the authors of "Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency" [S1]. It extends the perspectively correct approach of Weyrich et al. [WHA*07] and Sigg et al. [SWBG06], which were originally designed for 2D Gaussian splats, to non-degenerate 3D Gaussians [S1]. Prior methods like 3DGS [KKLD23] used affine approximations that caused perspective distortion, while ray-tracing approaches [MLMP*24] were too slow, and other rasterization attempts suffered from numerical instability due to matrix inversions [S1].

## Sources
[S1] Efficient Perspective‐Correct 3D Gaussian Splatting Using Hybrid Transparency, https://doi.org/10.1111/cgf.70014, fetched 2026-10-30
