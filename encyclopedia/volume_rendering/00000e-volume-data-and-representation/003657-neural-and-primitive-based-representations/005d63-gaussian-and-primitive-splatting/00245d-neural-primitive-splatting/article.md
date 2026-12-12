# Neural Primitive Splatting

Also called: Neural Density Field with Splattable Primitives, Neural Primitives, Splattable Neural Primitives, Splatting Neural Primitives

## Overview
Neural Primitive Splatting is a volumetric rendering method that reconciles the expressivity of neural radiance fields with the efficiency of primitive-based splatting [S1, unofficial]. Each primitive is bounded by an ellipsoid and contains a shallow neural network that defines a spatially varying density field, allowing for exact analytical integration along view rays to compute perspectively accurate splatting kernels without costly ray marching [S1, unofficial]. Unlike [Splat the Net](3241-splat-the-net.md), which splats Gaussian functions with neural augmentations, this method represents the volumetric kernel itself (the density distribution) as a neural network, making the primitive fundamentally neural [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $N$ neural primitives $\{P_i\}$, each defined by an ellipsoid bounding volume and a neural density network; camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$) [S1, unofficial].
*   **Output:** Pixel color and opacity via front-to-back compositing [S1, unofficial].

**Data Structures**
Each primitive $P_i$ is defined by:
*   **Geometry:**
    *   Center $\mathbf{x}_B \in \mathbb{R}^3$ [S1, unofficial].
    *   Scaling vector $\mathbf{s}_B \in \mathbb{R}^3$ along principal axes [S1, unofficial].
    *   Rotation quaternion $\mathbf{q}_B \in \mathbb{R}^4$ [S1, unofficial].
*   **Neural Density Field Parameters:**
    *   Weight matrix $W_1 \in \mathbb{R}^{N_\sigma \times 3}$ [S1, unofficial].
    *   Weight matrix $W_2 \in \mathbb{R}^{1 \times N_\sigma}$ [S1, unofficial].
    *   Bias vector $\mathbf{b}_1 \in \mathbb{R}^{N_\sigma}$ [S1, unofficial].
    *   Bias scalar $b_2 \in \mathbb{R}$ [S1, unofficial].
    *   Total parameters per primitive: 99 (with $N_\sigma=8$) [S1, unofficial].

**Parameters**
*   Hidden layer width $N_\sigma = 8$ [S1, unofficial].
*   Frequency multiplier $\omega_0 = 30$ [S1, unofficial].
*   Spherical Harmonics bands for color: 4 [S1, unofficial].
*   Training iterations: 100k [S1, unofficial].

**Algorithm Steps**

1.  **Primitive Selection:** Identify all primitives $P_i$ whose bounding ellipsoid $B$ intersects the view ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1, unofficial].
2.  **Ray-Ellipsoid Intersection:** Compute the entry distance $t_{in}$ and exit distance $t_{out}$ analytically for each intersecting ellipsoid [S1, unofficial].
3.  **Density Integral Calculation:** Compute the accumulated density $\hat{\alpha}$ along the ray segment $[t_{in}, t_{out}]$ using the closed-form antiderivative $S(t; \mathbf{o}, \mathbf{d})$ of the neural density field [S1, unofficial].
    *   The density field $\sigma(\mathbf{x})$ is defined within the ellipsoid $B$ as:
        $$ \sigma(\mathbf{x}) = f_\sigma\left(\frac{\mathbf{x} - \mathbf{x}_B}{\|\mathbf{x}_B\|_\infty}\right) $$
        where $f_\sigma$ is the neural network [S1, unofficial]. *Note: The source text uses $\|\mathbf{x}_B\|_\infty$ in the denominator, but context implies normalization by the ellipsoid bounds involving $\mathbf{s}_B$ to ensure $f_\sigma$ operates on a centered and uniformly scaled domain* [S1, unofficial].
    *   The neural network $f_\sigma$ is defined as:
        $$ f_\sigma(\mathbf{x}) = W_2 \left( \cos \left( \omega_0 \left( W_1(\mathbf{x}) + \mathbf{b}_1) \right) \right) + \mathbf{b}_2 \right) $$
        where $\omega_0$ is a fixed boosting frequency [S1, unofficial].
    *   The closed-form antiderivative $S(t; \mathbf{o}, \mathbf{d})$ is:
        $$ S(t; \mathbf{o}, \mathbf{d}) = [W_2 \oslash (\omega_0 \cdot W_1(\mathbf{d}))] \sin(\omega_0 (t \cdot W_1(\mathbf{d}) + W_1(\mathbf{o}) + \mathbf{b}_1)) + t \cdot b_2 $$
        where $\oslash$ denotes elementwise division [S1, unofficial].
    *   The accumulated density is:
        $$ \hat{\alpha}(t_{in}, t_{out}, \mathbf{o}, \mathbf{d}) = S(t_{out}; \mathbf{o}, \mathbf{d}) - S(t_{in}; \mathbf{o}, \mathbf{d}) $$
4.  **Splatting Kernel Alpha:** Compute the opacity contribution $\alpha$ for the primitive:
    $$ \alpha(\mathbf{r}) = 1 - \exp(-\max(0, \hat{\alpha}(t_{in}, t_{out}, \mathbf{o}, \mathbf{d}))) $$
    Clamping to zero ensures nonnegative accumulated density [S1, unofficial].
5.  **Compositing:** Sort primitives by depth and accumulate pixel color using standard front-to-back volume rendering compositing [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def quat_to_rot(q):
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def ray_ellipsoid_intersection(o, d, center, scales, quat):
    """Compute entry and exit distances for a ray intersecting an ellipsoid."""
    R = quat_to_rot(quat)
    # Transform ray to local space
    o_local = R.T @ (o - center)
    d_local = R.T @ d
    # Scale to unit sphere
    o_scaled = o_local / scales
    d_scaled = d_local / scales
    # Solve quadratic |o_scaled + t * d_scaled|^2 = 1
    a = np.dot(d_scaled, d_scaled)
    b = 2.0 * np.dot(o_scaled, d_scaled)
    c = np.dot(o_scaled, o_scaled) - 1.0
    disc = b*b - 4*a*c
    if disc < 0:
        return None, None
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)
    return min(t1, t2), max(t1, t2)

def compute_antiderivative(t, o, d, W1, b1, W2, b2, omega0):
    """Compute S(t; o, d) for the neural density field."""
    # W1 @ d and W1 @ o are vectors of shape (N_sigma,)
    W1d = W1 @ d
    W1o = W1 @ o
    # Argument for sine
    arg = omega0 * (t * W1d + W1o + b1)
    # Coefficient: W2 / (omega0 * W1(d))
    # W2 is (1, N_sigma), W1d is (N_sigma,). Elementwise division.
    # Add small epsilon to avoid division by zero [G]
    denom = omega0 * W1d + 1e-8
    coeff = W2[0] / denom
    sin_term = np.sin(arg)
    # Sum over hidden units to get scalar antiderivative
    hidden_antideriv = np.sum(coeff * sin_term)
    linear_term = t * b2
    return hidden_antideriv + linear_term

def render_primitive(ray_o, ray_d, primitive):
    """Render a single neural primitive along a ray."""
    t_in, t_out = ray_ellipsoid_intersection(
        ray_o, ray_d, primitive.center, primitive.scales, primitive.quat
    )
    if t_in is None:
        return 0.0, np.array([0.0, 0.0, 0.0])

    S_out = compute_antiderivative(t_out, ray_o, ray_d,
                                   primitive.W1, primitive.b1,
                                   primitive.W2, primitive.b2,
                                   primitive.omega0)
    S_in = compute_antiderivative(t_in, ray_o, ray_d,
                                  primitive.W1, primitive.b1,
                                  primitive.W2, primitive.b2,
                                  primitive.omega0)

    alpha_hat = S_out - S_in
    alpha_hat = max(0.0, alpha_hat)
    alpha = 1.0 - math.exp(-alpha_hat)
    return alpha, primitive.color

def render_scene(primitives, ray_o, ray_d):
    """Render scene by compositing primitives."""
    intersecting = []
    for p in primitives:
        t_in, t_out = ray_ellipsoid_intersection(ray_o, ray_d, p.center, p.scales, p.quat)
        if t_in is not None:
            intersecting.append((p, t_in, t_out))
    intersecting.sort(key=lambda x: x[1])

    color = np.array([0.0, 0.0, 0.0])
    accumulated_alpha = 0.0

    for p, t_in, t_out in intersecting:
        alpha, p_color = render_primitive(ray_o, ray_d, p)
        T = 1.0 - accumulated_alpha
        color += p_color * alpha * T
        accumulated_alpha += alpha * T
        if accumulated_alpha >= 1.0:
            break
    return color
```

**Edge Cases and Pitfalls**
*   **Division by Zero:** In the antiderivative formula, division by $\omega_0 \cdot W_1(\mathbf{d})$ occurs. If any component of $W_1(\mathbf{d})$ is zero, numerical instability arises. The initialization $W_1 \sim U(-1/3, 1/3)$ and $\omega_0=30$ helps mitigate this [S1, unofficial].
*   **Normalization:** The density field normalization uses $\|\mathbf{x}_B\|_\infty$ in the source text, but context implies normalization by ellipsoid bounds involving $\mathbf{s}_B$ [S1, unofficial].
*   **Non-negative Density:** The accumulated density $\hat{\alpha}$ is clamped to zero before computing opacity to ensure non-negativity [S1, unofficial].

**Population Control**
*   **Densification:** Duplicate or split primitives when the gradient magnitude of the network weights exceeds a threshold [S1, unofficial].
*   **Pruning:** Primitives with low gradients are pruned [S1, unofficial].
*   **Difference from 3DGS:** Unlike 3DGS, which uses gradients of primitive screen-space locations, this method relies on the gradient magnitude of the network weights. No opacity resetting is used [S1, unofficial].

**Training Loss**
*   Standard 3DGS loss function plus a geometric regularization term [S1, unofficial].
*   The regularization penalizes extreme anisotropy by minimizing the standard deviation of the components of the scale vector $\mathbf{s}_B$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is efficient due to closed-form integration, avoiding ray marching. Complexity is linear in the number of intersecting primitives per pixel.
*   **Memory Complexity:** Each primitive has 99 parameters, which is ~1.6× more than Gaussian primitives in 3DGS, but the total number of primitives is ~10× fewer [S1, unofficial].
*   **Measured Performance:**
    *   **Tanks & Temples:** PSNR 23.59 (vs 23.14 for 3DGS), FPS 158 (vs 188 for 3DGS), Memory 80 MB (vs 411 MB for 3DGS) [S1, unofficial].
    *   **General:** Matches quality and speed of 3DGS while using 10× fewer primitives and 6× fewer parameters [S1, unofficial].
*   **Strengths:** Perspectively accurate results (unlike 3DGS affine approximation); multi-view consistency by construction (unlike light-field-style approaches); high compactness [S1, unofficial].
*   **Limitations:** Slower convergence than Gaussian-based methods due to complex optimization landscape, requiring 100k training iterations [S1, unofficial].
*   **When to use:** Novel-view synthesis on synthetic (Synthetic NeRF) and real datasets (Mip-NeRF360, Tanks & Temples, Deep Blending) where memory efficiency and compactness are prioritized [S1, unofficial].

## Background
*   **Origin:** Introduced in "Splat the Net: Radiance Fields with Splattable Neural Primitives" [S1, unofficial].
*   **History:** Bridges the gap between neural radiance fields (expressive but slow) and primitive-based splatting (fast but less expressive) [S1, unofficial]. It is the first method to represent the volumetric kernel itself as a neural network rather than splatting Gaussian functions with neural augmentations [S1, unofficial].
*   **Usage:** Novel-view synthesis on synthetic and real-world datasets [S1, unofficial].

## Sources
[S1] Splat the Net: Radiance Fields with Splattable Neural Primitives, https://doi.org/10.48550/arxiv.2510.08491, fetched 2026-10-26 (unofficial)
