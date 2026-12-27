# Inverted Sphere Parameterization

Also called: Inverse sphere parameterization, Inverted Sphere Parametrization, Inverted Sphere Parametrization for Complex Backgrounds, Outer volume parameterization, Unbounded Scene Handling (Switch-NeRF)

## Overview
Inverted Sphere Parameterization is a spatial mapping technique that enables Neural Radiance Fields (NeRF) to model unbounded 360° scenes by partitioning space into a bounded inner volume (foreground) and an unbounded outer volume (background) [S2, unofficial]. Unlike standard NeRF, which assumes the entire scene fits within a fixed bounding box, this method re-parameterizes points outside a unit sphere into a bounded 4D space, preventing the loss of background detail or resolution artifacts caused by large dynamic depth ranges [S2, unofficial]. It is the core component of NeRF++ for handling background environments [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A camera ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; two NeRF networks: $\text{NeRF}_{in}$ for the inner volume and $\text{NeRF}_{out}$ for the outer volume [S2, unofficial].
*   **Output:** The accumulated color $C(\mathbf{r})$ for the ray [S2, unofficial].

**Data Structures**
*   **Inner Volume:** Modeled in standard Euclidean coordinates. Bounded by a unit sphere ($r \le 1$) [S2, unofficial].
*   **Outer Volume:** Modeled using the inverted sphere parameterization. A 3D point $\mathbf{x} = (x, y, z)$ with radius $r = \|\mathbf{x}\| > 1$ is mapped to a quadruple $(x_0, y_0, z_0, 1/r)$ [S2, unofficial].
    *   $(x_0, y_0, z_0)$ is a unit vector in the same direction as $\mathbf{x}$, i.e., $(x_0, y_0, z_0) = \mathbf{x}/r$ [S2, unofficial].
    *   $1/r$ is the inverse radius, bounded in $(0, 1]$ [S2, unofficial].
    *   All components are bounded: $x_0, y_0, z_0 \in [-1, 1]$ and $1/r \in (0, 1]$ [S2, unofficial].
*   **Geometric Primitives:**
    *   Point $\mathbf{a}$: Intersection of the ray with the unit sphere [S2, unofficial].
    *   Point $\mathbf{b}$: Midpoint of the chord formed by the ray's intersection with the unit sphere [S2, unofficial].

**Numbered Steps**
1.  **Split the Rendering Integral:** The total color $C(\mathbf{r})$ is computed as the sum of contributions from the inner volume (terms i and ii) and the outer volume (term iii) [S2, unofficial]:
    $$
    C(\mathbf{r}) = \underbrace{\int_{t=0}^{t'} \sigma_{in}(\mathbf{o} + t\mathbf{d}) \cdot c_{in}(\mathbf{o} + t\mathbf{d}, \mathbf{d}) \cdot e^{-\int_{s=0}^t \sigma_{in}(\mathbf{o} + s\mathbf{d}) ds} dt}_{\text{(i)}} + \underbrace{e^{-\int_{s=0}^{t'} \sigma_{in}(\mathbf{o} + s\mathbf{d}) ds}}_{\text{(ii)}} \cdot \underbrace{\int_{t=t'}^{\infty} \sigma_{out}(\mathbf{p}_{out}) \cdot c_{out}(\mathbf{p}_{out}, \mathbf{d}) \cdot e^{-\int_{s=t'}^t \sigma_{out}(\mathbf{p}_{out}(s)) ds} dt}_{\text{(iii)}}
    $$
    where $t'$ is the distance to the unit sphere intersection [S2, unofficial].

2.  **Compute Inner Volume Contribution (Terms i and ii):**
    *   Sample points along the ray from $t=0$ to $t'$.
    *   Evaluate $\sigma_{in}$ and $c_{in}$ using standard Euclidean coordinates $\mathbf{o} + t\mathbf{d}$.
    *   Compute the accumulated color and transmittance up to $t'$ [S2, unofficial].

3.  **Compute Outer Volume Contribution (Term iii):**
    *   **Find Intersection $\mathbf{a}$:** Solve for $t_a$ such that $\|\mathbf{o} + t_a\mathbf{d}\| = 1$. The intersection point is $\mathbf{a} = \mathbf{o} + t_a\mathbf{d}$ [S2, unofficial].
    *   **Find Chord Midpoint $\mathbf{b}$:** Solve for $t_b$ such that $\mathbf{d}^T(\mathbf{o} + t_b\mathbf{d}) = 0$. The midpoint is $\mathbf{b} = \mathbf{o} + t_b\mathbf{d}$ [S2, unofficial].
    *   **Sample Inverse Radius:** Sample $K$ points $u_k$ uniformly from the interval $(0, 1]$ representing $1/r$ [S2, unofficial].
    *   **Map to 3D Coordinates:** For each sampled $u_k = 1/r$, compute the 3D direction $(x_0, y_0, z_0)$ by rotating vector $\mathbf{a}$ along the axis $\mathbf{b} \times \mathbf{d}$ by angle $\omega_k$ [S2, unofficial]:
        $$
        \omega_k = \arcsin(\|\mathbf{b}\|) - \arcsin(\|\mathbf{b}\| \cdot u_k)
        $$
        The input to the outer NeRF is $(x_0, y_0, z_0, u_k)$ [S2, unofficial].
    *   **Evaluate Outer NeRF:** Query $\sigma_{out}$ and $c_{out}$ using the mapped coordinates [S2, unofficial].
    *   **Integrate:** Perform standard volumetric rendering integration for the outer volume using the sampled points and their corresponding $\sigma_{out}, c_{out}$ values [S2, unofficial].

4.  **Composite:** Combine the inner and outer contributions using the transmittance from the inner volume as the initial transmittance for the outer volume integration [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_outer_coords(ray_o, ray_d, num_samples=32):
    """
    Computes the 3D coordinates for the outer volume given a ray and sampled inverse radii.
    Assumes camera origin ||ray_o|| < 1 (inside unit sphere) [S2, unofficial].
    """
    # 1. Find intersection with unit sphere (point a)
    # Solve ||o + t*d||^2 = 1 => t^2 + 2(o.d)t + ||o||^2 - 1 = 0
    a_coef = 1.0
    b_coef = 2.0 * np.dot(ray_o, ray_d)
    c_coef = np.dot(ray_o, ray_o) - 1.0
    discriminant = b_coef**2 - 4 * a_coef * c_coef
    if discriminant < 0:
        return np.zeros((num_samples, 4))
        
    sqrt_disc = math.sqrt(discriminant)
    t_a = (-b_coef - sqrt_disc) / (2 * a_coef)
    point_a = ray_o + t_a * ray_d
    
    # 2. Find midpoint of the chord (point b)
    # Solve d . (o + t*b) = 0 => t = - (d.o) / (d.d)
    t_b = -np.dot(ray_d, ray_o)
    point_b = ray_o + t_b * ray_d
    
    # 3. Sample inverse radii 1/r in (0, 1]
    u = np.linspace(1e-6, 1.0, num_samples)
    
    # 4. Compute rotation angle for each sample
    norm_b = np.linalg.norm(point_b)
    clip_b_u = np.clip(norm_b * u, -1.0, 1.0)
    omega = np.arcsin(np.clip(norm_b, -1.0, 1.0)) - np.arcsin(clip_b_u)
    
    # 5. Rotate vector a along axis (b x d) by angle omega
    axis = np.cross(point_b, ray_d)
    norm_axis = np.linalg.norm(axis)
    
    coords = np.zeros((num_samples, 4))
    if norm_axis < 1e-8:
        # Degenerate case: ray passes through origin or b is parallel to d
        coords[:, :3] = point_a / np.linalg.norm(point_a)
    else:
        k = axis / norm_axis
        v = point_a
        cos_w = np.cos(omega)
        sin_w = np.sin(omega)
        # Rodrigues' rotation formula
        k_cross_v = np.cross(k, v)
        k_dot_v = np.dot(k, v)
        rotated_v = (v * cos_w[:, None]) + (k_cross_v * sin_w[:, None]) + (k * k_dot_v * (1 - cos_w[:, None]))
        coords[:, :3] = rotated_v
    coords[:, 3] = u
    return coords

def render_inverted_sphere(ray_o, ray_d, nerf_in, nerf_out, num_samples_inner=64, num_samples_outer=32):
    """
    Renders a ray using Inverted Sphere Parameterization.
    """
    # 1. Inner Volume Rendering
    a_coef = 1.0
    b_coef = 2.0 * np.dot(ray_o, ray_d)
    c_coef = np.dot(ray_o, ray_o) - 1.0
    discriminant = b_coef**2 - 4 * a_coef * c_coef
    if discriminant < 0:
        t_prime = 0.0
    else:
        sqrt_disc = math.sqrt(discriminant)
        t_prime = (-b_coef - sqrt_disc) / (2 * a_coef)
        
    t_inner = np.linspace(0, t_prime, num_samples_inner)
    points_inner = ray_o + t_inner[:, None] * ray_d[None, :]
    
    sigma_in, c_in = nerf_in(points_inner)
    delta_t = t_inner[1] - t_inner[0] if num_samples_inner > 1 else 0
    alpha_in = 1 - np.exp(-sigma_in * delta_t)
    T_in = np.exp(-np.cumsum(sigma_in * delta_t))
    T_in = np.concatenate(([1.0], T_in[:-1]))
    color_in = np.sum(T_in[:, None] * alpha_in[:, None] * c_in, axis=0)
    transmittance_to_outer = T_in[-1]
    
    # 2. Outer Volume Rendering
    mapped_coords = compute_outer_coords(ray_o, ray_d, num_samples_outer)
    sigma_out, c_out = nerf_out(mapped_coords)
    
    # Compute physical distance t along the ray for each sample u
    # ||o + t*d|| = 1/u => t^2 + 2(o.d)t + ||o||^2 - 1/u^2 = 0
    od = np.dot(ray_o, ray_d)
    oo = np.dot(ray_o, ray_o)
    u_vals = mapped_coords[:, 3]
    inside_sqrt = od**2 - oo + 1.0 / (u_vals**2)
    inside_sqrt = np.maximum(inside_sqrt, 0)
    t_outer = -od + np.sqrt(inside_sqrt)
    
    # Sort for monotonic integration
    sort_idx = np.argsort(t_outer)
    t_outer = t_outer[sort_idx]
    sigma_out = sigma_out[sort_idx]
    c_out = c_out[sort_idx]
    
    # Integration from t_prime to infinity
    t_outer_full = np.concatenate(([t_prime], t_outer))
    delta_t_outer = np.diff(t_outer_full)
    alpha_out = 1 - np.exp(-sigma_out * delta_t_outer)
    sigma_delta = sigma_out * delta_t_outer
    cum_sigma_delta = np.cumsum(sigma_delta)
    T_outer_factor = np.exp(-cum_sigma_delta)
    T_outer = transmittance_to_outer * np.concatenate(([1.0], T_outer_factor[:-1]))
    color_out = np.sum(T_outer[:, None] * alpha_out[:, None] * c_out, axis=0)
    
    total_color = color_in + color_out
    return total_color
```

**Parameters**
*   **Inner Volume Boundary:** Unit sphere ($r=1$) [S2, unofficial].
*   **Outer Volume Parameter Range:** $1/r \in (0, 1]$ [S2, unofficial].
*   **Sampling:** Uniform sampling of $1/r$ in $(0, 1]$ [S2, unofficial]. Some implementations using a radius 3 boundary sample in $(0, 1/3]$ [S1, unofficial].
*   **Number of Samples:** 32 samples for the outer volume are commonly used [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Ray Origin at Center:** If the camera origin is at the origin $(0,0,0)$, the chord midpoint $\mathbf{b}$ is the origin, and $\|\mathbf{b}\|=0$. The rotation axis $\mathbf{b} \times \mathbf{d}$ is zero, and the direction $(x_0, y_0, z_0)$ defaults to the ray direction [S2, unofficial].
*   **Precision:** The re-parameterization ensures all inputs to the MLP are bounded in $[-1, 1]$, improving numeric stability compared to unbounded Euclidean coordinates [S2, unofficial].
*   **Degenerate Geometry:** If the ray does not intersect the unit sphere (e.g., camera is outside and ray points away), the outer volume contribution is zero or undefined. Standard NeRF++ assumes cameras are inside the unit sphere [S2, unofficial].

## Subtopics

### Background Inversion for Unit Sphere
A sibling method that also partitions the scene into inner and outer volumes but uses a different parameterization for the outer volume (typically a simple contraction or inversion) [S1, unofficial]. Choose Inverted Sphere Parameterization when view-dependent background effects are significant and the background is complex; choose Background Inversion when a simpler, less parameterized background is sufficient.

### Mip-NeRF 360 Contraction
Used in hash-based variants (e.g., Switch-NeRF++) for the background. It contracts unbounded space into a unit sphere using a different mapping ($x \to \frac{2}{1+1/\|x\|} \frac{x}{\|x\|}$) [S3]. Choose this when using hash grids and needing a simpler, continuous contraction rather than the explicit 4D parameterization of Inverted Sphere.

## Operating characteristics
*   **Time Complexity:** Training is significantly slower than standard NeRF. Training on a node with 4 RTX 2080 Ti GPUs takes approximately 24 hours for a single large-scale scene [S2, unofficial].
*   **Memory Complexity:** Requires storing two separate NeRF networks (inner and outer) [S2, unofficial].
*   **Rendering Speed:** Rendering a single 1280x720 image on one RTX 2080 Ti GPU takes approximately 30 seconds at test time [S2, unofficial].
*   **Strengths:** Effectively models unbounded 360° scenes without losing background detail or suffering from resolution loss due to large depth ranges [S2, unofficial]. Improves numeric stability by bounding inputs [S2, unofficial].
*   **Limitations:** Computationally expensive. Sensitive to camera calibration errors [S2, unofficial]. Requires cameras to be inside the inner volume [S2, unofficial].
*   **When to Use:** For 360° captures of large-scale unbounded scenes where both foreground and background need high fidelity (e.g., Tanks and Temples dataset, light field datasets) [S2, unofficial].
*   **When Not to Use:** For bounded scenes where standard NeRF suffices, or when real-time rendering is required, as a single 1280x720 image takes ~30 seconds on an RTX 2080 Ti [S2, unofficial].

## Background
Inverted Sphere Parameterization was introduced in **NeRF++** by Yu et al. in 2020 [S2, unofficial]. It was developed to address the failure modes of standard NeRF when applied to 360° captures of unbounded scenes, where the assumption that the entire scene fits in a bounded volume leads to either missing background elements or loss of detail [S2, unofficial]. The method was validated on real-world captures from the Tanks and Temples dataset and light field datasets [S2, unofficial]. It has since been adopted in subsequent works such as Switch-NeRF and Switch-NeRF++ for handling background regions in large-scale neural radiance fields [S3].

## Sources
[S1] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
[S2] NeRF++: Analyzing and Improving Neural Radiance Fields, https://doi.org/10.48550/arxiv.2010.07492, fetched 2026-10-26 (unofficial)
[S3] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
