# Ellipsoid Signed Distance Function

Also called: Ellipsoid SDF, Ellipsoidal Prior SDF, 2D Disk SDF (degenerate case)

## Overview
The Ellipsoid Signed Distance Function (SDF) computes the Euclidean distance from a query point to the surface of a tri-axial ellipsoid, supporting both watertight solids and degenerate non-watertight geometries like 2D disks [S1][S2, S3, unofficial]. It extends the [Sphere Signed Distance Function](1237-sphere-signed-distance-function.md) by handling anisotropic scaling via three independent semi-axes, and differs from the [Signed Box Distance Function](1092-signed-box-distance-function.md) by providing smooth curvature rather than piecewise linear faces [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Query point $\mathbf{p} = (x, y, z)$ in world space; semi-axes radii $\mathbf{r} = (r_x, r_y, r_z)$ where $r_i > 0$ for a solid ellipsoid, or one $r_i = 0$ for a 2D disk [S1][S2, S3, unofficial].
*   **Output:** Signed distance $d(\mathbf{p})$ where $d < 0$ inside, $d = 0$ on surface, and $d > 0$ outside [S1][S2, S3, unofficial].

**Data Structures:**
*   Vectors $\mathbf{p}$ and $\mathbf{r}$ are 3D floating-point arrays [G].
*   Intermediate scalars $k_1$ and $k_2$ are single-precision floats [G].

**Steps:**
1.  **Transform to Local Space:** If the ellipsoid is transformed by matrix $M$, compute $\mathbf{p}' = M^{-1}\mathbf{p}$ [G]. If the ellipsoid is axis-aligned and centered at the origin, $\mathbf{p}' = \mathbf{p}$ [G].
2.  **Compute Norms:**
    *   $k_1 = \|\mathbf{p}' / \mathbf{r}\| = \sqrt{(p'_x/r_x)^2 + (p'_y/r_y)^2 + (p'_z/r_z)^2}$ [S2, S3, unofficial].
    *   $k_2 = \|\mathbf{p}' / \mathbf{r}^2\| = \sqrt{(p'_x/r_x^2)^2 + (p'_y/r_y^2)^2 + (p'_z/r_z^2)^2}$ [S2, S3, unofficial].
3.  **Calculate Distance:** $d = \frac{k_1(k_1 - 1.0)}{k_2}$ [S2, S3, unofficial].
4.  **Handle Degeneracy (2D Disk):** If $r_z = 0$, the ellipsoid becomes a 2D disk in the $xy$-plane [S1]. The standard SDF formula becomes singular or undefined for points off the plane [S1]. Instead, use the Signed Directional Distance Function (SDDF) for ray intersection [S1]. Let $\mathbf{v}'$ be the ray direction in local space [S1]. Check intersection indicator: $i(\mathbf{p}', \mathbf{v}') = (r_x r_y v'_z)^2 - r_x^2 w'_z^2 - r_y^2 w'_y^2 \ge 0$, where $\mathbf{w}' = \mathbf{p}' \times \mathbf{v}'$ [S1]. If intersecting, $d = -\frac{p'_z}{v'_z}$ [S1]. If $v'_z = 0$, $d = \infty$ (no intersection) [S1]. If the ray points away from the disk ($v'_z > 0, p'_z \le 0$ or $v'_z < 0, p'_z \ge 0$), the formula yields invalid negative values and indicates no intersection [S1].

**Pseudocode (Accurate Version):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ellipsoid_sdf(p, r):
    """
    Computes the accurate signed distance to a watertight ellipsoid.
    p: vec3, query point in local space.
    r: vec3, semi-axes radii (r_x, r_y, r_z). All must be > 0.
    Returns: float, signed distance.
    """
    # Step 2: Compute k1 = ||p / r||
    u_x = p.x / r.x
    u_y = p.y / r.y
    u_z = p.z / r.z
    k1 = (u_x*u_x + u_y*u_y + u_z*u_z)**0.5
    
    # Step 2: Compute k2 = ||p / r^2||
    inv_r_x = 1.0 / r.x
    inv_r_y = 1.0 / r.y
    inv_r_z = 1.0 / r.z
    
    k2_sq = (u_x * inv_r_x)**2 + (u_y * inv_r_y)**2 + (u_z * inv_r_z)**2
    k2 = k2_sq**0.5
    
    # Step 3: Accurate distance formula
    d = k1 * (k1 - 1.0) / k2
    
    return d
```

**Parameters:**
*   $\mathbf{r}$: Semi-axes lengths, where typical values depend on scene scale and $r_i > 0$ for solid ellipsoids [S2, S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Singularity at Center:** At $\mathbf{p} = \mathbf{0}$, $k_1 = 0$ and $k_2$ is finite, yielding $d = 0$ [G]. The gradient is undefined at the center, requiring guards if normals are computed directly from the formula [G].
*   **Division by Zero:** If any $r_i = 0$, the normalization step divides by zero [S1]. The accurate formula also divides by $k_2$, which may become numerically unstable if the ellipsoid is very flat [S2, unofficial].
*   **2D Disk Orientation:** The SDDF for a 2D disk assumes the disk lies in the $xy$-plane ($r_z=0$) [S1]. For arbitrary orientations, the ray must be transformed into the local frame first [S1].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query [G].
*   **Memory Complexity:** $O(1)$ [G].
*   **Strengths:** Supports arbitrary aspect ratios [S2, S3, unofficial].
*   **Limitations:** Degenerate cases (disks) require special SDDF handling [S1]. The accurate formula may exhibit numerical instability for very flat ellipsoids [S2, unofficial].
*   **When to use:** When modeling smooth, curved, anisotropic objects or thin surfaces (walls, curtains) that cannot be represented by boxes or spheres [S1][S2, unofficial].
*   **When not to use:** For simple spheres (use [Sphere SDF](1237-sphere-signed-distance-function.md)) or axis-aligned boxes (use [Box SDF](1092-signed-box-distance-function.md)) where simpler primitives suffice [S2, S3, unofficial].

## Background
The ellipsoid SDF is a fundamental primitive in Signed Distance Field (SDF) rendering, extending the sphere SDF to handle anisotropic scaling [S2, S3, unofficial]. The accurate formula $d = \frac{k_1(k_1-1.0)}{k_2}$ is widely used in ray marching and implicit surface rendering [S2, unofficial]. The ellipsoidal prior approach, which includes the 2D disk SDDF for non-watertight objects, was introduced in recent neural rendering literature to handle thin structures like walls and curtains [S1].

## Sources
[S1] Learning Scene-Level Signed Directional Distance Function With Ellipsoidal Priors and Neural Residuals., https://doi.org/10.1109/tpami.2026.3688658, fetched 2026-10-26
[S2] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S3] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
