# Ray-Ellipsoid Intersection

Also called: Ellipsoid Ray Intersection, Ellipsoid Ray Intersection via Quadratic Equation, Ellipsoid intersection roots, Proof of Proposition 2, Ray-Ellipsoid Intersection via Sphere Mapping, intersectRayEllipsoid

## Overview
Ray-Ellipsoid Intersection computes the intersection point(s) between a parametric ray and an oriented, scaled ellipsoid by solving a quadratic equation [S1][S2, unofficial]. It determines whether a ray intersects a specific primitive and, if so, at what distance, which is fundamental for ray tracing and volume rendering [S1][S2, unofficial]. It sets itself apart from general implicit surface methods by exploiting the ellipsoid's specific algebraic structure to reduce the intersection test to a simple quadratic solver, often via a transformation to a unit sphere [S2, S3, unofficial]. Unlike [Kalra & Barr Implicit Surface Intersection](1278-kalra-barr-implicit-surface-intersection.md) which handles general quadrics, this method is specialized for ellipsoids, and unlike [SDF Raycast Collision Detection](2417-sdf-raycast-collision-detection.md) which may use iterative steps, this method provides an analytical closed-form solution [S1][S2, unofficial].

## How it works
The method determines the intersection of a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ with an ellipsoid $\mathcal{E}$ defined by a center $\mathbf{c}$, a rotation matrix $\mathbf{R}$, and scale factors $\mathbf{s} = [s_x, s_y, s_z]$ [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   Ray origin $\mathbf{o} \in \mathbb{R}^3$ [S2, unofficial].
*   Ray direction $\mathbf{d} \in \mathbb{R}^3$ (typically normalized) [S2, unofficial].
*   Ellipsoid center $\mathbf{c} \in \mathbb{R}^3$ [S2, unofficial].
*   Ellipsoid rotation matrix $\mathbf{R} \in \mathbb{R}^{3 \times 3}$ (orthonormal) [S2, unofficial].
*   Ellipsoid scale vector $\mathbf{s} = [s_x, s_y, s_z]$ [S2, unofficial].
*   Optional: Epsilon $\epsilon$ for numerical stability (default $10^{-5}$) [S2, unofficial].

**Outputs:**
*   Boolean indicating intersection existence [S2, unofficial].
*   Distance $t$ to the closest intersection point (if it exists and is in front of the ray origin) [S2, unofficial].
*   Intersection point $\mathbf{p}_{hit}$ in world space [S3, unofficial].
*   Surface normal $\mathbf{n}_{hit}$ in world space (optional, derived from the hit point) [S3, unofficial].

### Data Structures
The ellipsoid is represented by its transformation matrices to map between world and local frames [S2, S3, unofficial].
*   **World-to-Local Transform ($\mathbf{W}_{toL}$):** Maps world coordinates to the ellipsoid's local frame (where the ellipsoid is a unit sphere) [S2, unofficial].
    $$ \mathbf{W}_{toL} = \begin{bmatrix} \mathbf{S}^{-1}\mathbf{R}^\top & -\mathbf{S}^{-1}\mathbf{R}^\top\mathbf{c} \\ \mathbf{0}^\top & 1 \end{bmatrix} $$
    Where $\mathbf{S} = \text{diag}(s_x, s_y, s_z)$ [S2, unofficial].
*   **Local-to-World Transform ($\mathbf{L}_{toW}$):** Maps local coordinates back to world space [S2, unofficial].
    $$ \mathbf{L}_{toW} = \begin{bmatrix} \mathbf{R}\mathbf{S} & \mathbf{c} \\ \mathbf{0}^\top & 1 \end{bmatrix} $$
    [S2, unofficial].

### Method 1: Sphere Mapping (Transformation Approach)
This approach transforms the ray into the ellipsoid's local space, where the ellipsoid becomes a unit sphere, performs a standard ray-sphere intersection, and transforms the result back [S2, S3, unofficial].

1.  **Transform Ray:**
    Transform the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ into the local space of the ellipsoid [S2, unofficial].
    $$ \mathbf{o}_{local} = \mathbf{S}^{-1}\mathbf{R}^\top (\mathbf{o} - \mathbf{c}) $$
    $$ \mathbf{d}_{local} = \mathbf{S}^{-1}\mathbf{R}^\top \mathbf{d} $$
    [S2, unofficial]. Note: $\mathbf{d}_{local}$ is typically normalized if treating as a unit sphere intersection with specific distance metrics [S3, unofficial].

2.  **Ray-Sphere Intersection:**
    Intersect the transformed ray with a sphere of radius $r$ (typically $r=1$ for a unit sphere) centered at the origin [S3, unofficial].
    The quadratic equation for ray-sphere intersection is $A t^2 + B t + C = 0$, where:
    $$ A = \mathbf{d}_{local} \cdot \mathbf{d}_{local} $$
    $$ B = 2 (\mathbf{o}_{local} \cdot \mathbf{d}_{local}) $$
    $$ C = (\mathbf{o}_{local} \cdot \mathbf{o}_{local}) - r^2 $$
    [S2, S3, unofficial].

3.  **Solve Quadratic:**
    Compute the discriminant:
    $$ \Delta = B^2 - 4AC $$
    If $\Delta < 0$, there is no intersection [S2, unofficial].
    If $\Delta \ge 0$, compute roots:
    $$ t_1 = \frac{-B - \sqrt{\Delta}}{2A} $$
    $$ t_2 = \frac{-B + \sqrt{\Delta}}{2A} $$
    [S2, unofficial]. Handle degenerate cases where $A \approx 0$ by setting $A = \epsilon$ [S2, unofficial].

4.  **Select Valid Root:**
    If both $t_1 < 0$ and $t_2 < 0$, the intersection is behind the ray origin; return no intersection [S2, unofficial].
    Otherwise, select the smallest non-negative $t$:
    $$ t_{hit} = \min(t_1, t_2) \quad \text{if } t_1 \ge 0 \text{ or } t_2 \ge 0 $$
    If $|t_1 - t_2| < \epsilon$, treat them as equal [S2, unofficial].

5.  **Compute Hit Point and Normal:**
    Calculate the hit point in local space:
    $$ \mathbf{p}_{local} = \mathbf{o}_{local} + t_{hit} \mathbf{d}_{local} $$
    [S3, unofficial].
    Calculate the normal in local space. For a sphere centered at the origin, the normal is parallel to the position vector:
    $$ \mathbf{n}_{local} = \text{normalize}(\mathbf{p}_{local}) $$
    [S3, unofficial].
    Transform the hit point back to world space:
    $$ \mathbf{p}_{world} = \mathbf{R}\mathbf{S}\mathbf{p}_{local} + \mathbf{c} $$
    [S2, S3, unofficial].
    Transform the normal back to world space using the inverse transpose of the linear part of the transformation matrix [G].
    $$ \mathbf{n}_{world} = \text{normalize}( (\mathbf{R}\mathbf{S})^{-T} \mathbf{n}_{local} ) = \text{normalize}( \mathbf{S}^{-1}\mathbf{R}^\top \mathbf{n}_{local} ) $$
    [G].

### Method 2: Direct Quadratic Formulation (SDDF Approach)
This method derives the quadratic equation directly in the world frame or a mixed frame, often used in Signed Directional Distance Function (SDDF) contexts [S1].

1.  **Define Local Frame Point:**
    Let $\mathbf{q}$ be the intersection point in the local ellipsoid frame:
    $$ \mathbf{q} = \mathbf{R}^\top (\mathbf{p} + f \mathbf{v} - \mathbf{c}) $$
    Where $\mathbf{p}$ is the ray origin, $\mathbf{v}$ is the ray direction, and $f$ is the distance parameter (equivalent to $t$) [S1].

2.  **Ellipsoid Constraint:**
    The ellipsoid is defined in the local frame by:
    $$ 0 = \mathbf{q}^\top \mathbf{Q}_1^2 \mathbf{q} - \det \mathbf{Q}_0^2 $$
    [S1]. Here $\mathbf{Q}_1$ and $\mathbf{Q}_0$ are matrices related to the ellipsoid's shape parameters (scales) [S1].

3.  **Form Quadratic Equation:**
    Substituting the expression for $\mathbf{q}$ into the constraint yields a quadratic equation in $f$:
    $$ \frac{\mathbf{v}^\top \mathbf{Q}_1^\top \mathbf{v}'}{2} f^2 + \mathbf{p}^\top \mathbf{Q}_1^\top \mathbf{v}' f + \frac{\mathbf{p}^\top \mathbf{Q}_1^\top \mathbf{p}' - \det \mathbf{Q}_0^2}{2} = 0 $$
    [S1]. The term $\mathbf{v}'$ is implicitly defined through cross-product operations related to $\mathbf{w} = \mathbf{p} \times \mathbf{v}$ in the derivation [S1].

4.  **Solve for Roots:**
    The roots are given by:
    $$ f_{1,2} = -\frac{\sqrt{\alpha} \pm \mathbf{p}^{\top} \mathbf{Q}_1^{\top} \mathbf{v}'}{\mathbf{v}^{\top} \mathbf{Q}_1^{\top} \mathbf{v}'} $$
    [S1].
    The discriminant $\alpha$ is:
    $$ \alpha = i(\mathbf{p}, \mathbf{v}) \det \mathbf{Q}_0^2 $$
    Where $i(\mathbf{p}, \mathbf{v})$ is the intersection indicator [S1].

5.  **Select Solution:**
    According to the SDDF definition, $f_1$ (the root corresponding to the specific sign convention in the derivation) is selected as the valid value [S1].

### Pseudocode (Sphere Mapping Implementation)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_ellipsoid_intersection(o, d, c, R, s, eps=1e-5):
    """
    Compute ray-ellipsoid intersection.
    
    Args:
        o: Ray origin (3,) array.
        d: Ray direction (3,) array.
        c: Ellipsoid center (3,) array.
        R: Ellipsoid rotation matrix (3,3) array.
        s: Ellipsoid scale vector (3,) array [sx, sy, sz].
        eps: Epsilon for numerical stability.
        
    Returns:
        hit: Boolean, True if intersection exists.
        t: Distance to intersection point.
        p_hit: Intersection point in world space.
        n_hit: Normal at intersection point in world space.
    """
    # 1. Inverse Scale and Rotation
    inv_sx, inv_sy, inv_sz = 1.0/s[0], 1.0/s[1], 1.0/s[2]
    
    # Transform origin to local space: o_local = diag(1/s) @ R.T @ (o - c)
    oc = o - c
    o_local_x = inv_sx * (R[0,0]*oc[0] + R[0,1]*oc[1] + R[0,2]*oc[2])
    o_local_y = inv_sy * (R[1,0]*oc[0] + R[1,1]*oc[1] + R[1,2]*oc[2])
    o_local_z = inv_sz * (R[2,0]*oc[0] + R[2,1]*oc[1] + R[2,2]*oc[2])
    
    # Transform direction to local space: d_local = diag(1/s) @ R.T @ d
    d_local_x = inv_sx * (R[0,0]*d[0] + R[0,1]*d[1] + R[0,2]*d[2])
    d_local_y = inv_sy * (R[1,0]*d[0] + R[1,1]*d[1] + R[1,2]*d[2])
    d_local_z = inv_sz * (R[2,0]*d[0] + R[2,1]*d[1] + R[2,2]*d[2])
    
    # 2. Ray-Sphere Intersection Coefficients
    A = d_local_x**2 + d_local_y**2 + d_local_z**2
    
    # Handle degenerate direction
    if abs(A) < eps:
        A = eps
        
    B = 2.0 * (o_local_x*d_local_x + o_local_y*d_local_y + o_local_z*d_local_z)
    C = (o_local_x**2 + o_local_y**2 + o_local_z**2) - 1.0
    
    # 3. Discriminant
    discriminant = B**2 - 4.0 * A * C
    
    # Handle near-zero discriminant
    if abs(discriminant) < eps:
        discriminant = 0.0
        
    if discriminant < 0:
        return False, 0.0, None, None
        
    # 4. Solve for t
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2.0 * A)
    t2 = (-B + sqrt_disc) / (2.0 * A)
    
    # 5. Select valid t
    if t1 < 0 and t2 < 0:
        return False, 0.0, None, None
        
    if t1 >= 0:
        t = t1
    else:
        t = t2
        
    if abs(t1 - t2) < eps:
        t = min(t1, t2)
        
    # 6. Compute Hit Point in Local Space
    p_local_x = o_local_x + t * d_local_x
    p_local_y = o_local_y + t * d_local_y
    p_local_z = o_local_z + t * d_local_z
    
    # 7. Compute Normal in Local Space (Sphere Normal)
    len_p_local = math.sqrt(p_local_x**2 + p_local_y**2 + p_local_z**2)
    if len_p_local < eps:
        n_local_x, n_local_y, n_local_z = 1.0, 0.0, 0.0
    else:
        n_local_x = p_local_x / len_p_local
        n_local_y = p_local_y / len_p_local
        n_local_z = p_local_z / len_p_local
        
    # 8. Transform Hit Point to World Space: p_world = R @ (S @ p_local) + c
    sp_x = s[0] * p_local_x
    sp_y = s[1] * p_local_y
    sp_z = s[2] * p_local_z
    
    p_hit_x = R[0,0]*sp_x + R[0,1]*sp_y + R[0,2]*sp_z + c[0]
    p_hit_y = R[1,0]*sp_x + R[1,1]*sp_y + R[1,2]*sp_z + c[1]
    p_hit_z = R[2,0]*sp_x + R[2,1]*sp_y + R[2,2]*sp_z + c[2]
    
    # 9. Transform Normal to World Space: n_world = normalize(S^-1 @ R.T @ n_local)
    sn_x = inv_sx * n_local_x
    sn_y = inv_sy * n_local_y
    sn_z = inv_sz * n_local_z
    
    n_world_x = R[0,0]*sn_x + R[1,0]*sn_y + R[2,0]*sn_z
    n_world_y = R[0,1]*sn_x + R[1,1]*sn_y + R[2,1]*sn_z
    n_world_z = R[0,2]*sn_x + R[1,2]*sn_y + R[2,2]*sn_z
    
    len_n_world = math.sqrt(n_world_x**2 + n_world_y**2 + n_world_z**2)
    if len_n_world < eps:
        n_world_x, n_world_y, n_world_z = 1.0, 0.0, 0.0
    else:
        n_world_x /= len_n_world
        n_world_y /= len_n_world
        n_world_z /= len_n_world
        
    return True, t, (p_hit_x, p_hit_y, p_hit_z), (n_world_x, n_world_y, n_world_z)
```

### Edge Cases and Pitfalls
*   **Ray Origin Inside Ellipsoid:** If the ray starts inside the ellipsoid, $t_1$ will be negative and $t_2$ positive [S2, unofficial].
*   **Tangent Intersection:** If the ray is tangent to the ellipsoid, $\Delta = 0$ [S2, unofficial].
*   **Numerical Stability:** Small values of $A$ (when the ray direction is nearly orthogonal to the scaled axes or the ellipsoid is very flat) can cause division by zero [S2, unofficial].
*   **Normal Calculation:** The normal transformation must use the inverse transpose of the linear transformation matrix [G].

## Subtopics

### [Quadratic Ray-Gaussian Intersection](7017-quadratic-ray-gaussian-intersection.md)
Computes the intersection between a ray and a 3D Gaussian by intersecting the ray with a confidence ellipsoid parameterized by a configurable quantile $Q$ of the $\chi^2(3)$ distribution. It approximates the cubic intersection method by intersecting the Gaussian at the one standard deviation ellipsoid ($Q=1$). This approach transforms the ray-Gaussian intersection into a numerically stable ray-sphere intersection problem, avoiding the precision issues of cubic solvers. It produces lower errors in depth and mask compared to linear and cubic methods.

### [Ellipsoid Reflector Ray Casting](19434-ellipsoid-reflector-ray-casting.md)
Casts a ray through a system of ellipsoidal reflectors, performing up to 10 bounces to find the closest valid intersection within bounds for each bounce. It extends [Ray-Ellipsoid Intersection](3463-ray-ellipsoid-intersection.md) by handling multiple reflectors and recursive reflection logic.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ellipsoid [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Analytical solution, no iteration required [G].
*   **Limitations:** Only applies to ellipsoids [G].
*   **When to Use:** When the scene contains ellipsoidal primitives (e.g., 3D Gaussians in Gaussian Splatting) [S2, unofficial].
*   **When Not to Use:** For general implicit surfaces or non-ellipsoidal primitives [G].

## Background
The method originates from the geometric definition of ellipsoids and the algebraic solution of quadratic equations [G]. It is widely used in computer graphics for ray tracing and volume rendering. The specific formulation using sphere mapping is a standard technique in ray tracing literature [S2, S3, unofficial]. The SDDF-based formulation is derived from recent research on ellipsoidal priors in neural rendering [S1]. The method is a fundamental building block for [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) and is used in variants like [Quadratic Ray-Gaussian Intersection](7017-quadratic-ray-gaussian-intersection.md) and [Ellipsoid Reflector Ray Casting](19434-ellipsoid-reflector-ray-casting.md).

## Sources
[S1] Learning Scene-Level Signed Directional Distance Function With Ellipsoidal Priors and Neural Residuals., https://doi.org/10.1109/tpami.2026.3688658, fetched 2026-10-26
[S2] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S3] GitHub - zalo/MathUtilities: A collection of some of the neat math and physics tricks that I've collected over the last y..., https://github.com/zalo/MathUtilities, fetched 2026-10-30 (unofficial)
