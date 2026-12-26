# Ray-Sphere Intersection

Also called: Analytical ray-sphere intersection, Ball Ray Intersection, Quadratic Ray-Sphere Intersection, Ray-Ball Intersection, Ray-Unit Sphere Intersection, Sphere Ray Intersection, Sphere-Ray Intersection Check, intersectRaySphere

## Overview
Ray-sphere intersection computes the entry and exit distances ($t$) where a ray intersects a sphere, defining the valid sampling interval for volume rendering within that spherical volume [S1, S10, S13, S14, unofficial]. It solves the problem of efficiently determining the geometric bounds of a spherical primitive to limit raymarching steps and cull rays that miss the scene [S8, S11, S13, unofficial]. Unlike [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md), which handles flat boundaries with linear equations, this method solves a quadratic equation to account for the sphere's curvature [S1, S10, unofficial][S19].

## How it works

**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$ (vec3), ray direction $\mathbf{d}$ (vec3, typically normalized but not required), sphere center $\mathbf{c}$ (vec3), sphere radius $r$ (float) [S10, S14, unofficial]. Optional: transformation matrices to convert world-space ray to local space [S1, unofficial].
*   **Outputs:** Boolean hit status, intersection distances $t_{near}$ and $t_{far}$ (floats), and optionally the hit point and surface normal [S1, S13, S14, S15, unofficial].

**Data Structures:**
*   **Sphere:** Defined by center $\mathbf{c}$ and radius $r$. In quaternionic kernel space, the sphere is defined by coefficients $\alpha_w, \beta_w, \gamma_w$ [S5].
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$. In batched implementations, these are tensors of shape `(*bs, 3)` [S13, unofficial].

**Steps:**

1.  **Transform to Local Space (Optional):** If the sphere is defined in a local coordinate system, transform the ray origin and direction into that space [S1, unofficial]. Let the transformed ray be $\mathbf{r}_o, \mathbf{r}_d$ [S1, unofficial]. Otherwise, compute the vector from the ray origin to the sphere center: $\mathbf{oc} = \mathbf{o} - \mathbf{c}$ [S10, S14, unofficial].
2.  **Compute Quadratic Coefficients:** Substitute the ray equation $\mathbf{q}(t) = \mathbf{o} + \mathbf{d}t$ into the sphere equation $|\mathbf{x} - \mathbf{c}|^2 = r^2$ [S17, unofficial]. This yields the quadratic equation $At^2 + Bt + C = 0$ [S1, unofficial][S19]. The coefficients are:
    $$
    \begin{aligned}
    A &= \mathbf{d} \cdot \mathbf{d} \\
    B &= 2 (\mathbf{oc} \cdot \mathbf{d}) \\
    C &= (\mathbf{oc} \cdot \mathbf{oc}) - r^2
    \end{aligned}
    $$
    Some implementations use a half-coefficient form to avoid the factor of 2 in $B$, defining $b = \mathbf{oc} \cdot \mathbf{d}$ and solving $At^2 + 2bt + C = 0$ [S2, S3, S15, S21, unofficial].
3.  **Compute Discriminant:** Calculate the discriminant $\Delta$:
    $$
    \Delta = B^2 - 4AC
    $$
    Using the half-coefficient form: $\Delta = 4(b^2 - AC)$ [S2, unofficial]. If $\Delta < 0$, the ray does not intersect the sphere (miss) [S1, S10, S14, unofficial].
4.  **Solve for $t$:** If $\Delta \ge 0$, compute the roots:
    $$
    t_{1,2} = \frac{-B \pm \sqrt{\Delta}}{2A}
    $$
    Using the half-coefficient form: $t_{1,2} = -b \pm \sqrt{b^2 - AC}$ [S2, unofficial].
5.  **Filter Roots:**
    *   If both $t_1$ and $t_2$ are negative, the sphere is behind the ray origin (miss) [S14, unofficial].
    *   If $t_1 < 0$ and $t_2 \ge 0$, the ray origin is inside the sphere [S17, unofficial]. The entry distance is clamped to $0$ (or `near_plane`) and the exit distance is $t_2$ [S13, S14, unofficial].
    *   If $t_1 \ge 0$, both intersections are in front of the ray. The entry distance is $t_1$ and the exit distance is $t_2$ [S14, unofficial].
    *   Clamp distances to the ray segment bounds $[t_{min}, t_{max}]$ if applicable [S1, S2, unofficial].
6.  **Compute Hit Point and Normal (Optional):**
    *   Hit point: $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t$ [S10, S13, unofficial].
    *   Surface normal: $\mathbf{n} = \text{normalize}(\mathbf{p} - \mathbf{c})$ or $\text{normalize}(\mathbf{c} - \mathbf{p})$ depending on the desired orientation (outward vs inward) [S1, S13, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_sphere_intersection(ray_origin, ray_direction, sphere_center, sphere_radius):
    """
    Computes the intersection of a ray with a sphere.
    
    Args:
        ray_origin: vec3, origin of the ray.
        ray_direction: vec3, direction of the ray (does not need to be normalized).
        sphere_center: vec3, center of the sphere.
        sphere_radius: float, radius of the sphere.
        
    Returns:
        tuple: (hit: bool, t_near: float, t_far: float, hit_point: vec3, normal: vec3)
               hit_point and normal are None if no hit.
    """
    # Vector from ray origin to sphere center
    oc = ray_origin - sphere_center
    
    # Quadratic coefficients
    A = dot(ray_direction, ray_direction)
    if A == 0:
        return (False, 0.0, 0.0, None, None)
    B = 2.0 * dot(oc, ray_direction)
    C = dot(oc, oc) - sphere_radius * sphere_radius
    
    # Discriminant
    discriminant = B * B - 4.0 * A * C
    
    if discriminant < 0:
        return (False, 0.0, 0.0, None, None)
    
    sqrt_disc = sqrt(discriminant)
    
    # Calculate the two t values
    t1 = (-B - sqrt_disc) / (2.0 * A)
    t2 = (-B + sqrt_disc) / (2.0 * A)
    
    # Ensure t1 is the smaller value
    if t1 > t2:
        t1, t2 = t2, t1
        
    # Determine the valid intersection interval
    if t1 < 0 and t2 < 0:
        return (False, 0.0, 0.0, None, None)
        
    if t1 < 0:
        t_near = 0.0
        t_far = t2
    else:
        t_near = t1
        t_far = t2
        
    # Compute hit point and normal
    hit_point = ray_origin + ray_direction * t_near
    diff = hit_point - sphere_center
    # Guard against degenerate case where origin is exactly at the sphere center
    if dot(diff, diff) < 1e-6:
        normal = normalize(ray_direction)
    else:
        normal = normalize(diff)
    
    return (True, t_near, t_far, hit_point, normal)
```

**Parameters:**
*   `radius`: Float, default 1.0 [S5][S7, S9, unofficial].
*   `near_plane`: Float, default 0.0, used to clamp the minimum near distance to avoid clipping artifacts when the camera is close to the object [S6, S13, unofficial].
*   `soft_intersection`: Boolean, default False. If True, the distance between near and far is always $2 \times radius$ [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Ray Origin Inside Sphere:** If the ray origin is inside the sphere, $t_1$ will be negative. The entry distance should be clamped to $0$ or `near_plane` to allow sampling from the inside [S13, S14, S17, unofficial].
*   **Tangent Ray:** If $\Delta = 0$, the ray is tangent to the sphere. $t_1 = t_2$. This is a valid single-point hit [G].
*   **Zero Direction:** If the ray direction is a zero vector, $A=0$ causes division by zero. The pseudocode includes a guard for this case [G].
*   **Numerical Precision:** Negative discriminants due to floating-point errors for tangent rays should be clamped to $0.0$ before the square root [G].

## Subtopics

### [3-Sphere Intersection (Trilateration)](5144-3-sphere-intersection-trilateration.md)
The 3-Sphere Intersection method computes the geometric intersection points of the surfaces of three spheres, generating new sample points on the boundary of a carved volume. It solves the system of equations defined by the sphere boundaries to find positions that lie on all three surfaces simultaneously. Unlike [Ray-Sphere Intersection](3539-ray-sphere-intersection.md), which finds where a ray enters or exits a single sphere, this method determines the specific vertices formed by the mutual overlap of three distinct spheres, a process essential for advancing the surface boundary in sphere carving algorithms.

### [Ray-Splat Intersection (Sphere Approximation)](7123-ray-splat-intersection-sphere-approximation.md)
This method approximates a Gaussian splat's true ellipsoid with a sphere to perform a faster ray-splat intersection test. It serves as a performance optimization when exact ellipsoid intersection is disabled, trading geometric fidelity for speed.

### [Spherical Medium Density Integration](9077-spherical-medium-density-integration.md)
Spherical Medium Density Integration computes the optical depth along a ray segment passing through a sphere where density decreases quadratically from the center to the edge. It solves the problem of analytically integrating a spatially varying density function within a spherical volume, avoiding numerical sampling [G]. It differs from its parent [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) by providing the accumulated density value rather than just geometric hit points, and from siblings like [Ray-Splat Intersection](7123-ray-splat-intersection-sphere-approximation.md) by using an exact quadratic falloff rather than a Gaussian or constant approximation [G].

### [Pulsar Forward Pass (Sphere Intersection and Draw)](9396-pulsar-forward-pass-sphere-intersection-and-draw.md)
The Pulsar Forward Pass is a GPU-accelerated ray-sphere intersection and rendering method designed for differentiable sphere-based neural rendering. It solves the problem of efficiently determining which spheres contribute to each pixel and computing their color contributions while simultaneously preparing data for a backward pass. It sets itself apart from sibling methods by explicitly managing a shared memory buffer for sphere draw information and using a fixed-size priority queue to track the closest five spheres per pixel, enabling a highly optimized backward pass that avoids redundant intersection searches.

### [Inverse Transforming Spheres](10196-inverse-transforming-spheres.md)
Inverse Transforming Spheres computes the coefficients $(\alpha', \beta', \gamma')$ of a sphere in kernel space given the coefficients $(\alpha, \beta, \gamma)$ of that sphere in world space after a quaternionic Möbius transformation. This allows a ray tracer to test if a world-space sphere intersects a kernel distance function by transforming the sphere into kernel space and performing a standard ray-sphere intersection. It differs from forward transformation by solving for the pre-image coefficients directly via algebraic expansion of the quaternionic Möbius map, avoiding iterative root-finding.

## Operating characteristics

*   **Time Complexity:** $O(1)$ per sphere [G]. The method involves a constant number of arithmetic operations (dot products, square root, division) [S1, S10, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space [G]. Only a few scalar variables are needed to store the coefficients and roots [S1, S10, unofficial].
*   **Measured Performance:** The analytical solution is significantly faster than discrete raymarching approaches, which require multiple iterations and distance queries [S14, S20, unofficial]. In sparse voxel representations, ray-sphere intersection is used to compute entry and exit depths for points treated as spheres [S12, unofficial].
*   **Scaling:** Performance scales linearly with the number of spheres if tested against a list, but each individual test is constant time [G]. GPU implementations can batch these tests for many rays and spheres simultaneously [S8, S9, unofficial].
*   **Strengths:** Exact solution, no iteration required, robust for most cases, efficient for bounding volume hierarchies (BVH) or scene bounding spheres [S1, S9, unofficial].
*   **Limitations:** Does not handle non-spherical primitives. Requires careful handling of degenerate cases like zero-direction rays or origins exactly at the sphere center [G].
*   **When to Use:** When the scene contains spherical primitives or when a spherical bounding volume is used to cull rays [S1, S9, unofficial].
*   **When Not to Use:** When higher precision is required for non-spherical shapes, or when the sphere is part of a complex mesh that requires triangle intersection [S14, unofficial].

## Background

The analytical ray-sphere intersection method derives from substituting the parametric ray equation into the implicit sphere equation to form a quadratic polynomial [S1, S4, S10, unofficial]. It is widely used in ray tracing, volume rendering, and collision detection [S1, S8, S10, unofficial]. The technique is implemented in various forms across graphics pipelines, including CUDA extensions for sparse voxel fields [S12, unofficial], quaternionic kernel space transformations [S5], and differentiable neural rendering passes [S1, unofficial].

## Sources

[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S2] OWMarko/CPP_RayTracer_to_Medical_Application, https://github.com/OWMarko/CPP_RayTracer_to_Medical_Application, fetched 2026-10-26 (unofficial)
[S3] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
[S4] Shibodd/volume_path_tracer, https://github.com/Shibodd/volume_path_tracer, fetched 2026-10-26 (unofficial)
[S5] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
[S6] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S7] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S8] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S9] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S10] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
[S11] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S12] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S13] Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, https://github.com/Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit, fetched 2026-10-27 (unofficial)
[S14] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S15] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S17] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S19] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis, https://doi.org/10.52202/085713-0617, fetched 2026-10-30
[S20] Volumetric Rendering - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/volumetric-rendering/, fetched 2026-10-30 (unofficial)
[S21] GitHub - zalo/MathUtilities: A collection of some of the neat math and physics tricks that I've collected over the last few y..., https://github.com/zalo/MathUtilities, fetched 2026-10-30 (unofficial)
