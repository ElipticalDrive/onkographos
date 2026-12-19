# Sphere Intersection

Also called: Ray-Marching: Sphere Intersection and Path Calculation, Ray-Sphere Intersection for Volume Rendering, Volumetric Sphere Rendering

## Overview
Sphere Intersection is a method to render a volumetric sphere by intersecting camera rays with the sphere geometry to determine entry and exit points, then applying Beer's Law along the chord length [S1, unofficial]. It solves the problem of determining the optical path length through a spherical volume to compute transmittance and scattered light contribution [S1, unofficial]. Unlike [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md) which handles complex polyhedral volumes, or [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) which handles slabs, this method provides an analytic solution for spherical primitives [S1, unofficial]. It serves as the foundational intersection test for simple volumetric scenes before introducing density variation or shadowing [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (typically normalized), sphere center $\mathbf{c}$, sphere radius $r$ [S5, unofficial].
*   **Output**: Entry parameter $t_{entry}$, exit parameter $t_{exit}$, and a boolean indicating intersection validity [S2, unofficial][S3, unofficial]. If no intersection, return invalid markers [S2, unofficial].

**Data Structures**
The method operates on scalar values and 3D vectors [G].
*   Ray: Tuple or struct $(\mathbf{o}, \mathbf{d})$.
*   Sphere: Tuple or struct $(\mathbf{c}, r)$.

**Steps**
1.  **Vector Preparation**: Compute the vector from the ray origin to the sphere center: $\mathbf{oc} = \mathbf{o} - \mathbf{c}$ [S4, unofficial].
2.  **Quadratic Coefficients**: Solve the quadratic equation derived from the sphere implicit function $(\mathbf{o} + t\mathbf{d} - \mathbf{c}) \cdot (\mathbf{o} + t\mathbf{d} - \mathbf{c}) = r^2$ [S5, unofficial].
    *   $A = \mathbf{d} \cdot \mathbf{d}$ [S5, unofficial]
    *   $B = 2.0 \cdot (\mathbf{oc} \cdot \mathbf{d})$ [S5, unofficial]
    *   $C = (\mathbf{oc} \cdot \mathbf{oc}) - r^2$ [S5, unofficial]
3.  **Discriminant Check**: Calculate discriminant $\Delta = B^2 - 4AC$ [S2, unofficial][S5, unofficial]. If $\Delta < 0$, the ray misses the sphere [S4, unofficial].
4.  **Calculate Roots**: Compute $t_1 = \frac{-B - \sqrt{\Delta}}{2A}$ and $t_2 = \frac{-B + \sqrt{\Delta}}{2A}$ [S2, unofficial][S5, unofficial].
5.  **Filter Valid Intersections**: If both $t_1$ and $t_2$ are negative, the sphere is behind the ray origin [S3, unofficial]. If $t_1 < 0 \le t_2$, the ray origin is inside the sphere [G].
6.  **Chord Length**: Compute the distance traveled through the sphere: $L = |t_{exit} - t_{entry}|$ [S1, unofficial].
7.  **Beer's Law Application**: Calculate transmittance $T = e^{-\sigma_t L}$, where $\sigma_t$ is the extinction coefficient [S1, unofficial].
8.  **Color Computation**: Blend the transmitted background color with the sphere's emitted/scattered light [S1, unofficial].

**Formulas**
*   Quadratic Equation: $A t^2 + B t + C = 0$ [S5, unofficial]
*   Coefficients:
    *   $A = \mathbf{d} \cdot \mathbf{d}$ [S5, unofficial]
    *   $B = 2 (\mathbf{o} - \mathbf{c}) \cdot \mathbf{d}$ [S5, unofficial]
    *   $C = (\mathbf{o} - \mathbf{c}) \cdot (\mathbf{o} - \mathbf{c}) - r^2$ [S5, unofficial]
*   Discriminant: $\Delta = B^2 - 4AC$ [S2, unofficial]
*   Roots: $t = \frac{-B \pm \sqrt{\Delta}}{2A}$ [S2, unofficial]
*   Transmittance: $T = e^{-\sigma_t L}$ [S1, unofficial]

**Parameters**
*   $\epsilon$ (Epsilon): Used for normal calculation and offsetting to prevent self-intersection artifacts. Typical value: $0.0001$ [S5, unofficial].
*   $\sigma_t$ (Extinction Coefficient): Depends on the volume density. Not given in the sources for a specific value, but implied to be uniform for this basic method [S1, unofficial].

**Edge Cases and Pitfalls**
*   **No Intersection**: If $\Delta < 0$, return background color immediately [S1, unofficial][S2, unofficial].
*   **Ray Origin Inside**: If $t_{entry} < 0$, the ray starts inside [G].
*   **Tangent Ray**: If $\Delta = 0$, the ray grazes the sphere [G].
*   **Precision**: Floating point precision errors can cause $t$ values to be slightly negative when they should be zero, or vice versa [G].
*   **Shadows**: This basic implementation ignores shadows cast by objects outside or inside the volume [S1, unofficial].
*   **Varying Density**: This method assumes uniform density [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_intersection(ray_origin, ray_direction, sphere_center, sphere_radius):
    """
    Intersects a ray with a sphere.
    Returns (t_entry, t_exit) if intersection occurs, else None.
    """
    # Vector from ray origin to sphere center
    oc = ray_origin - sphere_center
    
    # Quadratic coefficients
    a = dot(ray_direction, ray_direction)
    b = 2.0 * dot(oc, ray_direction)
    c = dot(oc, oc) - sphere_radius * sphere_radius
    
    # Discriminant
    discriminant = b * b - 4 * a * c
    
    # No intersection if discriminant is negative
    if discriminant < 0:
        return None
    
    sqrt_disc = sqrt(discriminant)
    
    # Calculate roots
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    
    # If both t values are negative, the sphere is behind the ray
    if t2 < 0:
        return None
        
    # t1 is entry, t2 is exit
    t_entry = t1
    t_exit = t2
    
    return (t_entry, t_exit)

def render_volumetric_sphere(ray_origin, ray_direction, sphere_center, sphere_radius, sigma_t, color_bg, color_emitted):
    """
    Renders a volumetric sphere using Beer's Law.
    """
    result = sphere_intersection(ray_origin, ray_direction, sphere_center, sphere_radius)
    
    if result is None:
        return color_bg
        
    t_entry, t_exit = result
    
    # Calculate chord length
    if t_entry < 0:
        path_length = t_exit
    else:
        path_length = t_exit - t_entry
        
    # Beer's Law: Transmittance
    transmittance = exp(-sigma_t * path_length)
    
    # Blend background and emitted light
    color = transmittance * color_bg + (1.0 - transmittance) * color_emitted
    
    return color
```

## Subtopics

### [Billboard Sphere Projection](2847-billboard-sphere-projection.md)
Renders 3D volumetric points as 2D billboards (quads) that simulate spherical geometry and depth via fragment shader calculations. It solves the problem of rendering point-based volumetric data without requiring expensive ray-marching or pre-sorted depth buffers by computing a spherical contribution factor and adjusting per-fragment depth. Unlike [Sphere Intersection](1620-sphere-intersection.md), which intersects rays with geometric primitives, this method projects a flat quad and reconstructs the sphere's appearance and occlusion properties in screen space.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per sphere [G]. The intersection test involves a fixed number of arithmetic operations (dot products, square root) [G].
*   **Memory Complexity**: $O(1)$ [G]. No additional memory is required beyond the ray and sphere parameters [G].
*   **Measured Performance**: Not given in the sources [G].
*   **Scaling**: Scales linearly with the number of spheres if multiple spheres are tested [G]. For a single sphere, it is constant time [G].
*   **Strengths**: Analytic solution is exact and fast [G]. No sampling or marching required for the intersection test itself [G].
*   **Limitations**: Only works for spheres [G]. Does not handle varying densities or shadows in its basic form [S1, unofficial].
*   **When to use**: Simple volumetric scenes with spherical objects [G].
*   **When not to use**: Complex geometries, varying densities, or when shadows are required [S1, unofficial].

## Background
The method originates from basic volume rendering techniques introduced in educational resources such as Scratchapixel [S1, unofficial]. It is a fundamental building block for ray-marching algorithms in volume rendering, where the intersection of rays with primitives is the first step in computing optical properties [S1, unofficial]. The specific implementation details, such as the `raysi` function, are found in shader-based implementations like Minecraft Voxel DDA Raycast [S2, unofficial]. The geometric derivation using the quadratic formula is standard in computer graphics literature [S3, unofficial][S4, unofficial][S5, unofficial].

## Sources
[S1] An Introduction to Volume Rendering, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/intro-volume-rendering.html, fetched 2026-10-25 (unofficial)
[S2] Minecraft Voxel DDA Raycast - Shadertoy, https://www.shadertoy.com/view/WccyWl, fetched 2026-10-26 (unofficial)
[S3] mxbrt/svo, https://github.com/mxbrt/svo, fetched 2026-10-26 (unofficial)
[S4] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S5] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
