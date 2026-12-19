# Ray-Primitive Intersection (Analytic/Geometric)

Also called: Analytic Ray Intersections, Analytic Ray-Primitive Intersection, Closed-form Ray Intersections, Geometric Ray-Primitive Intersection, Intersection Operator, Operator $\widehat{G}_{\cap}$

## Overview
Ray-Primitive Intersection (Analytic/Geometric) computes the exact entry and exit points of a ray against simple analytic geometric primitives (such as spheres, boxes, cylinders, cones, and tori) using closed-form algebraic solutions [S1, unofficial]. It solves the problem of determining the optical path length or surface interaction point in volume rendering and ray tracing for these specific shapes [S1, unofficial]. Unlike [Ray Tracing and Ray Intersection Methods](5617-ray-tracing-and-ray-intersection-methods.md) which may rely on BVH traversal for complex meshes, or [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) which uses iterative distance field evaluation, this method provides an immediate, exact intersection result for specific primitive shapes [S1, unofficial]. For complex sub-expressions without a ray form (e.g., smooth blends, offsets), it falls back to sphere tracing [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ (typically normalized); Primitive parameters (e.g., center, radius for a sphere; bounds for a box); Minimum intersection distance $t_{min}$ and maximum intersection distance $t_{max}$ [G].
*   **Output:** Intersection distance $t$, intersection point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$, surface normal $\mathbf{n}$, and entry/exit status [S1, unofficial].

**Data Structures**
The method operates on standard vector and scalar types [G]. No complex data structures are required for the intersection test itself, though primitives may be stored in a scene graph or array [G].

**Steps**
1.  **Transform Ray:** If the primitive is not axis-aligned or centered at the origin, transform the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ into the primitive's local coordinate system using the inverse transformation matrix $\mathbf{M}^{-1}$ [G].
2.  **Solve Quadratic:** For each primitive, substitute the parametric ray equation $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ into the primitive's implicit equation $f(\mathbf{r}) = 0$ [G]. This yields a quadratic equation $at^2 + bt + c = 0$ [G].
    *   For a sphere of radius $R$ centered at origin: $a = \mathbf{d} \cdot \mathbf{d}$, $b = 2(\mathbf{d} \cdot \mathbf{o})$, $c = (\mathbf{o} \cdot \mathbf{o}) - R^2$ [G].
    *   For other primitives (box, cylinder, etc.), coefficients are derived similarly based on their analytic forms [S1, unofficial].
3.  **Compute Discriminant:** Calculate $\Delta = b^2 - 4ac$ [G].
    *   If $\Delta < 0$, there is no intersection [G].
    *   If $\Delta \geq 0$, compute roots $t_1 = \frac{-b - \sqrt{\Delta}}{2a}$ and $t_2 = \frac{-b + \sqrt{\Delta}}{2a}$ [G].
4.  **Filter Intersections:** Select the smallest root $t$ such that $t \geq t_{min}$ and $t \leq t_{max}$ [G]. If no such $t$ exists, the ray misses the primitive within the valid range [G].
5.  **Compute Normal:** Calculate the normal $\mathbf{n}$ at the intersection point $\mathbf{p}$ in local space, then transform it back to world space using the inverse transpose of the primitive's transformation matrix $\mathbf{M}^{-T}$ [G].
6.  **Return Result:** Return $t$, $\mathbf{p}$, $\mathbf{n}$, and the entry/exit status (determined by the dot product of $\mathbf{n}$ and $\mathbf{d}$) [S1, unofficial].

**Special Case: Implicit Composition Operators** [S2]:
For certain implicit modeling operators defined by potential fields, the intersection involves solving for a parameter $C$ in a quadratic equation based on angular regions [S2].
*   Define regions $A_1, A_2, A_3, A_4$ based on angle $\theta$ relative to $\theta_1$ and $\theta_2$ [S2]:
    *   $A_1$: $\theta \in [\theta_2 - \pi, \theta_1]$
    *   $A_2$: $\theta \in [\theta_2, \theta_1 + \pi]$
    *   $A_3$: $\theta \in ]\theta_1, \theta_2[$
    *   $A_4$: $\theta \in ]\theta_1 + \pi, \theta_2 + \pi[$ [S2]
*   Parameters: $\theta_1 \in ]0, \pi/4[$, $\theta_2 \in ]\pi/4, \pi/2[$ [S2].
*   If $P \in A_3$, solve for $C$ as the **lower** solution of $aC^2 + bC + c = 0$ [S2]:
    $$
    \begin{aligned}
    a &= \frac{(\tan(\theta_1) - 1)^2}{\tan^2(\theta_2)} + \tan^2(\theta_1) \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 - \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 \cdot (\tan(\theta_1) - 1)^2 \\
    b &= -2 \cdot \left( X \cdot \frac{(\tan(\theta_1) - 1)^2}{\tan(\theta_2)} + Y \cdot \tan(\theta_1) \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 \right) \\
    c &= X^2 \cdot (\tan(\theta_1) - 1)^2 + Y^2 \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2
    \end{aligned}
    $$
    [S2]
*   If $P \in A_4$, solve for $C$ as the **greater** solution of $aC^2 + bC + c = 0$ [S2]:
    $$
    \begin{aligned}
    a &= \frac{(\tan(\theta_2) - 1)^2}{\tan^2(\theta_1)} + \tan^2(\theta_2) \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 - \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 \cdot (\tan(\theta_2) - 1)^2 \\
    b &= -2 \cdot \left( X \cdot \frac{(\tan(\theta_2) - 1)^2}{\tan(\theta_1)} + Y \cdot \tan(\theta_2) \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 \right) \\
    c &= X^2 \cdot (\tan(\theta_2) - 1)^2 + Y^2 \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2
    \end{aligned}
    $$
    [S2]
*   Terms involving $\theta_1$ and $\theta_2$ can be precomputed to decrease evaluation cost [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_primitive_intersection(ray_origin, ray_direction, primitive_type, primitive_params, t_min, t_max):
    """
    Computes the intersection of a ray with an analytic primitive.
    
    Args:
        ray_origin: tuple (ox, oy, oz)
        ray_direction: tuple (dx, dy, dz)
        primitive_type: string ('sphere', 'box', etc.)
        primitive_params: dict containing primitive-specific parameters
        t_min: float, minimum intersection distance
        t_max: float, maximum intersection distance
        
    Returns:
        tuple (t, point, normal, enter_exit) or None if no intersection
    """
    # Normalize direction if not already normalized [G]
    dx, dy, dz = ray_direction
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length > 0:
        dx, dy, dz = dx/length, dy/length, dz/length
    
    # Transform ray to local space if necessary [G]
    # For a sphere centered at (cx, cy, cz) with radius r:
    if primitive_type == 'sphere':
        cx, cy, cz = primitive_params['center']
        r = primitive_params['radius']
        
        # Translate ray origin
        ox, oy, oz = ray_origin[0] - cx, ray_origin[1] - cy, ray_origin[2] - cz
        
        # Quadratic coefficients for sphere [G]
        a = dx*dx + dy*dy + dz*dz
        b = 2 * (dx*ox + dy*oy + dz*oz)
        c = ox*ox + oy*oy + oz*oz - r*r
        
        discriminant = b*b - 4*a*c
        
        if discriminant < 0:
            return None
        
        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)
        t2 = (-b + sqrt_disc) / (2*a)
        
        # Select valid t [G]
        t = None
        if t1 >= t_min and t1 <= t_max:
            t = t1
        elif t2 >= t_min and t2 <= t_max:
            t = t2
        else:
            return None
            
        # Compute intersection point
        px = ox + t*dx + cx
        py = oy + t*dy + cy
        pz = oz + t*dz + cz
        
        # Compute normal (point from center to intersection) [G]
        nx = px - cx
        ny = py - cy
        nz = pz - cz
        n_len = math.sqrt(nx*nx + ny*ny + nz*nz)
        if n_len > 0:
            nx, ny, nz = nx/n_len, ny/n_len, nz/n_len
            
        # Determine enter/exit [S1, unofficial]
        dot_nd = nx*dx + ny*dy + nz*dz
        enter_exit = 'enter' if dot_nd < 0 else 'exit'
        
        return (t, (px, py, pz), (nx, ny, nz), enter_exit)
    
    # Other primitives (box, cylinder, etc.) would follow similar logic [S1, unofficial]
    # Implementation of other primitives requires their specific quadratic formulations.
    
    return None
```

## Subtopics

### [Sphere Intersection](1620-sphere-intersection.md)
Sphere Intersection is a method to render a volumetric sphere by intersecting camera rays with the sphere geometry to determine entry and exit points, then applying Beer's Law along the chord length. It solves the problem of determining the optical path length through a spherical volume to compute transmittance and scattered light contribution. Unlike [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md) which handles complex polyhedral volumes, or [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) which handles slabs, this method provides an analytic solution for spherical primitives. It serves as the foundational intersection test for simple volumetric scenes before introducing density variation or shadowing.

### [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md)
Ray-tetrahedron intersection determines the entry and exit points of a ray with a tetrahedral cell, which is the fundamental primitive for rendering unstructured volumetric data [G]. It sets itself apart from sibling methods by operating on the simplest 3D simplex, requiring the handling of four planar faces and barycentric coordinate systems, unlike the single-plane tests of [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) or the triangle-based tests of [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) [G].

### [Ray-Object Intersection Test](3604-ray-object-intersection-test.md)
The Ray-Object Intersection Test determines if and where a ray intersects a specific scene object, returning the closest valid intersection distance or a failure indicator. It serves as the core decision unit in ray tracing and volume rendering pipelines, filtering out non-intersections and self-intersections via epsilon thresholds to ensure robustness[G]. Unlike sibling primitives that solve for specific analytic shapes (e.g., [Sphere Intersection](1620-sphere-intersection.md)), this test is a generic interface that may involve coordinate space transformations to handle arbitrary object orientations and positions [G].

### [Ray Tracing and Ray Intersection Methods](5617-ray-tracing-and-ray-intersection-methods.md)
Ray tracing is a global illumination rendering algorithm that determines pixel color by recursively tracing rays from the camera into the scene to compute intersections with explicit geometry and simulate light transport effects such as reflection, refraction, and shadows. It solves the problem of finding the first object intersected by a camera ray by analytically computing intersection distances for simple geometries or traversing acceleration structures for complex meshes [G]. What sets it apart from its sibling [Ray Casting](2213-trilinear-isosurface-intersection.md) is the recursive handling of secondary rays for effects like reflection and diffraction, generating more realistic images [G].

### [Ray-Primitive and Segment Intersection](6230-ray-primitive-and-segment-intersection.md)
This method optimizes volumetric ray tracing by determining the correct processing order of intersection points and segments along a ray. It also provides a device-callable ray query interface for intersecting rays with arbitrary shapes. It solves the problem of redundant or incorrect shading calculations when multiple objects intersect a single ray.

### [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md)
This family computes the intersection of a ray with planar geometric primitives, ranging from infinite planes to bounded rectangles and squares [G]. It solves the problem of determining entry and exit points for rays traversing flat boundaries, which is essential for volume rendering (e.g., bounding volumes, light sources) and ray tracing [G]. Unlike [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) or [Ray-Cylinder Intersection](5014-ray-cylinder-intersection.md), which involve quadratic root finding for curved surfaces, this family primarily relies on linear algebraic solutions (dot products and divisions) to find the intersection parameter $t$, followed by boundary checks for bounded primitives [G].

### [Ray-Triangle Intersection](11312-ray-triangle-intersection.md)
Computes the intersection of a ray with a single triangle in 3D space, returning the intersection distance and barycentric coordinates. It solves the fundamental ray-primitive intersection problem for mesh geometry in ray tracing. It sets itself apart from sibling methods by operating directly on the triangle's vertices using barycentric coordinate rejection, avoiding explicit plane equation construction or matrix inversions.

### [Coordinate System and Parametric Intersection](11367-coordinate-system-and-parametric-intersection.md)
Coordinate System and Parametric Intersection provides geometric primitives for determining ray intersections within structured voxel grids and for computing approximate intersections with complex volumetric structures [G]. It is distinguished from sibling methods like [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md) by its specific handling of spherical grid topology and from [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by its reliance on angular decomposition and scan-plane approximations [G].

### [Window Refraction (Slab Geometry)](21367-window-refraction-slab-geometry.md)
This method models the propagation of light rays through a parallel-sided glass slab, calculating refraction at the first interface, linear propagation through the medium, and refraction at the second interface. It distinguishes itself from single-surface refraction by explicitly handling the spatial displacement and angular change caused by traversing a finite thickness of material with a different refractive index.

### Ray Marching via C++ Extension
Performs ray-sphere intersection or ray marching against the SDF grid using a C++ renderer extension to find the rough intersection position for each pixel [S3, unofficial].
1.  Initialize output tensors for intersection position, voxel index, and ray direction [S3, unofficial].
2.  Call the C++ ray matching function with camera parameters (eye position), grid bounds, resolution, and grid data [S3, unofficial].
3.  Extract the rough intersection position, the index of the minimum corner of the intersecting voxel, and the ray direction from the outputs [S3, unofficial].
Pitfall: Pixels with no intersection are marked by voxel_min_point_index being -1. These must be handled to avoid invalid memory access during interpolation [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive, as it involves a fixed number of arithmetic operations (quadratic formula) [S1, unofficial].
*   **Memory Complexity:** $O(1)$, requiring only a few scalar variables for intermediate calculations [G].
*   **Measured Performance:** Analytic intersections are expected to be two to three orders of magnitude cheaper than sphere tracing for mesh scenes [S1, unofficial].
*   **Strengths:** Exact results for analytic shapes, no iteration required for these primitives, highly parallelizable, low memory footprint [S1, unofficial].
*   **Limitations:** Only applicable to simple analytic primitives; complex shapes or implicit compositions require decomposition or fallback to sphere tracing [S1, unofficial].
*   **When to Use:** When exact intersection is required for analytic shapes (sphere, box, cylinder, cone, torus) alongside sphere tracing or BVH traversal [S1, unofficial].
*   **When Not to Use:** For complex, non-analytic geometry or when using implicit surfaces defined by complex potential fields that do not have closed-form ray intersection solutions [S1, unofficial].

## Background
The method originates from the need for efficient ray-primitive intersection in ray tracing and volume rendering [G]. The specific implicit composition operators involving angular regions and quadratic solutions for parameters $C$ are detailed in research on two-dimensional potential fields for advanced implicit modeling operators [S2]. The integration of these analytic intersections into modern rendering pipelines, including C++ extensions for differentiable rendering, has been explored in recent academic work on SDF-based rendering [S3, unofficial].

## Sources
[S1] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
[S2] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
[S3] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
