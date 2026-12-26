# Ray-Primitive Intersection (Analytic/Geometric)

Also called: Analytic Ray Intersections, Analytic Ray-Primitive Intersection, Closed-form Ray Intersections, Geometric Ray-Primitive Intersection, Intersection Operator, Operator $\widehat{G}_{\cap}$

## Overview
Ray-Primitive Intersection (Analytic/Geometric) computes the exact entry and exit points of a ray against explicit geometric primitives (such as spheres, boxes, cylinders, cones, and tori) using closed-form algebraic solutions [S1, unofficial]. It solves the problem of determining the optical path length through a volumetric primitive or the first hit distance in ray tracing without relying on iterative approximation methods like sphere tracing [S1, unofficial]. Unlike [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) which uses distance fields and iterative marching, this method provides immediate, exact intersection parameters ($t$), normals, and enter/leave status for analytic shapes [S1, unofficial]. It serves as the foundational intersection test for simple volumetric scenes before introducing density variation or shadowing, specifically for primitives like [Sphere Intersection](1620-sphere-intersection.md) [S1, unofficial].

## How it works
**Inputs:**
*   Ray origin $O = (O_x, O_y, O_z)$ [G].
*   Ray direction $D = (D_x, D_y, D_z)$, normalized [G].
*   Primitive parameters (e.g., center $C$, radius $R$ for a sphere; or angles $\theta_1, \theta_2$ for the implicit operator $\widehat{G}_{\cap}$ [S2]).
*   Intersection bounds $[t_{min}, t_{max}]$ [G].

**Outputs:**
*   Intersection distance $t$ [S1, unofficial].
*   Intersection point $P = O + tD$ [G].
*   Surface normal $N$ at $P$ [S1, unofficial].
*   Boolean flag indicating if the ray enters or leaves the primitive [S1, unofficial].

**Data Structures:**
*   No complex data structures are required for the core analytic test [G].
*   The primitive geometry is defined by a small set of scalar or vector parameters [G].
*   For the specific implicit operator $\widehat{G}_{\cap}$ described in [S2], the input is a point $(X, Y)$ in a transformed space, and the output is a scalar $C$ representing the intersection parameter in that space [S2].

**Steps:**

1.  **Select Primitive Formulation:** Choose the appropriate closed-form equation based on the primitive type (sphere, box, cylinder, cone, torus) [S1, unofficial].
2.  **Solve for Intersection Parameter $t$:**
    *   **For standard analytic shapes (Sphere, Box, etc.):** Substitute the ray equation $P(t) = O + tD$ into the primitive's implicit equation $f(P) = 0$ [G]. This yields a quadratic equation $at^2 + bt + c = 0$ [G]. Solve for $t$ using the quadratic formula [G]. Select the smallest positive $t$ within $[t_{min}, t_{max}]$ [G].
    *   **For the Implicit Operator $\widehat{G}_{\cap}$ (Region-based):**
        1.  Determine the region $A_i$ containing the point $P$ based on the angle $\theta$:
            *   $A_1$ if $\theta \in [\theta_2 - \pi, \theta_1]$ [S2].
            *   $A_2$ if $\theta \in [\theta_2, \theta_1 + \pi]$ [S2].
            *   $A_3$ if $\theta \in ]\theta_1, \theta_2[$ [S2].
            *   $A_4$ if $\theta \in ]\theta_1 + \pi, \theta_2 + \pi[$ [S2].
        2.  If $P \in A_3$, solve for $C$ as the **lower** solution of the quadratic equation $aC^2 + bC + c = 0$ using coefficients from Eq (14) [S2].
        3.  If $P \in A_4$, solve for $C$ as the **greater** solution of the quadratic equation $aC^2 + bC + c = 0$ using coefficients from Eq (11) [S2].
        4.  The coefficients $a, b, c$ depend on coordinates $X, Y$ and angles $\theta_1, \theta_2$ [S2].
3.  **Compute Normal and Status:**
    *   Calculate the normal $N$ at the intersection point $P$ [G]. For analytic shapes, this is often the gradient of the implicit function normalized [G].
    *   Return the enter/leave status as provided by the intersection query [S1, unofficial].
4.  **Return Result:** Return $t$, $P$, $N$, and enter/leave status [S1, unofficial]. If no valid $t$ exists in bounds, the query returns a failure indicator [G].

**Formulas:**

For the specific implicit operator $\widehat{G}_{\cap}$ defined in [S2], the solution for $C$ depends on the region.

**Region $A_3$ Coefficients (Eq 14):**
$$
\begin{aligned}
a &= \frac{(\tan(\theta_1) - 1)^2}{\tan^2(\theta_2)} + \tan^2(\theta_1) \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 - \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 \cdot (\tan(\theta_1) - 1)^2 \\
b &= -2 \cdot \left( X \cdot \frac{(\tan(\theta_1) - 1)^2}{\tan(\theta_2)} + Y \cdot \tan(\theta_1) \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2 \right) \\
c &= X^2 \cdot (\tan(\theta_1) - 1)^2 + Y^2 \cdot \left( \frac{1}{\tan(\theta_2)} - 1 \right)^2
\end{aligned}
$$
$C$ is the lower solution of $aC^2 + bC + c = 0$ [S2].

**Region $A_4$ Coefficients (Eq 11):**
$$
\begin{aligned}
a &= \frac{(\tan(\theta_2) - 1)^2}{\tan^2(\theta_1)} + \tan^2(\theta_2) \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 - \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 \cdot (\tan(\theta_2) - 1)^2 \\
b &= -2 \cdot \left( X \cdot \frac{(\tan(\theta_2) - 1)^2}{\tan(\theta_1)} + Y \cdot \tan(\theta_2) \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2 \right) \\
c &= X^2 \cdot (\tan(\theta_2) - 1)^2 + Y^2 \cdot \left( \frac{1}{\tan(\theta_1)} - 1 \right)^2
\end{aligned}
$$
$C$ is the greater solution of $aC^2 + bC + c = 0$ [S2].

**Parameters:**
*   $\theta_1 \in ]0, \pi/4[$ [S2]
*   $\theta_2 \in ]\pi/4, \pi/2[$ [S2]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_quadratic_in_bounds(a, b, c, t_min, t_max):
    """Solve a*x^2 + b*x + c = 0 and return the smallest real root in [t_min, t_max]."""
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return None
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)
    # Ensure t1 <= t2
    if t1 > t2:
        t1, t2 = t2, t1
    if t1 >= t_min and t1 <= t_max:
        return t1
    if t2 >= t_min and t2 <= t_max:
        return t2
    return None

def solve_quadratic_lower(a, b, c):
    """Solve a*x^2 + b*x + c = 0 and return the smaller real root."""
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return None
    sqrt_disc = math.sqrt(discriminant)
    x1 = (-b - sqrt_disc) / (2*a)
    x2 = (-b + sqrt_disc) / (2*a)
    return min(x1, x2)

def solve_quadratic_greater(a, b, c):
    """Solve a*x^2 + b*x + c = 0 and return the larger real root."""
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return None
    sqrt_disc = math.sqrt(discriminant)
    x1 = (-b - sqrt_disc) / (2*a)
    x2 = (-b + sqrt_disc) / (2*a)
    return max(x1, x2)

def ray_primitive_intersection_analytic(ray_origin, ray_dir, primitive_type, params, t_min=0.0, t_max=float('inf')):
    """
    Generic analytic ray-primitive intersection.
    ray_origin: (ox, oy, oz)
    ray_dir: (dx, dy, dz)
    primitive_type: 'sphere', 'implicit_operator_A3', 'implicit_operator_A4'
    params: dict of primitive parameters
    t_min, t_max: intersection bounds
    """
    if primitive_type == 'sphere':
        # Standard sphere intersection [G]
        center = params['center']
        radius = params['radius']
        oc = (ray_origin[0] - center[0], ray_origin[1] - center[1], ray_origin[2] - center[2])
        a = ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2
        b = 2 * (oc[0]*ray_dir[0] + oc[1]*ray_dir[1] + oc[2]*ray_dir[2])
        c = oc[0]**2 + oc[1]**2 + oc[2]**2 - radius**2
        t = solve_quadratic_in_bounds(a, b, c, t_min, t_max)
        if t is None:
            return None
        hit_point = (ray_origin[0] + t*ray_dir[0], ray_origin[1] + t*ray_dir[1], ray_origin[2] + t*ray_dir[2])
        normal = (hit_point[0] - center[0], hit_point[1] - center[1], hit_point[2] - center[2])
        len_n = math.sqrt(normal[0]**2 + normal[1]**2 + normal[2]**2)
        normal = (normal[0]/len_n, normal[1]/len_n, normal[2]/len_n)
        return {'t': t, 'point': hit_point, 'normal': normal, 'enter': True}

    elif primitive_type == 'implicit_operator_A3':
        # Region A3 solution for G_cap [S2]
        theta1 = params['theta1']
        theta2 = params['theta2']
        X = params['X']
        Y = params['Y']
        
        tan_t1 = math.tan(theta1)
        tan_t2 = math.tan(theta2)
        inv_tan_t2 = 1.0 / tan_t2
        
        term1 = (tan_t1 - 1)**2
        term2 = (inv_tan_t2 - 1)**2
        
        a = (term1 / (tan_t2**2)) + (tan_t1**2 * term2) - (term2 * term1)
        b = -2 * (X * (term1 / tan_t2) + Y * tan_t1 * term2)
        c = (X**2 * term1) + (Y**2 * term2)
        
        C = solve_quadratic_lower(a, b, c)
        if C is None:
            return None
        return {'C': C, 'region': 'A3'}

    elif primitive_type == 'implicit_operator_A4':
        # Region A4 solution for G_cap [S2]
        theta1 = params['theta1']
        theta2 = params['theta2']
        X = params['X']
        Y = params['Y']
        
        tan_t1 = math.tan(theta1)
        tan_t2 = math.tan(theta2)
        inv_tan_t1 = 1.0 / tan_t1
        
        term1 = (tan_t2 - 1)**2
        term2 = (inv_tan_t1 - 1)**2
        
        a = (term1 / (tan_t1**2)) + (tan_t2**2 * term2) - (term2 * term1)
        b = -2 * (X * (term1 / tan_t1) + Y * tan_t2 * term2)
        c = (X**2 * term1) + (Y**2 * term2)
        
        C = solve_quadratic_greater(a, b, c)
        if C is None:
            return None
        return {'C': C, 'region': 'A4'}
    
    else:
        raise ValueError("Unsupported primitive type")
```

**Edge Cases and Pitfalls:**
*   **Precision:** For $A_3$, $C$ must be the lower solution of the quadratic equation. For $A_4$, $C$ must be the greater solution [S2]. Selecting the wrong root leads to incorrect intersection points [G].
*   **Degenerate Input:** If $\tan(\theta_1)$ or $\tan(\theta_2)$ is zero or undefined (angles at $0, \pi/2$), the coefficients may become singular [G]. The parameters $\theta_1 \in ]0, \pi/4[$ and $\theta_2 \in ]\pi/4, \pi/2[$ are specified to avoid these boundaries [S2].
*   **No Intersection:** If the discriminant is negative, the ray does not intersect the primitive [G].

## Subtopics

### [Sphere Intersection](1620-sphere-intersection.md)
Sphere Intersection is a method to render a volumetric sphere by intersecting camera rays with the sphere geometry to determine entry and exit points, then applying Beer's Law along the chord length. It solves the problem of determining the optical path length through a spherical volume to compute transmittance and scattered light contribution. Unlike [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md) which handles complex polyhedral volumes, or [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) which handles slabs, this method provides an analytic solution for spherical primitives. It serves as the foundational intersection test for simple volumetric scenes before introducing density variation or shadowing.

### [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md)
Ray-tetrahedron intersection determines the entry and exit points of a ray with a tetrahedral cell, which is the fundamental primitive for rendering unstructured volumetric data [G]. It sets itself apart from sibling methods by operating on the simplest 3D simplex, requiring the handling of four planar faces and barycentric coordinate systems, unlike the single-plane tests of [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) or the triangle-based tests of [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) [G].

### [Ray-Object Intersection Test](3604-ray-object-intersection-test.md)
The Ray-Object Intersection Test determines if and where a ray intersects a specific scene object, returning the closest valid intersection distance or a failure indicator. It serves as the core decision unit in ray tracing and volume rendering pipelines, filtering out non-intersections and self-intersections via epsilon thresholds to ensure robustness. Unlike sibling primitives that solve for specific analytic shapes (e.g., [Sphere Intersection](1620-sphere-intersection.md)), this test is a generic interface that may involve coordinate space transformations to handle arbitrary object orientations and positions.

### [Ray Tracing and Ray Intersection Methods](5617-ray-tracing-and-ray-intersection-methods.md)
Ray tracing is a global illumination rendering algorithm that determines pixel color by recursively tracing rays from the camera into the scene to compute intersections with explicit geometry and simulate light transport effects such as reflection, refraction, and shadows. It solves the problem of finding the first object intersected by a camera ray by analytically computing intersection distances for simple geometries or traversing acceleration structures for complex meshes. What sets it apart from its sibling [Ray Casting](2213-trilinear-isosurface-intersection.md) is the recursive handling of secondary rays for effects like reflection and diffraction, generating more realistic images.

### [Ray-Primitive and Segment Intersection](6230-ray-primitive-and-segment-intersection.md)
This method optimizes the evaluation of multiple ray-primitive and ray-segment intersections along a single ray by enforcing a strict processing order that minimizes redundant computation and enables early termination. It solves the problem of inefficient shading when a ray intersects multiple objects or segments, ensuring that the closest intersection point is determined before segment calculations begin, thereby reducing the length of segments that require expensive shader evaluation.

### [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md)
This family computes the intersection of a ray with planar geometric primitives, ranging from infinite planes to bounded rectangles and squares [G]. It solves the problem of determining entry and exit points for rays traversing flat boundaries, which is essential for volume rendering (e.g., bounding volumes, light sources) and ray tracing [G]. Unlike [Ray-Sphere Intersection](3539-ray-sphere-intersection.md) or [Ray-Cylinder Intersection](5014-ray-cylinder-intersection.md), which involve quadratic root finding for curved surfaces, this family primarily relies on linear algebraic solutions (dot products and divisions) to find the intersection parameter $t$, followed by boundary checks for bounded primitives [G].

### [Ray-Triangle Intersection](11312-ray-triangle-intersection.md)
Computes the intersection of a ray with a single triangle in 3D space, returning the intersection distance and barycentric coordinates. It solves the fundamental ray-primitive intersection problem for mesh geometry in ray tracing. It sets itself apart from sibling methods by operating directly on the triangle's vertices using barycentric coordinate rejection, avoiding explicit plane equation construction or matrix inversions.

### [Coordinate System and Parametric Intersection](11367-coordinate-system-and-parametric-intersection.md)
Coordinate System and Parametric Intersection provides geometric primitives for determining ray intersections within structured voxel grids and for computing approximate intersections with complex volumetric structures [G]. It is distinguished from sibling methods like [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md) by its specific handling of spherical grid topology and from [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by its reliance on angular decomposition and scan-plane approximations [G].

### [Window Refraction (Slab Geometry)](21367-window-refraction-slab-geometry.md)
This method models the propagation of light rays through a parallel-sided glass slab, calculating refraction at the first interface, linear propagation through the medium, and refraction at the second interface. It distinguishes itself from single-surface refraction by explicitly handling the spatial displacement and angular change caused by traversing a finite thickness of material with a different refractive index.

### Ray Marching via C++ Extension
Ray Marching via C++ Extension performs ray-sphere intersection or ray marching against the SDF grid using a C++ renderer extension to find the rough intersection position for each pixel [S3, unofficial]. It solves the problem of efficiently computing intersections in a differentiable rendering pipeline by offloading the heavy computation to a compiled C++ backend [S3, unofficial]. Unlike pure Python implementations, this method leverages CUDA for parallel execution on the GPU [S3, unofficial].

**Steps:**
1.  Initialize output tensors for intersection position, voxel index, and ray direction [S3, unofficial].
2.  Call the C++ ray matching function with camera parameters (eye position), grid bounds, resolution, and grid data [S3, unofficial].
3.  Extract the rough intersection position, the index of the minimum corner of the intersecting voxel, and the ray direction from the outputs [S3, unofficial].

**Pitfalls:**
*   Pixels with no intersection are marked by `voxel_min_point_index` being -1 [S3, unofficial]. These must be handled to avoid invalid memory access during interpolation [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive intersection, as it involves solving a quadratic equation or evaluating a few trigonometric functions [S2].
*   **Memory Complexity:** $O(1)$, as no large data structures are required for the intersection test itself [S1, unofficial].
*   **Measured Performance:** Analytic intersections are expected to be two to three orders of magnitude cheaper than mesh SDF evaluations via BVH traversal for simple shapes [S1, unofficial].
*   **Scaling:** Terms in $\theta_1$ and $\theta_2$ can be precomputed once selected, decreasing evaluation cost [S2].
*   **Strengths:** Exact results, no iterative convergence issues, fast evaluation for simple shapes [S1, unofficial].
*   **Limitations:** Limited to analytic shapes; complex CSG operations require interval walking or fallback to sphere tracing [S1, unofficial].
*   **When to use:** When rendering scenes with simple analytic primitives (spheres, boxes, etc.) where exact intersection is required and performance is critical [S1, unofficial].
*   **When not to use:** For complex meshes or implicit surfaces without closed-form ray intersection solutions, where BVH traversal or sphere tracing is necessary [S1, unofficial].

## Background
The concept of analytic ray intersections is foundational in computer graphics, dating back to the early days of ray tracing [G]. The specific implicit operator $\widehat{G}_{\cap}$ and its closed-form solutions for regions $A_3$ and $A_4$ were introduced in the context of advanced implicit modeling operators, specifically for two-dimensional potential fields [S2]. The use of closed-form ray intersections alongside sphere tracing for mesh scenes and CSG operations was proposed in the context of the EBGeometry library, aiming to provide exact ray queries for analytic shapes [S1, unofficial]. The C++ extension for ray marching against SDF grids was developed for differentiable rendering, as seen in the SDFDiff project [S3, unofficial].

## Sources
[S1] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
[S2] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
[S3] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
