# Ray-Triangle Intersection

Also called: MT Algorithm, Möller-Trumbore

## Overview
Computes the intersection of a ray with a single triangle in 3D space, returning the intersection distance and barycentric coordinates [S1, unofficial][S2]. It solves the fundamental ray-primitive intersection problem for mesh geometry in ray tracing [S1, unofficial]. It sets itself apart from sibling methods by operating directly on the triangle's vertices using barycentric coordinate rejection, avoiding explicit plane equation construction or matrix inversions [S2].

## How it works
**Inputs and Outputs**
- **Input**: Ray defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and maximum distance $t_{max}$; Triangle defined by vertices $\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2$ [S2].
- **Output**: Intersection distance $t$ and barycentric coordinates $(b_0, b_1, b_2)$ if an intersection exists within $[0, t_{max}]$; otherwise, no intersection [S2].

**Data Structures**
- `Ray`: `origin` (vec3), `direction` (vec3), `tmax` (float) [G].
- `Triangle`: `p0`, `p1`, `p2` (vec3) [G].
- `TriangleIntersection`: `b0` (float), `b1` (float), `b2` (float), `t` (float) [G].

**Parameters**
- $\epsilon$: Epsilon tolerance for barycentric coordinate rejection. Typical value: Not given in the sources [S2].
- $t_{min}$: Minimum distance threshold to avoid self-intersection. Typical value: Not given in the sources, referenced as `small_t` in [S1, unofficial].

**Steps**
1. Compute vertex vectors from ray origin: $\mathbf{v}_0 = \mathbf{p}_0 - \mathbf{o}$, $\mathbf{v}_1 = \mathbf{p}_1 - \mathbf{o}$, $\mathbf{v}_2 = \mathbf{p}_2 - \mathbf{o}$ [S2].
2. Compute edge vectors: $\mathbf{e}_0 = \mathbf{v}_2 - \mathbf{v}_0$, $\mathbf{e}_1 = \mathbf{v}_0 - \mathbf{v}_1$, $\mathbf{e}_2 = \mathbf{v}_1 - \mathbf{v}_2$ [S2].
3. Compute raw barycentric numerators: $u_{raw} = \text{dot}(\text{cross}(\mathbf{e}_0, \mathbf{v}_2 + \mathbf{v}_0), \mathbf{d})$, $v_{raw} = \text{dot}(\text{cross}(\mathbf{e}_1, \mathbf{v}_0 + \mathbf{v}_1), \mathbf{d})$, $w_{raw} = \text{dot}(\text{cross}(\mathbf{e}_2, \mathbf{v}_1 + \mathbf{v}_2), \mathbf{d})$ [S2].
4. Compute sum and tolerance: $uvw = u_{raw} + v_{raw} + w_{raw}$, $\epsilon_{tol} = \epsilon \cdot |uvw|$ [S2].
5. Early-out rejection: $min_{uvw} = \min(u_{raw}, v_{raw}, w_{raw})$, $max_{uvw} = \max(u_{raw}, v_{raw}, w_{raw})$. If $min_{uvw} < -\epsilon_{tol}$ AND $max_{uvw} > \epsilon_{tol}$, return no intersection [S2].
6. Compute triangle normal and distance: $\mathbf{n}_g = \text{cross}(\mathbf{e}_0, \mathbf{e}_1)$, $den = 2.0 \cdot \text{dot}(\mathbf{n}_g, \mathbf{d})$, $t_{raw} = 2.0 \cdot \text{dot}(\mathbf{v}_0, \mathbf{n}_g)$ [S2]. If $den == 0.0$, return no intersection (ray parallel to plane) [S2]. $t = t_{raw} / den$. If $t < 0.0$ OR $t > t_{max}$, return no intersection [S2].
7. Compute inverse sum and barycentric coordinates: $inv_{uvw} = 1.0 / uvw$, $b_0 = w_{raw} \cdot inv_{uvw}$, $b_1 = u_{raw} \cdot inv_{uvw}$, $b_2 = v_{raw} \cdot inv_{uvw}$ [S2].
8. Final barycentric check: If $b_0 < 0.0$ OR $b_1 < 0.0$ OR $b_2 < 0.0$, return no intersection [S2].
9. Return `TriangleIntersection{b0, b1, b2, t}` [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_triangle_intersect(ray_origin, ray_direction, t_max, p0, p1, p2, epsilon):
    # Step 1: Vertex vectors from ray origin
    v0 = p0 - ray_origin
    v1 = p1 - ray_origin
    v2 = p2 - ray_origin

    # Step 2: Edge vectors
    e0 = v2 - v0
    e1 = v0 - v1
    e2 = v1 - v2

    # Step 3: Raw barycentric numerators
    u_raw = dot(cross(e0, v2 + v0), ray_direction)
    v_raw = dot(cross(e1, v0 + v1), ray_direction)
    w_raw = dot(cross(e2, v1 + v2), ray_direction)

    # Step 4: Sum and tolerance
    uvw = u_raw + v_raw + w_raw
    epsilon_tol = epsilon * abs(uvw)

    # Step 5: Early-out rejection
    min_uvw = min(u_raw, v_raw, w_raw)
    max_uvw = max(u_raw, v_raw, w_raw)
    if min_uvw < -epsilon_tol and max_uvw > epsilon_tol:
        return None

    # Step 6: Normal and distance
    ng = cross(e0, e1)
    den = 2.0 * dot(ng, ray_direction)
    
    # Handle parallel ray (moved before division to fix source bug)
    if den == 0.0:
        return None
        
    t_raw = 2.0 * dot(v0, ng)
    t = t_raw / den
    
    # Check distance bounds
    if t < 0.0 or t > t_max:
        return None

    # Step 7: Barycentric coordinates
    # Handle degenerate triangle (uvw == 0) to prevent division by zero
    if uvw == 0.0:
        return None
        
    inv_uvw = 1.0 / uvw
    b0 = w_raw * inv_uvw
    b1 = u_raw * inv_uvw
    b2 = v_raw * inv_uvw

    # Step 8: Final barycentric check
    if b0 < 0.0 or b1 < 0.0 or b2 < 0.0:
        return None

    # Step 9: Return result
    return {
        'b0': b0,
        'b1': b1,
        'b2': b2,
        't': t
    }
```

**Edge Cases and Pitfalls**
- **Division by Zero**: Occurs if $den == 0.0$ (ray parallel to triangle plane) or $uvw == 0.0$ (degenerate triangle). Both are handled by explicit early returns [S2].
- **Precision**: Epsilon tolerance $\epsilon$ is required for robust barycentric rejection [S2].
- **Self-Intersection**: A minimum distance threshold ($t_{min}$) is often used to prevent self-intersection bugs, though not explicitly in the core formula above [S1, unofficial].

## Subtopics

### [General Ray-Triangle Intersection (Plücker Coordinates)](909-general-ray-triangle-intersection-pl-cker-coordinates.md)
This method determines if a ray intersects a triangle in 3D space using Plücker coordinates to handle arbitrary ray directions. It solves the ray-primitive intersection problem by combining a front-face culling test based on the ray-triangle normal dot product with a winding-order consistency check derived from edge Plücker coordinates. Choose this when robust handling of ray orientation and winding order is required. [General Ray-Triangle Intersection (Plücker Coordinates)](909-general-ray-triangle-intersection-pl-cker-coordinates.md)

### [Point-Triangle Distance](2776-point-triangle-distance.md)
Computes the closest point on a triangle to a query point and returns the squared distance, utilizing barycentric coordinates and Voronoi-region decomposition to handle edge and vertex cases. The source implementation provides two distinct functions: one returning the closest point and barycentric coordinates, and another returning the squared distance. It differs from [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) by solving a proximity minimization problem rather than a ray-primitive intersection, and from [Unsigned Triangle Distance](3587-unsigned-triangle-distance.md) by explicitly returning the barycentric coordinates of the closest point alongside the distance. [Point-Triangle Distance](2776-point-triangle-distance.md)

### [Triangle-Triangle Intersection Test](11175-triangle-triangle-intersection-test.md)
The Triangle-Triangle Intersection Test determines whether two triangles in 3D space intersect (share any common points, including boundaries). It solves the problem of pairwise collision detection for triangle meshes by using the Separating Axis Theorem (SAT) to efficiently prove disjointness. Unlike [Ray-Triangle Intersection](11312-ray-triangle-intersection.md), which tests a ray against a single primitive, this method tests two planar primitives against each other. It is distinct from [Point-Triangle Distance](2776-point-triangle-distance.md) and [Triangle-Point Intersection Test](23660-triangle-point-intersection-test.md) as it handles two extended 2D shapes. [Triangle-Triangle Intersection Test](11175-triangle-triangle-intersection-test.md)

### [GPU Mesh Voxelization via SAT Ray Casting](11666-gpu-mesh-voxelization-via-sat-ray-casting.md)
This method converts a triangle mesh into a 3D voxel grid by dispatching a compute shader where each thread corresponds to a voxel cell. It determines voxel solidity by testing each cell against every mesh triangle using a Separating Axis Theorem (SAT) broad-phase test followed by a Möller-Trumbore ray-triangle intersection. It differs from hierarchical voxelization by using a brute-force per-voxel, per-triangle approach, making it simple to implement but computationally expensive for high-resolution grids or complex meshes. [GPU Mesh Voxelization via SAT Ray Casting](11666-gpu-mesh-voxelization-via-sat-ray-casting.md)

### [Mesh-Plane Intersection](19603-mesh-plane-intersection.md)
Mesh-Plane Intersection computes the geometric intersection segments between a polygonal mesh and a set of cutting planes. Unlike [Ray-Triangle Intersection](11312-ray-triangle-intersection.md), which yields a single point or none for a single ray, this method yields line segments representing the cross-section of each triangle by the plane. [Mesh-Plane Intersection](19603-mesh-plane-intersection.md)

### [Triangle-Point Intersection Test](23660-triangle-point-intersection-test.md)
The Triangle-Point Intersection Test determines whether a specific point lies within the interior or boundary of a triangle [G]. It serves as the final validation step in ray-triangle intersection algorithms to verify if a computed intersection point falls inside the triangle's bounds [G]. It distinguishes itself from [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) by operating on a known point rather than solving for the intersection parameter $t$, and from [Point-Triangle Distance](2776-point-triangle-distance.md) by returning a boolean existence check rather than a metric [G]. [Triangle-Point Intersection Test](23660-triangle-point-intersection-test.md)

### Fast Ray-Triangle Intersection via 2D Projection
A faster method to find intersections by projecting 3D vertices to 2D based on a swizzle mode and checking 2D point-in-triangle containment [S3, unofficial]. For each face, swizzle the 3D vertices according to the template mode using `hidden::swizzle_vector_3d<mode>`, then call `pt_in_triangle` with the 2D position and the three swizzled vertices to check if the point is inside the triangle, returning the distance $d$ if true [S3, unofficial]. [Fast Ray-Triangle Intersection via 2D Projection](fast-ray-triangle-intersection-via-2d-projection.md)

### Line-Triangle Intersection
Standard algorithm to determine if a triangle and a line intersect. Used in surface voxelization to check if the input surface intersects the voxel's connectivity target [S4]. [Line-Triangle Intersection](line-triangle-intersection.md)

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **Measured Performance**: Not given in the sources. [G]
- **Scaling**: Linear with the number of triangles tested. [G]
- **Strengths**: No matrix inversion required; early-out rejection improves average-case performance; robust with epsilon tolerance [S2].
- **Limitations**: Requires explicit checks for parallel rays ($den == 0.0$) and degenerate triangles ($uvw == 0.0$) to avoid division by zero, and uses epsilon tolerance for robust barycentric rejection [S2].
- **When to Use**: Standard ray-triangle intersection for mesh geometry in ray tracing [S1, unofficial].
- **When Not to Use**: Not given in the sources. [G]

## Background
The algorithm follows Embree's approach for ray-triangle intersection [S2]. It is used for ray tracing against mesh geometry [S1, unofficial].

## Sources
[S1] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S2] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
[S3] 3DStuff/voxelizer, https://github.com/3DStuff/voxelizer, fetched 2026-10-27 (unofficial)
[S4] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
