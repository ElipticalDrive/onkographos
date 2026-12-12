# Ray Tracing and Ray Intersection Methods

Also called: Ray Intersection Methods, Ray-Surface Intersection (Ray Tracing), Ray-interval CSG

## Overview
Ray tracing is a global illumination rendering algorithm that determines pixel color by recursively tracing rays from the camera into the scene to compute intersections with explicit geometry and simulate light transport effects such as reflection, refraction, and shadows [S3, S4, unofficial]. It solves the problem of finding the first object intersected by a camera ray by analytically computing intersection distances for simple geometries or traversing acceleration structures for complex meshes [S2, S5, unofficial]. What sets it apart from its sibling [Ray Casting](2213-trilinear-isosurface-intersection.md) is the recursive handling of secondary rays for effects like reflection and diffraction, generating more realistic images [S4, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Ray defined by origin $\mathbf{o}$ and normalized direction $\hat{\mathbf{d}}$ [G]; scene geometry (analytic primitives or triangle meshes); acceleration structure (BVH or kd-tree) [S5, unofficial].
*   **Output:** The smallest positive distance $t$ along the ray where the intersection occurs, the intersection point $\mathbf{p}(t)$, and surface normal $\mathbf{n}$ [S5, unofficial].

**Data Structures**
*   **Ray:** Struct containing $\mathbf{o}$ (vec3), $\hat{\mathbf{d}}$ (vec3), $t_{min}$ (float), $t_{max}$ (float) [G].
*   **BVH Node:** Contains bounding box (min/max vec3), left child index, right child index, and primitive references (if leaf) [S5, unofficial].
*   **Triangle:** Three vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ (vec3) [S5, unofficial].

**Method Steps**

1.  **Ray Definition:** Define the parametric ray equation:
    $$ \mathbf{p}(t) = \mathbf{o} + t\hat{\mathbf{d}} $$
    where $\mathbf{o}$ is the ray origin, $\hat{\mathbf{d}}$ is the normalized ray direction, and $t$ is the distance along the ray [S5, unofficial]. The goal is to find the smallest positive $t$ where $\mathbf{p}(t)$ lies on a surface [S5, unofficial].

2.  **Acceleration Structure Traversal (BVH):**
    *   Start at the root node.
    *   For each node, compute the intersection interval $[t_{enter}, t_{exit}]$ of the ray with the node's bounding box.
    *   If the ray misses the box ($t_{exit} < t_{min}$ or $t_{enter} > t_{max}$), prune the subtree [S5, unofficial].
    *   If the box is hit, traverse children. For leaf nodes, test contained primitives [S5, unofficial].

3.  **Primitive Intersection:**
    *   **Analytic Primitives (Sphere):** For a sphere at center $\mathbf{c}$ with radius $r$, substitute the ray equation into $\|\mathbf{p} - \mathbf{c}\|^2 = r^2$:
        $$ \|\mathbf{o} + t\hat{\mathbf{d}} - \mathbf{c}\|^2 = r^2 $$
        This yields a quadratic equation $at^2 + bt + c = 0$ where $a = \hat{\mathbf{d}}\cdot\hat{\mathbf{d}}$, $b = 2\hat{\mathbf{d}}\cdot(\mathbf{o}-\mathbf{c})$, and $c = (\mathbf{o}-\mathbf{c})\cdot(\mathbf{o}-\mathbf{c}) - r^2$ [S5, unofficial]. Solve for the smallest positive real root [S5, unofficial].
    *   **Triangles (Möller–Trumbore):** Test the ray against the plane containing the triangle, then use barycentric coordinates to determine whether the intersection point lies inside the triangle edges [S5, unofficial]. Specifically, solve for $t, u, v$ such that $\mathbf{o} + t\hat{\mathbf{d}} = (1-u-v)\mathbf{v}_0 + u\mathbf{v}_1 + v\mathbf{v}_2$, with $u \ge 0, v \ge 0, u+v \le 1$ [S5, unofficial].

4.  **Ray-Interval CSG (Boolean Operations):**
    *   For exact boolean operations (union, intersection, difference), every primitive must return all entry and exit intervals along the ray [S2, unofficial].
    *   These intervals are combined using set logic [S2, unofficial].
    *   Affine maps are handled by mapping the ray, not the point [S2, unofficial].
    *   Note: This does not cover smooth blends, Offset, Annular, Blur, or Mollify, which still require sphere tracing [S2, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def compute_normal(v0, v1, v2):
    e1 = [v1[i] - v0[i] for i in range(3)]
    e2 = [v2[i] - v0[i] for i in range(3)]
    n = cross(e1, e2)
    len_n = (n[0]**2 + n[1]**2 + n[2]**2)**0.5
    return [n[i] / len_n for i in range(3)]

def intersect_aabb(origin, direction, aabb_min, aabb_max):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < aabb_min[i] or origin[i] > aabb_max[i]:
                return None, None
        else:
            t1 = (aabb_min[i] - origin[i]) / direction[i]
            t2 = (aabb_max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    if t_max < 0.0 or t_min > t_max:
        return None, None
    return t_min, t_max

def intersect_sphere(center, radius, origin, direction):
    oc = [origin[i] - center[i] for i in range(3)]
    a = dot(direction, direction)
    b = 2.0 * dot(oc, direction)
    c = dot(oc, oc) - radius * radius
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return None
    sqrt_d = discriminant**0.5
    t = (-b - sqrt_d) / (2*a)
    if t < 0.0:
        t = (-b + sqrt_d) / (2*a)
    if t < 0.0:
        return None
    return t

def intersect_triangle(v0, v1, v2, origin, direction):
    epsilon = 1e-8
    edge1 = [v1[i] - v0[i] for i in range(3)]
    edge2 = [v2[i] - v0[i] for i in range(3)]
    h = cross(direction, edge2)
    a = dot(edge1, h)
    if -epsilon < a < epsilon:
        return None
    f = 1.0 / a
    s = [origin[i] - v0[i] for i in range(3)]
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0:
        return None
    q = cross(s, edge1)
    v = f * dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return None
    t = f * dot(edge2, q)
    if t > epsilon:
        return t, u, v
    return None

def bvh_intersect(node, origin, direction):
    t_min, t_max = intersect_aabb(origin, direction, node.bbox_min, node.bbox_max)
    if t_min is None:
        return None
    if node.is_leaf:
        closest = None
        min_t = float('inf')
        for prim in node.primitives:
            if prim.type == 'sphere':
                t = intersect_sphere(prim.center, prim.radius, origin, direction)
            elif prim.type == 'triangle':
                res = intersect_triangle(prim.v0, prim.v1, prim.v2, origin, direction)
                t = res[0] if res else None
            else:
                t = None
            if t is not None and 0.0 < t < min_t:
                min_t = t
                if prim.type == 'triangle':
                    normal = compute_normal(prim.v0, prim.v1, prim.v2)
                else:
                    pt = [origin[i] + t * direction[i] for i in range(3)]
                    normal = [pt[i] - prim.center[i] for i in range(3)]
                closest = {'t': t, 'normal': normal}
        return closest
    left = bvh_intersect(node.left, origin, direction)
    right = bvh_intersect(node.right, origin, direction)
    if left is None:
        return right
    if right is None:
        return left
    return left if left['t'] < right['t'] else right

def ray_trace(origin, direction, bvh_root, max_depth=3):
    if max_depth == 0:
        return [0.0, 0.0, 0.0]
    hit = bvh_intersect(bvh_root, origin, direction)
    if hit is None:
        return [0.0, 0.0, 0.0]
    normal = hit['normal']
    light_dir = [0.0, 1.0, 0.0]
    diff = max(0.0, dot(normal, light_dir))
    return [diff * 0.8, diff * 0.2, diff * 0.2]
```

**Parameters**
*   **Acceleration Structure:** BVHs or kd-trees are required for large scenes to avoid testing every triangle [S5, unofficial].
*   **Max Depth:** Limits recursion to prevent infinite loops and control computational cost [G].

**Edge Cases and Pitfalls**
*   **Precision:** Floating-point precision limits the accuracy of intersection points [S5, unofficial].
*   **Procedural Geometry:** Ray tracing struggles with procedural geometry defined by mathematical functions; it must either tessellate the function into triangles (losing precision and creating enormous meshes) or write custom intersection shaders for each procedural type [S5, unofficial].
*   **Deformation:** Moving, bending, or twisting geometry requires updating the mesh and rebuilding the acceleration structure, which is expensive [S5, unofficial].
*   **Complexity:** Fails when object geometry is too complex for analytical intersection solutions [S1, unofficial].

## Subtopics

### [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md)
Binary Search IsoSurface Extraction is a ray-primitive intersection method that approximates the position of an isosurface between two sample points by iteratively halving the interval based on scalar field values. It solves the problem of locating the precise intersection of a ray with a specific isovalue within a 3D scalar volume without generating an explicit polygonal mesh. Unlike [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md), which computes an analytic solution assuming linear interpolation between samples, this method uses a fixed number of discrete bisection steps to refine an initial bracket, trading analytic precision for robustness against non-linear transfer functions and discrete sampling artifacts. It serves as a foundational step for [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md) and [IsoSurface Ray Marching](11315-isosurface-ray-marching.md) by providing a mechanism to pinpoint surface locations after a coarse hit is detected.

### [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md)
Trilinear Isosurface Intersection is a method for computing the exact intersection of a ray with an isosurface defined by a threshold value within a rectilinear volume cell, where the scalar field is interpolated using trilinear interpolation. It computes the exact intersection point analytically, avoiding the discretization errors of polygonal approximations like marching cubes. It differs from [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md) primarily in the root-finding strategy: while Neubauer uses an iterative re-parameterization for single-precision stability, the standard analytic approach uses a closed-form cubic solver.

### [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md)
Neubauer Iso-surface Ray Casting is a visibility determination method used to identify which parts of an extracted isosurface mesh (typically line segments or loops) are occluded by the surface itself, thereby avoiding the computational cost of extracting the entire volumetric mesh. It distinguishes itself from sibling methods like [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md) and [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md) by operating as a post-processing visibility test on discrete geometric primitives rather than computing exact intersection points analytically within the volume traversal loop. Unlike [Interactive Large Iso-Surface Ray Tracing](8032-interactive-large-iso-surface-ray-tracing.md), which renders directly from scalar fields, Neubauer's method requires pre-extracted surface features and tests their visibility against the implicit surface.

### [Hybrid Packetization Strategy](7606-hybrid-packetization-strategy.md)
The Hybrid Packetization Strategy is a ray-triangle intersection method designed to improve SIMD utilization on GPUs when standard packetization is inefficient due to sparse acceleration structures with high primitive density per leaf. It solves the problem of lost coherence in warp-level computations by dynamically switching between standard warp-level intersection and parallel processing of individual rays based on workload. It sets itself apart from standard packetization by distributing the work of a single ray across multiple threads when the number of intersection candidates is high, thereby maintaining throughput even when rays traverse cells with varying densities.

### [Ray Tracing](8334-ray-tracing.md)
Ray tracing is an image-order rendering algorithm that simulates light transport by recursively tracing rays from the camera into the scene to determine pixel colors, accounting for reflection, transmission, and shadows. It is classified as a physically-based synthesis technique that captures shadows, reflection, refraction, and diffuse surface shading by placing an image plane in the scene and sending rays through each pixel. What sets it apart from its sibling [Ray Casting](2213-trilinear-isosurface-intersection.md) is the recursive handling of secondary rays; while ray casting only uses primary rays to determine visibility and basic shading, ray tracing recursively follows primary and secondary rays to accumulate color and opacity, resulting in a more photo-realistic image.

### [Multi-Sphere Ray Tracing with Diffuse Lighting](11351-multi-sphere-ray-tracing-with-diffuse-lighting.md)
This method casts a primary ray against a fixed set of spheres to find the closest intersection and computes unshadowed diffuse lighting from multiple point lights. It omits recursive shadow rays and reflections, distinguishing it from full ray tracing implementations [G].

### [Screen-Space Ray Tracing with Depth Buffer](13547-screen-space-ray-tracing-with-depth-buffer.md)
Screen-Space Ray Tracing with Depth Buffer (SSRT) traces rays in screen space against a depth buffer to find surface intersections, supporting up to four depth layers per pixel. It solves the problem of efficiently determining ray-surface intersections for effects like reflections, refractions, and ambient occlusion without traversing complex scene graphs or voxel structures. What sets it apart from [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md) and [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md) is that it operates directly on the rendered depth buffer rather than a volumetric or implicit representation, allowing it to capture any geometry already present in the frame buffer. Unlike [Ray Tracing](8334-ray-tracing.md) which traverses acceleration structures, SSRT traverses the 2D screen grid, making it highly parallelizable on GPUs but limited to visible surfaces.

### [Parabolic Ray Tracing in Heterogeneous Media](14551-parabolic-ray-tracing-in-heterogeneous-media.md)
Parabolic Ray Tracing computes light ray trajectories in media with spatially varying Refractive Index Fields (RIF) by modeling the squared RIF as a linear function within tetrahedral cells, yielding second-order polynomial ray paths. It solves the problem of exact intersection computation with cell boundaries, which is otherwise difficult when trajectories involve transcendental functions, by reducing boundary crossings to solving quadratic equations. It differs from linear ray tracing by accounting for continuous curvature within cells, and from general non-linear solvers by providing closed-form analytical solutions for the trajectory.

### [Surface Area Heuristic (SAH)](14562-surface-area-heuristic-sah.md)
The Surface Area Heuristic (SAH) is a cost model used to determine the optimal partitioning of primitives in Bounding Volume Hierarchy (BVH) construction, both for top-down recursive splitting and iterative insertion. It minimizes the estimated ray tracing cost by leveraging the probability that a ray intersects a bounding volume, which is proportional to its surface area.

### Packet Ray List Merging
Packet Ray List Merging is an optimization where lists of adjacent pixels (typically 2x2 groups) are combined into a single list. This exploits spatial coherence where adjacent pixels share common visible blocks, reducing the number of lists generated and processed [S6, unofficial]. In Phase I, the BONO tree is traversed as in the basic scheme, but lists are created for each packet of rays (2x2 adjacent pixels) instead of individual pixels. If a group of pixels overlaps with the projection of the current node, the group's list is processed [S6, unofficial]. The upper bound $k$ on the list size for grouped pixels is increased compared to single pixels; best performance is achieved when $k$ is around 20 for packets, compared to 12 for single pixels [S6, unofficial].

### Geometry Integrator
The Geometry Integrator is a direct illumination integrator for scene geometry that uses a hardcoded two-sided diffuse BSDF with red reflectance $[0.8, 0.2, 0.2]$ [S7, unofficial]. It performs ray intersection against the scene (`itx : SurfaceInteraction3f = scene.ray_intersect(ray)`), adjusts the normal direction to point against the ray direction (`itx.n = dr.select(dr.dot(itx.n, ray.d) < 0, itx.n, -itx.n)`), loads a hardcoded two-sided diffuse BSDF, checks visibility using a shadow ray intersected against the scene (`itx_shadow : mi.SurfaceInteraction3f = scene.ray_intersect(rayL)`), and accumulates direct illumination if both primary and secondary rays are valid (`L += dr.select(valid_ray, Li, black)`) [S7, unofficial].

## Operating characteristics
*   **Measured Performance:** Ray tracing is computationally more expensive than ray casting and ray marching [S4, unofficial]. However, for mesh scenes, it is expected to be two to three orders of magnitude cheaper than sphere tracing a mesh because it asks one cheaper question per ray (first hit along a ray) with one front-to-back BVH traversal, whereas sphere tracing asks for the closest point 30–60 times per ray [S2, unofficial].
*   **Strengths:** Exact intersections limited only by floating-point precision; no stepping artifacts; hardware acceleration (RT cores) makes real-time ray tracing feasible [S5, unofficial].
*   **Limitations:** Prohibitively expensive for rendered scenes without acceleration [S3, unofficial]; procedural geometry is awkward; deformation is expensive; memory for large scenes can be gigabytes [S5, unofficial].
*   **When to use:** When photo-realistic lighting effects (reflections, refractions, shadows) are required and geometry is explicit (meshes) [S4, unofficial].
*   **When not to use:** When geometry is defined by complex procedural functions requiring tessellation, or when geometry deformation requires frequent acceleration structure rebuilds [S1, S5, unofficial].

## Background
Ray tracing was introduced by Whitted to create basic lighting effects, though it is prohibitively expensive for rendered scenes [S3, unofficial]. It is classified as a classic global illumination method where rays are traced from the viewpoint (or light source) to determine intersection points and calculate radiance [S3, unofficial]. Unlike radiosity, ray tracing is not a compatible approach for creating a scene with a moving camera [S3, unofficial].

## Sources
[S1] Sculpting procedural noise: real-time rendering of interstellar dust clouds and solar flares, https://openalex.org/W4293584834, fetched 2026-10-26 (unofficial)
[S2] Visualization: sphere-traced rendering of shapes and tapes, https://github.com/rmrsk/EBGeometry/issues/93, fetched 2026-10-26 (unofficial)
[S3] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S4] http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, http://www.hugi.scene.org/online/hugi37/hugi%2037%20-%20coding%20adok%20on%20ray%20casting,%20ray%20tracing,%20ray%20marching%20and%20the%20like.htm, fetched 2026-10-26 (unofficial)
[S5] ray marching vs ray tracing, https://tutorials.tektite.studio/ray-marching/ray-marching-vs-ray-tracing/, fetched 2026-10-27 (unofficial)
[S6] PDF Interactive High Resolution Isosurface Ray Tracing on Multi-Core ... - UMD, https://www.umiacs.umd.edu/~joseph/isosurface-paper.pdf, fetched 2026-10-26 (unofficial)
[S7] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
