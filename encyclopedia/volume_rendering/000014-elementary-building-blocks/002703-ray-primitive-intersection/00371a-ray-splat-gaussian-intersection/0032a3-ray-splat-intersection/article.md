# Ray-Splat Intersection

Also called: IntersectionTester, Raycaster Splat Intersection, Raycaster.castRayAtSplatTreeNode, Raycaster.intersectSplatMesh, Raycasting via BVH

## Overview
Ray-Splat Intersection is a hierarchical ray-primitive intersection method that tests a camera ray against a mesh of 3D Gaussians (splats) using a Bounding Volume Hierarchy (BVH) of splat bounds to cull non-intersecting candidates [S1, S2, unofficial]. It supports two intersection modes: an approximate sphere test for performance and a true ellipsoid test for geometric accuracy [S1, unofficial]. It is distinguished from sibling methods like [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by its use of BVH acceleration and explicit world-to-sphere-space transformation matrices rather than algebraic root-finding or rational arithmetic [S1, S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   **Ray:** Origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized).
*   **Splat Data:** For each splat $i$: center $\mathbf{c}_i$, scale vector $\mathbf{s}_i = (s_{x,i}, s_{y,i}, s_{z,i})$, rotation quaternion $\mathbf{q}_i$, and opacity $\alpha_i$ (stored in color.w) [S1, unofficial].
*   **Camera:** Projection type (Perspective or Orthographic) and view matrices [S1, S2, unofficial].
*   **Parameters:** `scaleEpsilon` (default $10^{-7}$), `maxDistance` (default 100.0), `resolution` (default 1.0), `raycastAgainstTrueSplatEllipsoid` (boolean) [S1, S2, unofficial].

**Outputs:**
*   A sorted list of hits, where each hit contains the splat index, intersection distance, hit point in world space, and normal in world space [S1, unofficial].

### Data Structures
*   **BVH:** A tree structure where each node contains a bounding box and a list of leaf indices or child pointers. The BVH is built from the splat bounds [S1, S2, unofficial].
*   **Lookup Array:** Maps BVH leaf indices (splat global indices) to splat data or indices for quick retrieval [S2, unofficial].

### Steps

1.  **Ray Construction:**
    *   **Perspective Camera:** Compute Normalized Device Coordinates (NDC):
        $$ \text{ndc}_x = \frac{\text{screenPos}_x}{\text{screenDim}_x} \times 2.0 - 1.0 $$
        $$ \text{ndc}_y = \frac{\text{screenDim}_y - \text{screenPos}_y}{\text{screenDim}_y} \times 2.0 - 1.0 $$
        Set ray origin $\mathbf{o}$ to the camera world position [S1, unofficial]. Unproject NDC coordinates to get a point in world space, then set $\mathbf{d} = \text{normalize}(\text{unprojectedPoint} - \mathbf{o})$ [S1, unofficial].
    *   **Orthographic Camera:** Set ray origin by unprojecting NDC coordinates with $z = \frac{\text{near} + \text{far}}{\text{near} - \text{far}}$ [S1, unofficial]. Set ray direction $\mathbf{d}$ to $(0, 0, -1)$ transformed by the camera's world rotation matrix [S1, unofficial].

2.  **BVH Traversal Initialization:**
    *   Compute the local-to-world transformation matrix $\mathbf{M}_{local}$ for the current subtree (world matrix, multiplied by scene transform if in dynamic mode) and its inverse $\mathbf{M}_{world}$ [S1, unofficial].
    *   Transform ray origin and direction into the subtree's local space:
        $$ \mathbf{o}_{local} = \mathbf{M}_{world} \cdot \mathbf{o} $$
        $$ \mathbf{d}_{local} = \mathbf{M}_{world} \cdot \mathbf{d} $$
    *   Call the recursive traversal function `castRayAtSplatTreeNode` with the local ray and the root node of the BVH [S1, unofficial].

3.  **Recursive BVH Traversal (`castRayAtSplatTreeNode`):**
    *   **Box Culling:** If the ray does not intersect the current node's bounding box, return [S1, unofficial].
    *   **Leaf Processing:** If the node is a leaf, iterate through its list of splat indices:
        1.  Retrieve the splat's visibility status. If invisible, skip [S1, unofficial].
        2.  Retrieve splat parameters: center $\mathbf{c}$, scale $\mathbf{s}$, rotation $\mathbf{q}$, opacity $\alpha$ [S1, unofficial].
        3.  **Degeneracy Check:** If any component of $\mathbf{s} \le \text{scaleEpsilon}$ ($10^{-7}$), or if in `ThreeD` mode and $s_z \le \text{scaleEpsilon}$, skip the splat [S1, unofficial].
        4.  **Intersection Test:**
            *   **Approximate Sphere Mode** (`raycastAgainstTrueSplatEllipsoid` is false):
                Calculate radius $r$:
                $$ r = \frac{s_x + s_y}{2} $$
                If in `ThreeD` mode:
                $$ r = \frac{s_x + s_y + s_z}{3} $$
                Perform a standard ray-sphere intersection test with center $\mathbf{c}$ and radius $r$ [S1, unofficial].
            *   **True Ellipsoid Mode** (`raycastAgainstTrueSplatEllipsoid` is true):
                Construct the transformation from sphere space to world space $\mathbf{T}_{sphere \to world}$:
                1.  Uniform scale factor $u = \log_{10}(\alpha) \times 2.0$ [S1, unofficial].
                2.  Scale matrix $\mathbf{S} = \text{diag}(s_x, s_y, s_z)$ [S1, unofficial].
                3.  Rotation matrix $\mathbf{R}$ from $\mathbf{q}$ [S1, unofficial].
                4.  Uniform scale matrix $\mathbf{U} = \text{diag}(u, u, u)$ [S1, unofficial].
                5.  Combine: $\mathbf{T}_{sphere \to world} = \mathbf{U} \times \mathbf{R} \times \mathbf{S}$.
                6.  Compute inverse $\mathbf{T}_{world \to sphere} = \mathbf{T}_{sphere \to world}^{-1}$ [S1, unofficial].
                7.  Transform ray to sphere space:
                    $$ \mathbf{o}_{sphere} = \mathbf{T}_{world \to sphere} \cdot (\mathbf{o} - \mathbf{c}) $$
                    $$ \mathbf{d}_{sphere} = \text{normalize}(\mathbf{T}_{world \to sphere} \cdot (\mathbf{o} + \mathbf{d} - \mathbf{c}) - \mathbf{o}_{sphere}) $$
                8.  Perform ray-sphere intersection test in sphere space with radius 1.0 [S1, unofficial]. If it intersects, transform the hit point back to world space using $\mathbf{T}_{sphere \to world}$ and $\mathbf{c}$, and record the hit [S1, unofficial].

4.  **Post-Processing:**
    *   Transform all hit points and normals back to world space using $\mathbf{M}_{local}$ [S1, unofficial].
    *   Compute distance for each hit as $\|\mathbf{hitPoint} - \mathbf{o}\|$ [S1, unofficial].
    *   Sort hits by distance ascending [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Hit:
    def __init__(self, splat_index, distance, point, normal):
        self.splat_index = splat_index
        self.distance = distance
        self.point = point
        self.normal = normal

def ray_intersect_box(ray_o, ray_d, box_min, box_max):
    tmin = (box_min.x - ray_o.x) / ray_d.x if ray_d.x != 0 else -math.inf
    tmax = (box_max.x - ray_o.x) / ray_d.x if ray_d.x != 0 else math.inf
    if tmin > tmax: tmin, tmax = tmax, tmin
    tmin_y = (box_min.y - ray_o.y) / ray_d.y if ray_d.y != 0 else -math.inf
    tmax_y = (box_max.y - ray_o.y) / ray_d.y if ray_d.y != 0 else math.inf
    if tmin_y > tmax_y: tmin_y, tmax_y = tmax_y, tmin_y
    if tmin > tmax_y or tmin_y > tmax: return False
    tmin = max(tmin, tmin_y)
    tmax = min(tmax, tmax_y)
    tmin_z = (box_min.z - ray_o.z) / ray_d.z if ray_d.z != 0 else -math.inf
    tmax_z = (box_max.z - ray_o.z) / ray_d.z if ray_d.z != 0 else math.inf
    if tmin_z > tmax_z: tmin_z, tmax_z = tmax_z, tmin_z
    if tmin > tmax_z or tmin_z > tmax: return False
    return True

def ray_sphere_intersect(ray_o, ray_d, center, radius):
    oc = ray_o - center
    a = dot(ray_d, ray_d)
    b = 2.0 * dot(oc, ray_d)
    c = dot(oc, oc) - radius * radius
    discriminant = b * b - 4 * a * c
    if discriminant < 0: return None
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    t = t1 if t1 > 0 else t2
    if t < 0: return None
    return t

def quaternion_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return mat3(
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)
    )

def multiply_matrices(A, B):
    return mat3(
        A[0]*B[0] + A[3]*B[1] + A[6]*B[2], A[0]*B[3] + A[3]*B[4] + A[6]*B[5], A[0]*B[6] + A[3]*B[7] + A[6]*B[8],
        A[1]*B[0] + A[4]*B[1] + A[7]*B[2], A[1]*B[3] + A[4]*B[4] + A[7]*B[5], A[1]*B[6] + A[4]*B[7] + A[7]*B[8],
        A[2]*B[0] + A[5]*B[1] + A[8]*B[2], A[2]*B[3] + A[5]*B[4] + A[8]*B[5], A[2]*B[6] + A[5]*B[7] + A[8]*B[8]
    )

def invert(M):
    det = M[0]*(M[4]*M[8] - M[5]*M[7]) - M[1]*(M[3]*M[8] - M[5]*M[6]) + M[2]*(M[3]*M[7] - M[4]*M[6])
    inv_det = 1.0 / det
    return mat3(
        (M[4]*M[8] - M[5]*M[7])*inv_det, (M[2]*M[7] - M[1]*M[8])*inv_det, (M[1]*M[5] - M[2]*M[4])*inv_det,
        (M[5]*M[6] - M[3]*M[8])*inv_det, (M[0]*M[8] - M[2]*M[6])*inv_det, (M[2]*M[3] - M[0]*M[5])*inv_det,
        (M[3]*M[7] - M[4]*M[6])*inv_det, (M[1]*M[6] - M[0]*M[7])*inv_det, (M[0]*M[4] - M[1]*M[3])*inv_det
    )

def multiply_vec3(M, v):
    return vec3(M[0]*v.x + M[3]*v.y + M[6]*v.z, M[1]*v.x + M[4]*v.y + M[7]*v.z, M[2]*v.x + M[5]*v.y + M[8]*v.z)

def diag(x, y, z):
    return mat3(x, 0, 0, 0, y, 0, 0, 0, z)

def ray_splat_intersection(ray_origin, ray_direction, camera, splat_data, bvh, params):
    hits = []
    # 1. Construct Ray
    if camera.is_perspective:
        ndc_x = (camera.screen_pos.x / camera.screen_dims.x) * 2.0 - 1.0
        ndc_y = (camera.screen_dims.y - camera.screen_pos.y) / camera.screen_dims.y * 2.0 - 1.0
        ray_o = camera.world_position
        unproj_point = camera.unproject_ndc(ndc_x, ndc_y)
        ray_d = normalize(unproj_point - ray_o)
    else:
        z_ndc = (camera.near + camera.far) / (camera.near - camera.far)
        ray_o = camera.unproject_ndc_ndc(camera.screen_pos.x, camera.screen_pos.y, z_ndc)
        ray_d = normalize(camera.world_rotation * vec3(0, 0, -1))

    # 2. Traverse BVH
    local_ray_o = ray_o
    local_ray_d = ray_d
    traverse_node(bvh.root, local_ray_o, local_ray_d, splat_data, params, hits)

    # 3. Sort Hits
    hits.sort(key=lambda h: h.distance)
    return hits

def traverse_node(node, ray_o, ray_d, splat_data, params, hits):
    if not ray_intersect_box(ray_o, ray_d, node.bounding_box):
        return

    if node.is_leaf:
        for global_idx in node.splat_indices:
            splat = splat_data[global_idx]
            if not splat.visible:
                continue

            c = splat.center
            s = splat.scale
            q = splat.rotation
            alpha = splat.opacity

            if any(val <= params.scaleEpsilon for val in s):
                continue
            if params.render_mode == 'ThreeD' and s.z <= params.scaleEpsilon:
                continue

            hit_t = None
            if not params.raycastAgainstTrueSplatEllipsoid:
                if params.render_mode == 'ThreeD':
                    r = (s.x + s.y + s.z) / 3.0
                else:
                    r = (s.x + s.y) / 2.0
                hit_t = ray_sphere_intersect(ray_o, ray_d, c, r)
            else:
                u = math.log10(alpha) * 2.0
                U = diag(u, u, u)
                R = quaternion_to_matrix(q)
                S = diag(s.x, s.y, s.z)
                T_sphere_to_world = multiply_matrices(U, multiply_matrices(R, S))
                T_world_to_sphere = invert(T_sphere_to_world)
                
                o_sphere = multiply_vec3(T_world_to_sphere, ray_o - c)
                d_sphere_raw = multiply_vec3(T_world_to_sphere, ray_o + ray_d - c) - o_sphere
                d_sphere = normalize(d_sphere_raw)
                
                hit_t = ray_sphere_intersect(o_sphere, d_sphere, vec3(0, 0, 0), 1.0)
            
            if hit_t is not None:
                if params.raycastAgainstTrueSplatEllipsoid:
                    hit_point_sphere = o_sphere + d_sphere * hit_t
                    hit_point_world = c + multiply_vec3(T_sphere_to_world, hit_point_sphere)
                else:
                    hit_point_world = ray_o + ray_d * hit_t
                hits.append(Hit(splat_index=global_idx, distance=distance(ray_o, hit_point_world), point=hit_point_world, normal=ray_d))
    else:
        for child in node.children:
            traverse_node(child, ray_o, ray_d, splat_data, params, hits)
```

### Edge Cases and Pitfalls
*   **Degenerate Splats:** Splats with scale components $\le 10^{-7}$ are skipped to prevent division by zero or invalid geometry during matrix inversion [S1, unofficial].
*   **Null References:** If `renderData` or `camera` is null, the intersection test returns null and logs an error [S2, unofficial].
*   **BVH Failure:** If BVH construction fails (returns null), the test returns null and logs an error [S2, unofficial].
*   **Vertex Count Changes:** If the number of vertices changes between calls, a warning is logged, but execution continues [S2, unofficial].
*   **Precision:** The use of `log10` for opacity scaling assumes opacity is in $(0, 1]$. Opacity of 0 results in $-\infty$, which should be handled by the degeneracy check or clamping [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Ray traversal is $O(\log N)$ on average for uniform distributions, but degrades to $O(N)$ in worst-case scenarios (e.g., highly clustered splats) [G].
*   **Memory Complexity:** $O(N)$ for storing splat data and BVH nodes [S1, S2, unofficial].
*   **Performance:** BVH acceleration significantly reduces the number of expensive ellipsoid intersection tests required compared to brute-force $O(N)$ testing [S1, S2, unofficial].
*   **Strengths:** Supports both fast approximate sphere testing and accurate ellipsoid testing; handles dynamic scenes via local-to-world transformations; robust against degenerate geometry [S1, S2, unofficial].

## Background
Ray-Splat Intersection is implemented in the `GaussianSplats3D` library by Michael Kellogg and the `gsplat.js` library by Hugging Face, both of which are unofficial implementations for rendering 3D Gaussian Splatting in web environments [S1, S2, unofficial]. The method adapts standard ray-primitive intersection techniques to the specific data structure of Gaussian splats, utilizing BVH for acceleration [S1, S2, unofficial].

## Sources
[S1] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
[S2] huggingface/gsplat.js, https://github.com/huggingface/gsplat.js, fetched 2026-10-27 (unofficial)
