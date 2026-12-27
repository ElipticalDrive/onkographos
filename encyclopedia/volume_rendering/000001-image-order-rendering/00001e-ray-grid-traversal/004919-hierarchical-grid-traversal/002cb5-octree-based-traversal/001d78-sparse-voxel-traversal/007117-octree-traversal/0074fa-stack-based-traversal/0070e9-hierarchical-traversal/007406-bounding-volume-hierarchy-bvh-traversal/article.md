# Bounding Volume Hierarchy (BVH) Traversal

Also called: BVH for Triangle Traversal, Bounding Volume Hierarchy, GPU BVH Traversal, Iterative BVH Traversal

## Overview
Bounding Volume Hierarchy (BVH) Traversal accelerates ray-primitive intersection tests by organizing scene geometry (typically triangles) into a hierarchical tree of bounding volumes [S1, unofficial]. It solves the problem of efficiently skipping empty space during ray traversal, replacing stride-based grid walks with a stack-based tree walk that prunes large portions of the scene [S1, unofficial]. It sets itself apart from [Hierarchical Grid Traversal](896-hierarchical-traversal.md) by abandoning the flat CSR grid layout in favor of a tree structure [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of triangles (or other primitives) defining the scene geometry [G].
*   **Output:** For each ray, the closest intersection distance, the primitive ID, and optionally the hit point or normal [G].

**Data Structures:**
The BVH is a binary tree where each node contains a bounding volume that encloses all primitives in its subtree [G].
*   **Interior Node:** Contains the bounding volume and indices to two child nodes (left and right) [S5].
*   **Leaf Node:** Contains the bounding volume and a list of primitive indices or pointers to primitive data [S5].
*   **Primitive Buffer:** A contiguous array storing the primitive data (e.g., triangle vertices) [S2, unofficial].

**Steps:**
1.  **Build:** Construct the BVH over the scene triangles [S1, unofficial].
2.  **Initialize:** For each ray, initialize an explicit stack in thread-local memory and push the root node index [S2, unofficial].
3.  **Traverse:** While the stack is not empty, pop the top node index [G]. Check if the ray intersects the node's bounding volume [G]. If not, continue to the next iteration [G]. If the node is a leaf, perform intersection tests for all contained primitives and update the closest hit if nearer [G]. If the node is interior, determine the traversal order based on ray entry distance to child bounding volumes, then push the farther child's index followed by the nearer child's index onto the stack [G].
4.  **Terminate:** When the stack is empty, return the closest hit found for the ray [G].

**Formulas:**
Not given in the sources.

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Recursion:** Recursive BVH traversal is inefficient on GPUs due to call stack overhead and risk of stack overflows [S2, unofficial]. An explicit stack is required.
*   **Exactness:** Skipping a voxel or node that should have been entered fails as a bright spot artifact in the field, violating exactness contracts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bvh_traverse(ray_origin, ray_direction, bvh_nodes, primitives):
    # Stack stores node indices; root is assumed at index 0
    stack = [0]
    closest_t = float('inf')
    closest_prim_id = -1

    while stack:
        node_idx = stack.pop()
        node = bvh_nodes[node_idx]

        # Ray-AABB intersection (slab test)
        t_min = 0.0
        t_max = float('inf')
        valid = True
        for i in range(3):
            if ray_direction[i] == 0.0:
                if ray_origin[i] < node.bbox_min[i] or ray_origin[i] > node.bbox_max[i]:
                    valid = False
                    break
            else:
                t1 = (node.bbox_min[i] - ray_origin[i]) / ray_direction[i]
                t2 = (node.bbox_max[i] - ray_origin[i]) / ray_direction[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
            if t_min > t_max:
                valid = False
                break
        if not valid or t_max <= 0.0:
            continue

        if node.is_leaf:
            for prim_idx in node.primitive_indices:
                prim = primitives[prim_idx]
                # Möller–Trumbore intersection test
                e1 = (prim.v1[0]-prim.v0[0], prim.v1[1]-prim.v0[1], prim.v1[2]-prim.v0[2])
                e2 = (prim.v2[0]-prim.v0[0], prim.v2[1]-prim.v0[1], prim.v2[2]-prim.v0[2])
                h = (ray_direction[1]*e2[2]-ray_direction[2]*e2[1],
                     ray_direction[2]*e2[0]-ray_direction[0]*e2[2],
                     ray_direction[0]*e2[1]-ray_direction[1]*e2[0])
                a = ray_direction[0]*h[0] + ray_direction[1]*h[1] + ray_direction[2]*h[2]
                if abs(a) > 1e-8:
                    f = 1.0 / a
                    s = (ray_origin[0]-prim.v0[0], ray_origin[1]-prim.v0[1], ray_origin[2]-prim.v0[2])
                    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
                    if 0.0 <= u <= 1.0:
                        t_vec = (ray_direction[1]*e1[2]-ray_direction[2]*e1[1],
                                 ray_direction[2]*e1[0]-ray_direction[0]*e1[2],
                                 ray_direction[0]*e1[1]-ray_direction[1]*e1[0])
                        v = f * (s[0]*t_vec[0] + s[1]*t_vec[1] + s[2]*t_vec[2])
                        if v >= 0.0 and u + v <= 1.0:
                            t = f * (e2[0]*t_vec[0] + e2[1]*t_vec[1] + e2[2]*t_vec[2])
                            if 0.0 < t < closest_t:
                                closest_t = t
                                closest_prim_id = prim_idx
        else:
            # Compute entry distance for each child to determine push order
            def child_entry_t(child_idx):
                child = bvh_nodes[child_idx]
                t_c = 0.0
                for i in range(3):
                    if ray_direction[i] == 0.0:
                        if ray_origin[i] < child.bbox_min[i] or ray_origin[i] > child.bbox_max[i]:
                            return float('inf')
                    else:
                        t1 = (child.bbox_min[i] - ray_origin[i]) / ray_direction[i]
                        t2 = (child.bbox_max[i] - ray_origin[i]) / ray_direction[i]
                        t_c = max(t_c, min(t1, t2))
                return t_c

            t_left = child_entry_t(node.left_idx)
            t_right = child_entry_t(node.right_idx)

            # Push farther child first so nearer child is processed first
            if t_left < t_right:
                stack.append(node.right_idx)
                stack.append(node.left_idx)
            else:
                stack.append(node.left_idx)
                stack.append(node.right_idx)

    return closest_t, closest_prim_id
```

## Subtopics

### [Mesh BVH](1062-mesh-bvh.md)
Mesh BVH is a GPU-accelerated bounding volume hierarchy designed for triangle meshes to support efficient distance queries, signed distance field (SDF) computation, and ray-triangle intersections. It serves as the primary acceleration structure for methods requiring fast nearest-point lookups on high-resolution geometry, such as the `isoext.sdf.TriangleMeshSDF` implementation. Unlike general-purpose BVHs that may prioritize ray intersection throughput, this variant is optimized for batched point-to-mesh distance calculations and sign determination, often leveraging hardware ray tracing (e.g., OptiX) for the signing phase. It distinguishes itself from [IRIS Ray-Geometry Intersection](3250-iris-ray-geometry-intersection.md) by focusing on distance metrics rather than pure intersection, and from [Multi-Hit BVH Traversal](12728-multi-hit-bvh-traversal.md) by typically returning the single closest primitive for distance queries.

### [IRIS Ray-Geometry Intersection](3250-iris-ray-geometry-intersection.md)
IRIS is an intersection-aware ray-based sampling method for implicit editable scenes that determines samples as the maximum response points of Gaussians intersected by each ray. It solves the problem of efficiently gathering depth samples from 3D Gaussian primitives in a hardware-accelerated ray tracing pipeline. It sets itself apart from standard BVH traversal methods by replacing explicit Gaussian volume checks with proxy geometry (affine-transformed icosahedra) and leveraging OptiX Any-hit shaders to compute sampling parameters directly during intersection tests.

### [Multi-Hit BVH Traversal](12728-multi-hit-bvh-traversal.md)
Multi-Hit BVH Traversal is a SIMD-friendly clipping algorithm for ray-traced direct volume rendering (DVR) that identifies visible volume regions by intersecting viewing rays with arbitrary geometric surface primitives (planes, quadrics, triangle meshes) organized in a Bounding Volume Hierarchy (BVH). It sets itself apart from rasterization-based depth peeling or texture-based slicing approaches by implementing clipping as a simple two-pass algorithm that avoids multiple render passes, dynamic memory reallocation, and the conversion of parametric surfaces to polygon meshes.

### [Initial Upper Bound Estimation](15442-initial-upper-bound-estimation.md)
Initial Upper Bound Estimation computes a tight initial upper bound to prune BVH-tree traversal during distance field computation. It differs from standard BVH traversal [Bounding Volume Hierarchy (BVH) Traversal](18487-bounding-volume-hierarchy-bvh-traversal.md) by establishing a pruning threshold before traversal begins, and from [BVH-Based Distance Field Computation with Heuristic Initialization](15459-bvh-based-distance-field-computation-with-heuristic-initiali.md) by explicitly evaluating the performance trade-off between sampling cost and traversal gain.

### [Ray Tracing with BVH and Möller–Trumbore](19369-ray-tracing-with-bvh-and-m-ller-trumbore.md)
A rendering method using a PackedBVH over triangles, traversed with ray-box slab tests for pruning, and Möller–Trumbore tests for triangle intersections. It determines if a ray is occluded by any triangle (shadow ray), returning true on the first hit. Unlike sphere tracing, it requires no distance function and is exact for sharp CSG operations by walking primitive crossings along the ray. Affine maps transform the ray instead of the point during CSG interval combination.

### [BVH Traversal for Closest Point](19482-bvh-traversal-for-closest-point.md)
This method traverses a Bounding Volume Hierarchy (BVH) to find the triangle closest to a specific query point. It solves the problem of efficient nearest-neighbor search in geometric scenes by pruning branches that cannot contain a closer primitive than the current best. It sets itself apart from [Mesh BVH](1062-mesh-bvh.md) and [IRIS Ray-Geometry Intersection](3250-iris-ray-geometry-intersection.md) by operating on point-to-primitive distance rather than ray-parametric distance, and from [Multi-Hit BVH Traversal](12728-multi-hit-bvh-traversal.md) by returning only the single closest hit.

### [Ray Packet BVH Traversal](21088-ray-packet-bvh-traversal.md)
Ray Packet BVH Traversal traverses a Wald-ordered Bounding Volume Hierarchy (BVH) for a packet of rays to find the closest intersection for each active ray in the packet, or to determine which rays are occluded by triangles. It extends single-ray traversal by processing multiple rays simultaneously using a shared traversal stack and per-ray active masks. It builds on [Bounding Volume Hierarchy (BVH) Traversal](18487-bounding-volume-hierarchy-bvh-traversal.md) by handling a range of ray indices (`first` to `first + packet_size`) during node visitation and leaf intersection tests.

### Coarse Mesh Traversal via BVH
Uses a Bounding Volume Hierarchy (BVH) built over the coarse tetrahedral mesh to efficiently locate the coarse element containing a sample point [S3, unofficial]. Build a triangle BVH over the coarse mesh by inserting four triangular faces facing outside for every coarse element [S3, unofficial]. Trace rays into the BVH using OptiX Wrapper Library (OWL) hit and miss functions [S3, unofficial]. The hit function returns the hit point and the coarse tetrahedron ID [S3, unofficial]. The miss function reports no intersection with BVH faces [S3, unofficial]. Unlike element marching which uses connectivity, point location querying skips coarse elements not being sampled and allows varying refinement levels in the coarse mesh [S3, unofficial].

### BVH-based UDF evaluation with analytic gradient
Computes the unsigned distance from query points to a triangle mesh using a BVH, and provides an analytic gradient for backpropagation [S4, unofficial]. Flatten input x to [N, 3] [S4, unofficial]. Query BVH for distance udf, triangle ID tri_id, and barycentric coordinates uvw [S4, unofficial]. Clamp uvw to [1e-9, 1-1e-9] to avoid invalid barycentric coordinates at triangle edges/corners [S4, unofficial]. Interpolate nearest point on triangle using uvw and triangle vertices [S4, unofficial]. Return udf reshaped to [N, 1] [S4, unofficial]. In backward pass, retrieve saved x and nearest_points [S4, unofficial]. Compute diff = x - nearest_points [S4, unofficial]. Compute norm = diff.norm(dim=-1, keepdim=True) + 1e-8 [S4, unofficial]. Gradient is grad_output scaled by diff/norm [S4, unofficial]. Formula: $\nabla_x \text{UDF}(x) = \frac{x - p_{\text{nearest}}}{\|x - p_{\text{nearest}}\|}$ where $p_{\text{nearest}}$ is the closest point on the mesh [S4, unofficial]. Input x shape [N, 3] [S4, unofficial]. Output udf shape [N, 1] [S4, unofficial]. Saved tensors: x_flat, nearest_points [S4, unofficial].

### DOP-14 Separated Layout
A layout optimization for Discrete Oriented Polytopes (DOP-14) where the 14 bounding planes are split into two separate arrays to improve traversal performance by enabling independent memory access patterns [S5]. First check the AABB planes of the bounding volume (planes 0-2) during traversal [S5]. Only test planes 3–6 if warranted by the result of the initial AABB plane check [S5]. The BVHd type defines an Interior node with two children and a Leaf node with primitive count and data [S5]. The layout groups fields lo1, hi1, c0, c1 (planes 0-2) in one array, and lo2, hi2 (planes 3-6) in a separate array [S5]. In the layout specification, fields lo1, hi1, c0, and c1 correspond to AABB planes occupying the first array, accessed immediately [S5]. Fields lo2 and hi2 reside in a separate array, accessed only when the finer-grain intersection test is needed [S5]. Separates the logical bounding volume specification (which planes comprise a DOP-14) from the physical organization (which planes are co-located in memory), facilitating exploration of alternative representations [S5].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Efficiently skips empty space by construction [S1, unofficial]. Uses contiguous buffers for coalesced memory access [S2, unofficial].
*   **Strengths:** Avoids recursion overhead on GPUs via explicit thread-local stacks [S2, unofficial].
*   **Limitations:** Loses the flat CSR layout used in grid-based methods [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
BVH traversal is proposed as an optimization to skip empty space by construction during ray traversal [S1, unofficial]. It is implemented on GPUs using explicit stacks in local memory to avoid recursion overhead and stack overflows [S2, unofficial]. It is applied in contexts such as coarse mesh traversal for tetrahedral AMR data [S3, unofficial] and differentiable unsigned distance field computation [S4, unofficial].

## Sources
[S1] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
[S2] Optimizing Ray-Marching using CUDA for Volumetric Rendering, https://stephenlee129.github.io/volumetric-ray-marching/, fetched 2026-10-29 (unofficial)
[S3] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)
[S4] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S5] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
