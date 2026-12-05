# Octree Ray Traversal

Also called: Ray Traversal of Octree Nodes, Mid-plane Intersection Traversal

## Overview
An algorithm to find all octants in a pointer-based octree that intersect with a given ray, returning them sorted by distance (closest first) [S4, unofficial]. It uses parametric ray representation ($t$-values) to traverse the octree structure efficiently [S4, unofficial]. It builds on [Ray-Node Intersection Logic](22847-ray-node-intersection-logic.md) by computing mid-plane intersections to determine the exact traversal sequence of child octants [S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$; a pointer-based octree node; pre-computed entry/exit $t$-values for the current node's bounding box ($tx_0, ty_0, tz_0$ for entry; $tx_1, ty_1, tz_1$ for exit) [S4, unofficial].
*   **Output:** A list of intersected octants sorted by distance from the ray origin [S4, unofficial].

**Data Structures:**
*   **Octree Node:** Contains a pointer to children (array of 8 nodes or null) [S4, unofficial].
*   **RaycastingFlags:** A static constant holding a single value `f` used as a bitmask or index modifier for child array access to handle potential child reordering or symmetry [S4, unofficial].
*   **FOctreeRay:** Stores 10 floats sequentially: $Tx_0, Tx_1, Tx_m, Ty_0, Ty_1, Ty_m, Tz_0, Tz_1, Tz_m$ [S1, unofficial].

**Steps:**
1.  **Validate Bounds:** Check if the ray extends forward ($tx_1, ty_1, tz_1 \ge 0.0$) and intersects the current slab ($\max(tx_0, ty_0, tz_0) < \min(tx_1, ty_1, tz_1)$) [S1, unofficial]. If not, return immediately [S4, unofficial].
2.  **Compute Midpoints:** Calculate the mean $t$-values for the center of the current octant:
    $$
    tx_m = 0.5 \cdot (tx_0 + tx_1), \quad ty_m = 0.5 \cdot (ty_0 + ty_1), \quad tz_m = 0.5 \cdot (tz_0 + tz_1)
    $$
    [S1, unofficial].
3.  **Determine Entry Octant:** Compute the first child octant index $k \in \{0, \dots, 7\}$ using constant shifting and binary-or operations based on the ray's position relative to the node center: $k = (tx_0 > tx_m ? 4 : 0) \mid (ty_0 > ty_m ? 2 : 0) \mid (tz_0 > tz_m ? 1 : 0)$ [S3, S5][S7, unofficial].
4.  **Sort Mid-Plane Intersections:** Compute the $t$-values where the ray crosses the X, Y, and Z mid-planes ($tx_m, ty_m, tz_m$) and sort these distances in a separate array `axis_isects[]` to sequentially march across the child octants in the correct traversal order [S5][S7, unofficial].
5.  **Traverse Octants:** Loop through octants starting from $k$ [S3]. For each octant, compute child slab bounds based on the crossed mid-planes, recurse, and update $k$ by inverting the corresponding bit in the traversal bitmask along the axis of the crossed mid-plane [S3, S5][S7, unofficial].
6.  **Terminate:** Octant 7 (far top right) is the last possible octant reachable from the entry point in this traversal order [S4, unofficial]. After processing octant 7, the loop terminates by setting `current_octant = 8` [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(node, tx0, ty0, tz0, tx1, ty1, tz1, result, flags=0):
    # Validate traversal bounds: ray must extend forward and intersect the slab
    if tx1 < 0.0 or ty1 < 0.0 or tz1 < 0.0:
        return
    if max(tx0, ty0, tz0) >= min(tx1, ty1, tz1):
        return

    # Compute midpoints for the center of the current octant
    tx_m = 0.5 * (tx0 + tx1)
    ty_m = 0.5 * (ty0 + ty1)
    tz_m = 0.5 * (tz0 + tz1)

    # Determine entry octant index (0-7) using constant shifting and binary-or
    current_octant = (4 if tx0 > tx_m else 0) | (2 if ty0 > ty_m else 0) | (1 if tz0 > tz_m else 0)

    # Compute and sort mid-plane intersections to determine traversal order
    # Stores (t_value, axis_index) where axis_index: 0=X, 1=Y, 2=Z
    mid_planes = sorted([(tx_m, 0), (ty_m, 1), (tz_m, 2)], key=lambda x: x[0])
    crossed = [False, False, False]
    t_current = max(tx0, ty0, tz0)

    while current_octant < 8:
        # Access child node with RaycastingFlags mask for reordering/symmetry
        child_idx = flags ^ current_octant
        if node.children and node.children[child_idx]:
            # Compute child slab bounds based on octant position relative to mid-planes
            c_tx0, c_ty0, c_tz0 = tx0, ty0, tz0
            c_tx1, c_ty1, c_tz1 = tx1, ty1, tz1
            if current_octant & 4: c_tx0 = tx_m
            else: c_tx1 = tx_m
            if current_octant & 2: c_ty0 = ty_m
            else: c_ty1 = ty_m
            if current_octant & 1: c_tz0 = tz_m
            else: c_tz1 = tz_m
            traverse_octree(node.children[child_idx], c_tx0, c_ty0, c_tz0, c_tx1, c_ty1, c_tz1, result, flags)

        # Move to next octant by inverting bitmask along corresponding mid-plane axes traversed
        next_axis = -1
        for t_val, axis in mid_planes:
            if t_val > t_current and not crossed[axis]:
                next_axis = axis
                break

        if next_axis == -1:
            break

        crossed[next_axis] = True
        current_octant ^= (4 if next_axis == 0 else 2 if next_axis == 1 else 1)
        t_current = mid_planes[[0, 1, 2].index(next_axis)][0]
```

**Parameters:**
*   $tx_0, ty_0, tz_0$: The ray projection parameters ($t$-values) at the entry point of the current octant for the x, y, and z axes respectively [S4, unofficial].
*   $tx_1, ty_1, tz_1$: The ray projection parameters ($t$-values) at the exit point of the current octant for the x, y, and z axes respectively [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero-Length Rays:** Cause division by zero during normalization; handled by returning a zero vector or safe default [S1, unofficial].
*   **Ambiguous Impact Normals:** At node faces, resolved by selecting the axis with the maximum absolute distance between impact point and node center, ensuring a single dominant normal direction [S1, unofficial].
*   **Cap Node Neighbor Finding:** For cap nodes, skip the isovalue min/max range check and recursive child traversal [S3]. Determine the values of eight forward-neighbor voxels [S3]. Check if the neighbor lies within the same cap node using the bitwise AND of the current child octant index (`child`) and the neighbor direction (`dir`): `if (child & dir)` [S3]. If false, retrieve the value directly from `cap.scalars[dir idx]` [S3]. If true, proceed with neighbor-finding logic [S3]. Between 1 and 8 voxels in the neighborhood of a ray-intersected voxel may lie within the same cap node, requiring efficient local access [S3].

## Subtopics

### [Ray-Octree Traversal (Gargantini and Atkinson variant)](1890-ray-octree-traversal-gargantini-and-atkinson-variant.md)
Traverses an octree by fully sorting child octants based on the intersection order of the X, Y, and Z mid-planes, exploiting binary arithmetic on integer coordinates to determine the traversal sequence. Unlike its sibling [Ray Traversal of Octree Nodes](1841-ray-traversal-of-octree-nodes.md), which determines the order of mid-plane intersections to guide recursive descent, this variant explicitly sorts these intersections to march sequentially through child octants, often using neighbor-finding for non-leaf transitions or specialized routines for leaves/caps. It is distinguished by its use of rational arithmetic to maintain precision in $t$-value comparisons, avoiding the floating-point errors inherent in standard implementations.

### [IEEE-754 Bit Manipulation Octree Traversal](3907-ieee-754-bit-manipulation-octree-traversal.md)
Performs ray traversal through a sparse voxel octree by interpreting the IEEE-754 bit representation of floating-point coordinates to determine node depth and child indices, avoiding explicit pointer chasing or coordinate division. It replaces arithmetic division and modulo operations with bitwise shifts and masks on the mantissa.

### [Stack-based Octree Traversal with Direction Flipping](5007-stack-based-octree-traversal-with-direction-flipping.md)
A stack-based algorithm for traversing an octree structure along a ray, handling arbitrary ray directions by flipping the coordinate system and ray parameters to ensure positive traversal direction. It differs from [Ray Traversal of Octree Nodes](1841-ray-traversal-of-octree-nodes.md) by using an explicit stack to manage backtracking and state, rather than relying solely on mid-plane intersection logic for control flow, and from [Ray-Octree Traversal (Gargantini and Atkinson variant)](1890-ray-octree-traversal-gargantini-and-atkinson-variant.md) by normalizing ray direction to simplify child index calculation via XOR masking.

### [Ray-Octree Boundary Intersection](11318-ray-octree-boundary-intersection.md)
Calculates the entry and exit distances of a ray relative to the bounding box of an octree root node. It normalizes the ray direction to be strictly positive to simplify intersection logic and handles zero-direction components to prevent division by zero. This method serves as the core intersection test within the broader [Octree Raycasting](11317-octree-raycasting.md) framework, determining if a ray intersects the octree's spatial bounds before initiating traversal. It distinguishes itself from [Ray-Octant Traversal (Entry)](11321-ray-octant-traversal-entry.md) by operating on the aggregate root bounding box rather than individual octant primitives, providing the initial hit test for the entire structure.

### [Ray-Octant Traversal (Entry)](11321-ray-octant-traversal-entry.md)
Determines the index of the first octant a ray enters within a local 2×2×2 block of an octree, and the index of the subsequent octant the ray traverses. It maps ray-parametric intersections to discrete octant indices using axis-aligned comparisons.

### [Octree Raycasting (Point Intersection)](11324-octree-raycasting-point-intersection.md)
Finds points within a pointer-based octree that intersect with a given ray by iterating through intersecting octants and testing the points contained within them.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of intersected octants [S3]. The algorithm has moderate initial cost for computing and sorting mid-plane intersections, but subsequent traversal is trivial [S3]. In the worst case (ray passing through all occupied nodes), it is $O(N)$ where $N$ is the number of nodes [G].
*   **Memory Complexity:** $O(D)$ where $D$ is the depth of the octree, due to recursion stack [G].
*   **Strengths:** Efficient for sparse data; avoids sampling empty space; returns intersected octants in sorted order (closest first) [S4, unofficial]. It is faster on average than sphere marching because it utilizes empty octree nodes with smaller average depth, despite requiring more iterations [S2].
*   **Limitations:** Requires pointer-based octree structure; recursion depth can be an issue on hardware with limited stack size; not optimized for dense volume rendering without additional leaf-level sampling strategies [G].
*   **When to Use:** When discrete octant intersection is required (e.g., for point clouds, boundary detection, or as a pre-pass for volume rendering) [G].
*   **When Not to Use:** For dense volume rendering where voxel-level sampling is needed; consider [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) instead [G].

## Background
Originated from the `sparse-octree` module by vanruesc [S4, unofficial]. The method is implemented in `UNav3DRaycaster` for Unreal Engine navigation volumes to perform line-of-sight checks, occlusion counting, and debug visualization of traversed octree nodes [S1, unofficial]. It is also used in interactive isosurface ray tracing of large octree volumes, where it computes the order of intersection of the X, Y, and Z mid-planes to determine the exact traversal sequence of child octants [S6, S7, unofficial].

## Sources
[S1] darbycostello/Nav3D, https://github.com/darbycostello/Nav3D, fetched 2026-10-26 (unofficial)
[S2] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
[S3] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S4] sparse-octree module, https://github.com/vanruesc/sparse-octree, fetched 2026-10-27 (unofficial)
[S5] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S6] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S7] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
