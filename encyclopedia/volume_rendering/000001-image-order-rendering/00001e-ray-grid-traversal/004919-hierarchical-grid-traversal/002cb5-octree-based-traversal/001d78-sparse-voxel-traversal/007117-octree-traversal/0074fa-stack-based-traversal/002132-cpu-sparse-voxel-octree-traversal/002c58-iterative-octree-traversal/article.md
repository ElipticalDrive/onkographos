# Iterative Octree Traversal

Also called: BaseOctreeRenderer, Non-recursive Octree Ray Tracing, Ray-Tree Traversal for Color Rendering, Ray-Tree Traversal for Depth Visualization, Rekursionsfreie Traversierung eines Octree, Stack-based Octree Traversal, WorkOctreeRenderer

## Overview
Iterative Octree Traversal is a method for raycasting against a 3D Sparse Voxel Octree (SVO) that replaces recursive function calls with an explicit stack-based loop, primarily to satisfy GPU shader constraints or to enable fine-grained control over traversal depth [S2, S4, unofficial]. It differs from [Recursive Octree Traversal](2632-recursive-octree-traversal.md) by managing state manually, and from [Parametric Octree Traversal](2361-parametric-octree-traversal.md) by using a greedy, distance-based selection of the next node to visit rather than a strict parametric ordering [S2, unofficial]. The algorithm finds the closest voxel intersection by iteratively popping nodes, testing ray-AABB intersections, and pushing valid children onto a stack, backtracking when a "false positive" (a parent hit but no closer child hit) occurs [S2, unofficial].

## How it works
**Inputs:** Ray $r$ (origin $o$, direction $d$), Octree root node, maximum iteration count `maxIterations`.
**Outputs:** Closest intersection distance $t$ or -1 if no hit.

**Data Structures:**
1.  **Stack:** A fixed-size array `stack[STACK_SIZE]` (e.g., 100) or dynamic list. Each element `stack_item_t` contains:
    *   `tx0, ty0, tz0`: Entry slab boundaries (scaled to fixed-point integers `tnum`).
    *   `tx1, ty1, tz1`: Exit slab boundaries (scaled).
    *   `adr`: Node address/index in the octree data structure.
    *   `idx`: Current child index being processed (0-7).
2.  **State Arrays (GPU/CPU Hybrid variants):** For depth-aware backtracking, arrays of fixed length (e.g., 4) are used:
    *   `skipListPerDepth[4]`: Bitmask of visited children per depth level.
    *   `parentListPerDepth[4]`: Index of the parent node at each depth.
    *   `positionListPerDepth[4]`: Position of the parent node at each depth.
3.  **State Struct (Alternative Implementation):**
    *   `m_node_address` (uint32_t): Current node address.
    *   `m_child_num` (uint32_t): Next child to visit.
    *   `m_morton_code` (uint32_t): Traversal path code.

**Preprocessing:**
1.  **Ray Normalization:** If any component of $d$ is zero, add a small epsilon (e.g., 0.001) to avoid division by zero [S5, unofficial]. If a component is negative, negate the corresponding $o$ and $d$ components and set a `dir_mask` bit (x=4, y=2, z=1) to track coordinate flipping [S5, unofficial].
2.  **Slab Calculation:** Compute initial slab boundaries for the octree bounds $[min_x, max_x], [min_y, max_y], [min_z, max_z]$:
    $$ tx_0 = \frac{min_x - o_x}{d_x}, \quad tx_1 = \frac{max_x - o_x}{d_x} $$
    $$ ty_0 = \frac{min_y - o_y}{d_y}, \quad ty_1 = \frac{max_y - o_y}{d_y} $$
    $$ tz_0 = \frac{min_z - o_z}{d_z}, \quad tz_1 = \frac{max_z - o_z}{d_z} $$
    [S5, unofficial]
3.  **Scaling:** Scale slab boundaries by a fixed-point factor `tnum_scale` (e.g., 10000) to convert to integer coordinates `tnum` for efficient traversal [S5, unofficial].

**Algorithm Steps:**
1.  Initialize `t = +∞` (best intersection distance).
2.  Push the root node onto the stack with its initial slab boundaries.
3.  While the stack is not empty:
    a.  Pop the top node $n$ from the stack.
    b.  Perform Ray-AABB intersection test between $r$ and the bounding box $b$ of $n$, yielding $t'$ [S4, unofficial].
    c.  If $t' \in (0, t)$ (intersection is valid and closer than current best):
        i.  If $n$ is a leaf (voxel):
            *   Update $t = t'$ [S4, unofficial].
            *   (Optional) Extract color/depth data from the leaf [S1, unofficial].
        ii. If $n$ is an internal node:
            *   Compute child slab boundaries. For each child $i \in \{0..7\}$:
                *   Calculate child entry/exit slabs based on the parent's slabs and the child's octant position [S5, unofficial].
                *   **Non-Intersectable Node Omission:** If a child's minimum slab boundary $t_{i1}$ is less than the current best $t_{min}$ (or maximum $t_{i0}$ is greater than $t_{max}$), skip this child [S4, unofficial].
                *   If the child is valid (not empty) and not culled, push it onto the stack with its computed slab boundaries [S5, unofficial].
                *   *Note:* Children are often pushed in reverse order (7 down to 0) so that the first child (closest in Morton code or spatial order) is popped first [S4, unofficial].
    d.  Else (if $n$ was hit but $t$ was not updated, or $n$ is a parent of a previously hit node):
        *   This indicates a "false positive" where the parent was closer but its children are not [S2, unofficial].
        *   Backtrack: Pop the next node from the stack (which represents the next sibling or an ancestor's sibling) [S2, unofficial].

**Pseudocode (GPU-style with explicit stack):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterative_octree_traversal(ray, octree_root, max_iterations):
    # Ray preprocessing
    if ray.d.x == 0: ray.d.x += 0.001
    if ray.d.y == 0: ray.d.y += 0.001
    if ray.d.z == 0: ray.d.z += 0.001
    
    # Initial slab calculation for root
    tx0 = (octree_root.min.x - ray.o.x) / ray.d.x
    tx1 = (octree_root.max.x - ray.o.x) / ray.d.x
    ty0 = (octree_root.min.y - ray.o.y) / ray.d.y
    ty1 = (octree_root.max.y - ray.o.y) / ray.d.y
    tz0 = (octree_root.min.z - ray.o.z) / ray.d.z
    tz1 = (octree_root.max.z - ray.o.z) / ray.d.z
    
    # Scale to fixed point if using integer arithmetic
    tnum_scale = 10000
    tx0 *= tnum_scale; tx1 *= tnum_scale
    ty0 *= tnum_scale; ty1 *= tnum_scale
    tz0 *= tnum_scale; tz1 *= tnum_scale
    
    # Stack initialization
    stack = []
    stack.push({
        'tx0': tx0, 'ty0': ty0, 'tz0': tz0,
        'tx1': tx1, 'ty1': ty1, 'tz1': tz1,
        'node': octree_root,
        'child_idx': 0
    })
    
    best_t = float('inf')
    
    for iteration in range(max_iterations):
        if not stack:
            break
            
        item = stack.pop()
        node = item.node
        
        # Ray-AABB intersection for current node
        t_hit = ray_aabb_intersect(ray, node.bounds)
        
        if t_hit > 0 and t_hit < best_t:
            if node.is_leaf():
                best_t = t_hit
                # Process leaf data (color/depth)
                break # Found closest leaf
            else:
                # Internal node: push children
                # Compute child slabs and push valid ones
                for i in range(7, -1, -1): # Reverse order for stack
                    child = node.children[i]
                    if child is None:
                        continue
                    
                    # Calculate child slab boundaries
                    # Logic depends on octant index i and parent slabs
                    # Example: split tx0/tx1 based on midpoints
                    child_tx0, child_tx1 = compute_child_slab(item.tx0, item.tx1, i, axis=0)
                    child_ty0, child_ty1 = compute_child_slab(item.ty0, item.ty1, i, axis=1)
                    child_tz0, child_tz1 = compute_child_slab(item.tz0, item.tz1, i, axis=2)
                    
                    # Culling: if child exit < best_t, skip
                    if child_tx1 < best_t or child_ty1 < best_t or child_tz1 < best_t:
                        continue
                        
                    stack.push({
                        'tx0': child_tx0, 'ty0': child_ty0, 'tz0': child_tz0,
                        'tx1': child_tx1, 'ty1': child_ty1, 'tz1': child_tz1,
                        'node': child,
                        'child_idx': 0
                    })
    
    if best_t == float('inf'):
        return -1
    return best_t
```

**Parameters:**
*   `maxIterations`: Maximum number of iterations to find the ideal leaf node hit. Allows assigning different compute time to different operations (e.g., shadow quality) [S2, unofficial].
*   `STACK_SIZE`: Maximum depth of the traversal stack. Set to 100 in some implementations [S5, unofficial].
*   `tnum_scale`: Fixed-point scaling factor for slab coordinates. Set to 10000 [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Ray Direction:** Division by zero in slab intersection. Handled by adding 0.001 to the component [S5, unofficial].
*   **Negative Ray Direction:** Requires flipping ray origin and direction to maintain consistent traversal order, tracked via `dir_mask` [S5, unofficial].
*   **False Positives:** A parent node may have the shortest distance to the viewer, but its children might not be hit by the ray, or a child of a different parent might be closer. The algorithm handles this by backtracking to the parent and checking the next best child [S2, unofficial].
*   **HLSL Recursion Limit:** HLSL does not support general method recursion, requiring this iterative approach with explicit stack management [S2, unofficial].

## Subtopics

### [ESVO (Efficient Sparse Voxel Octrees)](3089-esvo-efficient-sparse-voxel-octrees.md)
ESVO is a GPU-based ray casting algorithm that uses a Sparse Voxel Octree (SVO) to reduce voxel storage costs and enable real-time rendering of large scenes. It sets itself apart from sibling methods by using a compact 4-byte node encoding with a depth-first (z-curve) memory layout, which optimizes for localized memory access patterns on the GPU. Unlike [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md) which may use larger leaf nodes or different traversal strategies, ESVO relies on a near 1:1 port of the original implementation with specific pointer encoding changes to facilitate buffer-less tree construction. It builds on [Iterative Octree Traversal](2618-iterative-octree-traversal.md) by adapting the traversal loop to the specific memory layout and pointer resolution rules of the SVO.

### [Octree Traversal with Fixed-Size Leaf Volumes](3900-octree-traversal-with-fixed-size-leaf-volumes.md)
This method accelerates sparse voxel octree (SVO) raycasting by enforcing a uniform leaf node size, decoupling traversal depth from data sparsity and ensuring predictable memory access patterns. Unlike [Iterative Octree Traversal](2618-iterative-octree-traversal.md), which may vary leaf granularity, this approach fixes the leaf volume to 32×32×32 voxels, optimizing for hardware cache efficiency and reducing branch divergence in GPU warps, at the cost of increased false-positive checks in noisy or dense regions.

### [Octree Traversal with LOD & Constant Nodes](4181-octree-traversal-with-lod-constant-nodes.md)
This method renders a Sparse Voxel Octree (SVO) on the CPU by traversing the hierarchy to project voxels into a color buffer, using depth-sorted traversal and hierarchical culling based on projected size. It distinguishes itself from sibling methods by supporting Level of Detail (LOD) switching between constant-value nodes and textured bricks. It builds on [Iterative Octree Traversal](2618-iterative-octree-traversal.md) by adding specific logic for constant node handling and brick texture sampling.

### [Ordered List Generation via N3-Tree Traversal](5023-ordered-list-generation-via-n3-tree-traversal.md)
This method generates a list of spatial bricks ordered from closest to furthest relative to the viewpoint to avoid testing blocks behind untested unloaded blocks. It solves the problem of unnecessary data loading by ensuring that visibility tests are performed in an order where any previously reached node cannot be occluded by a subsequently reached node. It sets itself apart from sibling methods by integrating view-dependent axis prioritization directly into a depth-first traversal of the N3-tree structure, followed by a lightweight distance sort.

### [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md)
Hierarchical Ray Marching (HRM) is a ray traversal technique that dynamically switches between voxel-level stepping and octree-level skipping to optimize volume rendering performance. It solves the problem of inefficient traversal in sparse volumes by treating the octree hierarchy as a multi-resolution stepping mechanism, allowing rays to leap over large empty regions. Unlike fixed-step methods, HRM adjusts its granularity based on occupancy, coarsening when empty and refining when occupied. It differs from [ESVO](3089-esvo-efficient-sparse-voxel-octrees.md) by using a dynamic level-switching loop rather than a fixed traversal order, and from [Octree Traversal with Fixed-Size Leaf Volumes](3900-octree-traversal-with-fixed-size-leaf-volumes.md) by explicitly managing the transition between octree nodes and leaf voxels within a single iterative framework.

### [Ray-Direction Child Ordering](5462-ray-direction-child-ordering.md)
Ray-Direction Child Ordering is an iterative traversal optimization for sparse voxel octrees that processes child nodes in a sequence determined by the ray's direction, ensuring nodes closer to the ray origin are visited first. It solves the inefficiency of standard recursive traversal, which examines all eight children and performs redundant intersection tests for non-intersected subtrees, by using a deterministic neighbor-linking strategy to skip empty or non-intersected branches. Unlike its siblings, it avoids recursion entirely within a node's children by maintaining a `currNode` state and computing the next neighbor based on exit plane t-values, thereby reducing the number of intersection tests and improving performance on sparse structures.

### [Octree Iteration with Culling](11319-octree-iteration-with-culling.md)
This method performs a depth-first traversal of an octree to collect leaf nodes that intersect a specified spatial region, typically defined by a `BoxIntersector`. It solves the problem of efficiently identifying relevant geometry for rendering or physics without visiting every node in the tree. It sets itself apart from sibling methods by explicitly integrating a region intersection check at every node visit, allowing early termination of branches that lie outside the region of interest.

### [Single-kernel Octree Traversal](15600-single-kernel-octree-traversal.md)
Single-kernel octree traversal is a technique for traversing an octree for ray tracing by performing the entire traversal logic, including recursion simulation, within a single CUDA kernel execution per ray, rather than using multiple kernel launches for each recursion depth. It is preferred over multi-kernel recursion because kernel invocation overhead is high. Although single-kernel traversal may cause thread divergence due to the SIMD nature of GPUs, coherent rays in a warp traverse similarly, mitigating this issue.

### Non-Intersectable Node Omission
Optimization to avoid adding children to the stack if they cannot possibly intersect the ray closer than the current best intersection $t$. It uses precomputed slab boundaries of children [S4, unofficial]. If a child's minimum slab boundary $t_{i1}$ (for $i \in \{x,y,z\}$) is less than the current best intersection $t_{min}$, the child is guaranteed not to intersect closer than $t_{min}$ and is skipped [S4, unofficial]. Similarly, if a child's maximum slab boundary $t_{i0}$ is greater than $t_{max}$, the child is skipped [S4, unofficial]. Factors separating children of a node are defined as $((tx_0, ty_0, tz_0) + (tx_1, ty_1, tz_1)) \times 0.5$ [S4, unofficial].

## Operating characteristics
**Time Complexity:** O(log s) in the ideal case, where s is the initial size of the Octree. The leaf raycasting is O(1) as it always processes a fixed 32x32x32 volume [S2, unofficial]. In the worst case (e.g., diagonal traversal through dense regions), it can reach O(s · log s) [S2, unofficial].
**Memory Complexity:** O(d) where d is the depth of the octree, due to the explicit stack. Fixed-size arrays (e.g., `STACK_SIZE = 100`) are often used [S5, unofficial].
**Strengths:** Eliminates recursion limits (critical for GPUs/HLSL), allows fine-grained control over traversal depth and compute time allocation [S2, S4, unofficial].
**Limitations:** Requires manual stack management, potential for false positives requiring backtracking [S2, unofficial]. Performance can degrade in highly dense or diagonal scenes [S2, unofficial].

## Background
Iterative Octree Traversal was developed to address the limitations of recursive ray-tracing algorithms in environments that do not support deep recursion, such as GPU shaders (HLSL) [S2, S4, unofficial]. It is a foundational technique for real-time volume rendering on GPUs and efficient CPU-based sparse voxel rendering. The method is described in works such as "Rekursionsfreie Traversierung eines Octree" (Non-recursive Octree Traversal) [S2, unofficial] and "Estudio de la compresión y la eficiencia del Sparse Voxel Octree" [S4, unofficial].

## Sources
[S1] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S3] Discrete Ray-Tracing of Huge Voxel Spaces - doczz.net, https://doczz.net/doc/7276913/discrete-ray-tracing-of-huge-voxel-spaces, fetched 2026-10-25 (unofficial)
[S4] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S5] skyfex/svo-workbench, https://github.com/skyfex/svo-workbench, fetched 2026-10-26 (unofficial)
[S6] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
