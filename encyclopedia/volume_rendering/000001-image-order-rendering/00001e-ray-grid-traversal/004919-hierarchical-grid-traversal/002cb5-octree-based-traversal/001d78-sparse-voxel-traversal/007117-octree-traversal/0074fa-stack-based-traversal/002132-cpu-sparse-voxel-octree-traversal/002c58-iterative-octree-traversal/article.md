# Iterative Octree Traversal

Also called: BaseOctreeRenderer, Non-recursive Octree Ray Tracing, Ray-Tree Traversal for Color Rendering, Ray-Tree Traversal for Depth Visualization, Rekursionsfreie Traversierung eines Octree, Stack-based Octree Traversal, WorkOctreeRenderer

## Overview
Iterative Octree Traversal is a method for raycasting against a Sparse Voxel Octree (SVO) that replaces recursive function calls with an explicit stack-based data structure, primarily to satisfy GPU shader constraints or to enable fine-grained control over traversal state on the CPU [S2, S4, unofficial]. It differs from [Recursive Octree Traversal](2632-recursive-octree-traversal.md) by managing the call stack manually, and from [Parametric Octree Traversal](2361-parametric-octree-traversal.md) by using a greedy, distance-based selection of the next node to visit rather than strict parametric ordering [S2, unofficial]. The algorithm solves the problem of finding the closest voxel intersection in a hierarchical structure without relying on language-level recursion, handling false positives by backtracking to parent nodes when a selected child yields no hit [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ defined by origin $o$ and direction $d$; an octree root node; maximum iteration count `maxIterations` [S2, unofficial].
*   **Output:** The distance $t$ to the closest intersected voxel, or $-1$ if no hit is found [S4, unofficial].

**Data Structures:**
1.  **Stack:** A fixed-size array simulating the call stack. In GPU implementations (HLSL), this is often implemented via parallel arrays to track depth state:
    *   `skipListPerDepth[4]`: Bitmask array tracking visited children at each depth level [S2, unofficial].
    *   `parentListPerDepth[4]`: Array storing the index of the parent node at each depth level [S2, unofficial].
    *   `positionListPerDepth[4]`: Array storing the 3D position (`float3`) of the parent node at each depth level [S2, unofficial].
    *   *Note:* The size 4 is specific to implementations where the depth is limited or compressed, though general implementations may use a larger `STACK_SIZE` (e.g., 100) [S2, S5, unofficial].
2.  **Stack Item (CPU/General):** Contains slab boundaries (`tx0, ty0, tz0, tx1, ty1, tz1`), node address (`adr`), and current child index (`idx`) [S5, unofficial].
3.  **State Struct:** Contains `m_node_address`, `m_child_num`, and `m_morton_code` [S6, unofficial].

**Algorithm Steps:**

1.  **Ray Normalization and Pre-computation:**
    *   If any ray direction component $d_i$ is zero, add a small epsilon (e.g., 0.001) to avoid division by zero [S5, unofficial].
    *   If $d_i < 0$, negate the ray origin $o_i$ and direction $d_i$, and set a bit in `dir_mask` (x=4, y=2, z=1) to track coordinate flipping [S5, unofficial].
    *   Compute slab entry and exit distances for the octree bounds:
        $$tx_0 = \frac{min_x - o_x}{d_x}, \quad tx_1 = \frac{max_x - o_x}{d_x}$$
        $$ty_0 = \frac{min_y - o_y}{d_y}, \quad ty_1 = \frac{max_y - o_y}{d_y}$$
        $$tz_0 = \frac{min_z - o_z}{d_z}, \quad tz_1 = \frac{max_z - o_z}{d_z}$$
        [S5, unofficial]
    *   Scale slab boundaries by a fixed-point factor (e.g., `tnum_scale = 10000`) to convert to integer coordinates for traversal [S5, unofficial].

2.  **Initialization:**
    *   Initialize `skipListPerDepth`, `parentListPerDepth`, and `positionListPerDepth` [S2, unofficial].
    *   Set `currentDepth = 0` [S2, unofficial].
    *   Push the root node onto the stack. Set `minDistToNode` to infinity [S2, S4, unofficial].

3.  **Traversal Loop:**
    *   Iterate up to `maxIterations` [S2, unofficial].
    *   **Pop Node:** Retrieve the current node $n$ from the stack [S4, unofficial].
    *   **Intersection Test:** Perform a Ray-AABB intersection test between ray $r$ and the bounding box $b$ of node $n$, resulting in $t'$ [S4, unofficial].
    *   **Check Hit:** If $t' \in (0, t)$ (intersection is valid and closer than current best $t$):
        *   **If $n$ is a leaf (voxel):**
            *   Update $t = t'$ [S4, unofficial].
            *   Extract color/depth data from the leaf [S1, unofficial].
            *   Break traversal loop [S1, unofficial].
        *   **If $n$ is an internal node:**
            *   Compute child slab boundaries. Calculate midpoints $tm = 0.5 \times (t0 + t1)$ [S1, S4, unofficial].
            *   Determine the order of children to visit based on ray direction (greedy approach: closest child first) [S2, unofficial].
            *   **Push Children:** Iterate through the 8 children.
                *   Check if the child has data (`child.hasData`) [S2, unofficial].
                *   **Non-Intersectable Node Omission:** If a child's minimum slab boundary $t_{i1}$ is less than the current best intersection $t_{min}$, or if $t_{i0}$ is greater than $t_{max}$, skip the child [S4, unofficial].
                *   If the child is valid and not culled, push its slab boundaries and address onto the stack [S5, unofficial].
                *   *Note:* Children are pushed in reverse order (8 down to 1) so that the closest child (index 1) is popped first [S4, unofficial].

4.  **Backtracking (False Positive Handling):**
    *   If the selected child yields no hit (or `voxelFound` remains false after checking all candidates in the current scope), the algorithm backtracks [S2, unofficial].
    *   If `nextParent.isNull` is true (no valid next child found at current depth):
        *   Decrement `currentDepth` [S2, unofficial].
        *   If `currentDepth < 0`, terminate (no hit) [S2, unofficial].
        *   Retrieve the parent from `parentListPerDepth[currentDepth]` [S2, unofficial].
        *   Reset `skipListPerDepth[currentDepth]` to 0 to allow re-evaluation of siblings if necessary, or mark the current child as visited in `skipListPerDepth` before moving up [S2, unofficial].
    *   If a valid `nextParent` exists (forward traversal to next sibling):
        *   Mark the current child as visited: `skipListPerDepth[currentDepth] |= (1 << usedIndex)` [S2, unofficial].
        *   Update `parent` and `currentIndex` to the next sibling [S2, unofficial].
        *   Increment `currentDepth` [S2, unofficial].

5.  **Termination:**
    *   If the stack is empty and no hit was found, return $-1$ [S4, unofficial].
    *   If a hit was found, return $t$ [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterative_octree_traversal(ray, octree_root, max_iterations):
    # 1. Pre-computation
    r = ray.copy()
    dir_mask = 0
    if r.d.x == 0: r.d.x += 0.001
    if r.d.x < 0: r.o.x = -r.o.x; r.d.x = -r.d.x; dir_mask |= 4
    if r.d.y == 0: r.d.y += 0.001
    if r.d.y < 0: r.o.y = -r.o.y; r.d.y = -r.d.y; dir_mask |= 2
    if r.d.z == 0: r.d.z += 0.001
    if r.d.z < 0: r.o.z = -r.o.z; r.d.z = -r.d.z; dir_mask |= 1

    # Compute slab boundaries for root
    tx0 = (octree_root.min.x - r.o.x) / r.d.x
    tx1 = (octree_root.max.x - r.o.x) / r.d.x
    ty0 = (octree_root.min.y - r.o.y) / r.d.y
    ty1 = (octree_root.max.y - r.o.y) / r.d.y
    tz0 = (octree_root.min.z - r.o.z) / r.d.z
    tz1 = (octree_root.max.z - r.o.z) / r.d.z
    
    # Scale for integer traversal if needed
    tnum_scale = 10000
    tx0 *= tnum_scale; tx1 *= tnum_scale
    ty0 *= tnum_scale; ty1 *= tnum_scale
    tz0 *= tnum_scale; tz1 *= tnum_scale

    # 2. Initialization
    # Using parallel arrays to simulate stack state for depth tracking
    skip_list = [0] * 4
    parent_list = [0] * 4
    pos_list = [None] * 4
    
    current_depth = 0
    stack = []
    stack.append({
        'node': octree_root,
        't0': (tx0, ty0, tz0),
        't1': (tx1, ty1, tz1),
        'tm': None # Midpoints calculated on demand
    })
    
    min_dist = float('inf')
    hit_node = None

    # 3. Main Loop
    for iteration in range(max_iterations):
        if not stack:
            break
            
        # Pop current node
        state = stack.pop()
        node = state['node']
        t0 = state['t0']
        t1 = state['t1']
        
        # Ray-AABB intersection
        t_prime = ray_aabb_intersect(r, node.bbox)
        
        if 0 < t_prime < min_dist:
            if node.is_leaf():
                min_dist = t_prime
                hit_node = node
                break # Found closest leaf
            else:
                # Internal node: push children
                # Calculate midpoints
                tm = tuple((t0[i] + t1[i]) * 0.5 for i in range(3))
                
                # Determine child order (greedy: closest first)
                # This depends on dir_mask and slab boundaries
                child_order = get_child_order(t0, t1, tm, dir_mask)
                
                for i in child_order:
                    child = node.children[i]
                    if child is None or not child.has_data:
                        continue
                    
                    # Non-Intersectable Node Omission
                    # Compute child slab boundaries based on octant index i
                    child_t0, child_t1 = compute_child_slabs(t0, t1, tm, i, dir_mask)
                    
                    # Check if child can intersect closer than current best
                    # If child's min slab > min_dist, skip
                    if min(child_t0) > min_dist:
                        continue
                        
                    # Push child to stack
                    stack.append({
                        'node': child,
                        't0': child_t0,
                        't1': child_t1,
                        'tm': None
                    })
                    
                    # Update depth tracking for backtracking logic if using parallel arrays
                    # (Simplified for this pseudocode: stack handles the hierarchy)
                    
    if hit_node:
        return min_dist, hit_node
    else:
        return -1, None
```

## Subtopics

### [ESVO (Efficient Sparse Voxel Octrees)](3089-esvo-efficient-sparse-voxel-octrees.md)
Enforces strict nearest-to-farthest traversal order using an iterative stack to enable correct alpha blending and early ray termination.

### [Octree Traversal with Fixed-Size Leaf Volumes](3900-octree-traversal-with-fixed-size-leaf-volumes.md)
Fixes leaf volume size (e.g., 32×32×32) to optimize hardware cache efficiency and reduce branch divergence.

### [Octree Traversal with LOD & Constant Nodes](4181-octree-traversal-with-lod-constant-nodes.md)
Supports Level of Detail switching between constant-value nodes and textured bricks during traversal.

### [Ordered List Generation via N3-Tree Traversal](5023-ordered-list-generation-via-n3-tree-traversal.md)
Generates a depth-sorted list of spatial bricks to avoid testing blocks behind untested unloaded blocks.

### [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md)
Dynamically switches between voxel-level stepping and octree-level skipping based on occupancy.

### [Ray-Direction Child Ordering](5462-ray-direction-child-ordering.md)
Processes child nodes in a sequence determined by the ray's direction to minimize intersection tests.

### [Octree Iteration with Culling](11319-octree-iteration-with-culling.md)
Integrates region intersection checks at every node visit to terminate branches outside the region of interest.

### [Single-kernel Octree Traversal](15600-single-kernel-octree-traversal.md)
Performs the entire traversal logic within a single CUDA kernel execution per ray to avoid kernel invocation overhead.

## Operating characteristics
*   **Time Complexity:** $O(\log s)$ in the ideal case, where $s$ is the initial size of the Octree [S2, unofficial]. The leaf raycasting is $O(1)$ as it processes a fixed volume (e.g., 32×32×32) [S2, unofficial]. In the worst case (e.g., diagonal traversal through dense regions), it can reach $O(s \cdot \log s)$ [S2, unofficial].
*   **Memory Complexity:** Depends on the stack size. Fixed-size arrays (e.g., depth 4 or 100) are used to simulate the stack, keeping memory usage bounded and predictable [S2, S5, unofficial].
*   **Strengths:** Complies with GPU shader constraints that do not support recursion [S2, S4, unofficial]; allows variable compute time allocation via `maxIterations` [S2, unofficial]; handles false positives via backtracking [S2, unofficial].
*   **Limitations:** Potential for high intersection test counts in sparse regions if not optimized with culling [S4, unofficial]; fixed stack size may limit deep trees if not sized appropriately [S5, unofficial].
*   **When to use:** GPU rendering (HLSL/Metal) where recursion is prohibited; CPU rendering where explicit control over traversal state is needed [S2, S4, unofficial].

## Background
The method originated as a solution to the lack of general recursion support in HLSL (High-Level Shading Language) for GPU raycasting [S2, unofficial]. It was developed to replace recursive octree traversal algorithms with an iterative, stack-based approach that simulates the call stack using fixed-size arrays [S2, S4, unofficial]. The algorithm is often cited in the context of "Rekursionsfreie Traversierung eines Octree" (Non-recursive Octree Traversal) [S2, unofficial]. It builds on the principles of discrete ray-tracing and 3D DDA (Digital Differential Analyzer) methods [S3, unofficial].

## Sources
[S1] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S3] Discrete Ray-Tracing of Huge Voxel Spaces - doczz.net, https://doczz.net/doc/7276913/discrete-ray-tracing-of-huge-voxel-spaces, fetched 2026-10-25 (unofficial)
[S4] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S5] skyfex/svo-workbench, https://github.com/skyfex/svo-workbench, fetched 2026-10-26 (unofficial)
[S6] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
