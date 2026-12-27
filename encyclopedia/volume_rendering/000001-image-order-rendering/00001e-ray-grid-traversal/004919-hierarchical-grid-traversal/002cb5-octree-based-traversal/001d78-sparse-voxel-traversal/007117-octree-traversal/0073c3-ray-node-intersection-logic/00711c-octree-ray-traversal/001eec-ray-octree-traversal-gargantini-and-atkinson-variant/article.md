# Ray-Octree Traversal (Gargantini and Atkinson variant)

Also called: Atkinson traversal, Gargantini and Atkinson Octree Ray Traversal, Gargantini and Atkinson Octree Traversal, Gargantini and Atkinson Ray-Octree Traversal, Gargantini and Atkinson variant, Gargantini traversal

## Overview
This method traverses an octree to find all octants intersecting a given ray, processing them in traversal order [S3][S4]. It differs from its parent [Octree Ray Traversal](11317-octree-ray-traversal.md) by fully sorting child octants by their intersection order with X, Y, and Z mid-planes, exploiting binary arithmetic on integer coordinates [S3][S4]. Unlike the original Gargantini algorithm which uses neighbor-finding routines to step between cells [S1], this variant marches sequentially through children using bitmasks, avoiding pointer chasing and stack overhead [S3][S5, unofficial]. It is distinct from [IEEE-754 Bit Manipulation Octree Traversal](3907-ieee-754-bit-manipulation-octree-traversal.md) by relying on exact mid-plane sorting rather than floating-point bit patterns, and from [Stack-based Octree Traversal with Direction Flipping](5007-stack-based-octree-traversal-with-direction-flipping.md) by using an iterative child-marching loop [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $B$ and direction $M$ (parametric form $P(t) = B + tM$), octree root node, space width $W$ (power of 2, origin at $(0,0,0)$), and traversal bounds $t_{enter}$ and $t_{exit}$ [S1][S3].
*   **Output:** Sequence of octants intersected by the ray, processed in order of increasing $t$ [S3][S4].

**Data Structures:**
*   `OctNode`: Contains `child_offset` (index into children array, -1 for leaves), `child_mins` and `child_maxs` (scalar ranges for each child), and `child_start` (base index for caps) [S5, unofficial].
*   `axis_table`: Constant array mapping axis indices to bitmasks: `{4, 2, 1}` corresponding to X, Y, Z [S5, unofficial].
*   `cell`: Integer coordinates $(x, y, z)$ representing the current octant's position in octree space [S5, unofficial].

**Algorithm Steps:**
1.  **Initialization:**
    *   Generate rays in canonical octree space $[0, 2^{d_{max}}]$ so no additional transform is required [S3][S4].
    *   Perform a standard ray-bounding box test on the root to discard non-intersecting rays, yielding $t_{enter}$ and $t_{exit}$ [S2][S4].
    *   Initialize `cell` to $(0, 0, 0)$ and set `child_tenter = t_enter` [S5, unofficial].
2.  **Mid-plane Sorting:**
    *   For the current node at a given depth, compute the octree-space coordinates of the mid-planes dividing the child octants: $center = cell \mid child\_bit$ [S3][S5, unofficial].
    *   Evaluate the intersection distances to these mid-planes: $t_{center} = (center - B) / M$ [S5, unofficial].
    *   Sort the three $t_{center}$ values to determine the exact traversal order of the child octants, storing the sorted axis indices in `axis_isects[]` [S3][S5, unofficial].
3.  **Child Traversal Loop:**
    *   Determine the first child octant using constant shifting and binary-or operations based on comparing $p_{enter} = B + M \cdot t_{enter}$ to $center$ [S3][S5, unofficial].
    *   Iterate through the sorted `axis_isects[]` while $t_{center} < t_{exit}$:
        *   Compute $t_{exit\_child} = \min(t_{center}[axis\_isects[i]], t_{exit})$ [S5, unofficial].
        *   Check if the isovalue intersects the child's scalar range (if applicable) [S5, unofficial].
        *   If the node is a leaf (`child_offset == -1`), traverse the scalar leaf [S5, unofficial].
        *   If at depth $d_{max} - 2$, traverse the cap node [S5, unofficial].
        *   Otherwise, recursively or iteratively traverse the child node with updated bounds $[child\_tenter, child\_texit]$ [S5, unofficial].
        *   If $child\_texit \ge t_{exit}$, terminate traversal for this branch [S5, unofficial].
        *   Update $child\_tenter = child\_texit$ [S5, unofficial].
        *   Move to the next octant by inverting the bitmask (`axisbit`) along the traversed mid-plane axis: flip the corresponding bit in `child` and update `child_cell` coordinates [S3][S5, unofficial].

**Formulas:**
*   Ray parametric equation: $P(t) = B + tM$ [S1].
*   Mid-plane intersection: $t_{center}[I] = (center[I] - B[I]) / M[I]$ for $I \in \{X, Y, Z\}$ [S5, unofficial].
*   Entry point: $p_{enter} = B + M \cdot t_{enter}$ [S5, unofficial].
*   Child index: $child = (p_{enter}.x \ge center.x) \ll 2 \mid (p_{enter}.y \ge center.y) \ll 1 \mid (p_{enter}.z \ge center.z)$ [S5, unofficial].
*   Bitmask update: `axisbit = axis_table[axis_isects[i]]` [S5, unofficial].

**Parameters:**
*   $W$: Width of the 3D space covered by the octree, must be a power of 2. Origin is at $(0,0,0)$ [S1].
*   $d_{max}$: Maximum depth of the octree [S3].
*   `axis_table`: Array mapping sorted axis indices to bit positions `{4, 2, 1}` [S5, unofficial].

**Edge Cases and Pitfalls:**
*   Precision errors in $t$-value comparisons are avoided by using exact mid-plane sorting and binary arithmetic on integer coordinates [S3][S4].
*   Scalar leaves and cap nodes require special traversal routines, distinct from interior node traversal [S2].
*   Coherent techniques (SIMD, packets) are avoided for highly-variant scenes to prevent unnecessary work [S3][S4].
*   Boundary cases where $t$ values are equal require specific handling in the sorting step to determine correct traversal order [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(ray, node, depth, cell, t_enter, t_exit, isovalue):
    # ray: (orig: Vec3, dir: Vec3)
    # node: OctNode structure
    # depth: current tree depth
    # cell: Vec3i current octant coordinates
    # t_enter, t_exit: float traversal bounds
    # isovalue: float threshold for scalar check
    
    child_bit = 1 << (max_depth - depth - 1) # Assuming root is depth 0
    center = cell | (child_bit, child_bit, child_bit)
    
    # Compute mid-plane intersection distances
    t_center = [(center[i] - ray.orig[i]) / ray.dir[i] for i in range(3)]
    
    # Sort axes by t_center to get traversal order
    axis_isects = sorted(range(3), key=lambda i: t_center[i])
    
    child_tenter = t_enter
    axis_table = [4, 2, 1] # X, Y, Z bitmasks
    
    # Determine first child octant
    p_enter = ray.orig + ray.dir * t_enter
    tc = [1 if p_enter[i] >= center[i] else 0 for i in range(3)]
    child = (tc[0] << 2) | (tc[1] << 1) | tc[2]
    child_cell = cell | (tc[0] * child_bit, tc[1] * child_bit, tc[2] * child_bit)
    
    for i in range(3):
        axis = axis_isects[i]
        if t_center[axis] >= t_exit:
            break
            
        child_texit = min(t_center[axis], t_exit)
        
        # Check scalar range if applicable
        if node.child_offset == -1:
            # Scalar leaf traversal
            if isovalue >= node.child_mins[child] or isovalue <= node.child_maxs[child]:
                if traverse_scalar_leaf(ray, child_cell, child_tenter, child_texit, isovalue):
                    return True
        elif depth == max_depth - 2:
            # Cap node traversal
            if traverse_cap_node(ray, child_cell, child_tenter, child_texit, isovalue):
                return True
        else:
            # Interior node traversal
            if traverse_octree(ray, node.children[child], depth + 1, child_cell, child_tenter, child_texit, isovalue):
                return True
                
        if child_texit >= t_exit:
            return False
            
        child_tenter = child_texit
        
        # Move to next octant by flipping the bit for the traversed axis
        axisbit = axis_table[axis]
        if child & axisbit:
            child &= ~axisbit
            child_cell[axis] &= ~child_bit
        else:
            child |= axisbit
            child_cell[axis] |= child_bit
            
    return False
```
*Note: `traverse_scalar_leaf` and `traverse_cap_node` are specialized routines for leaf-level processing [S2][S5, unofficial]. The exact neighbor-finding logic of the original Gargantini algorithm is replaced by this mid-plane sorting and bitmask inversion in the variant [S3][S5, unofficial].*

## Subtopics

### [Scalar Leaf Traversal](1994-scalar-leaf-traversal.md)
Handles homogeneous scalar values by checking neighborhood for isosurface intersection, allowing early rejection. Choose when nodes contain uniform data.

### Cap Node Traversal
Handles nodes at depth `max_depth - 2` by computing forward-neighbor voxel values. Choose when traversing near the leaf level of sparse voxel octrees.

## Operating characteristics
*   **Time Complexity:** The traversal cost per node is dominated by the sorting of mid-plane intersections and bitmask updates. Traversing child octants is trivial after the initial sort [S3][S4].
*   **Memory Complexity:** Low, as it uses iterative child marching instead of a stack or recursive descent [S3].
*   **Precision:** Uses exact mid-plane sorting and binary arithmetic on integer coordinates to avoid floating-point errors in traversal order determination [S3][S4].
*   **Strengths:** Exact traversal order; no stack overhead; robust against precision errors; efficient for single-ray traversal [S3][S4].
*   **Limitations:** Complex implementation due to mid-plane sorting and boundary handling; not optimized for SIMD/packet traversal due to highly-variant scenes [S3][S4].
*   **When to use:** Single-ray tracing or primary ray traversal in sparse voxel octrees where precision and order are critical [S3].
*   **When not to use:** Highly coherent rendering with many secondary rays, or when SIMD optimization is required [S3].

## Background
The original algorithm was proposed by Gargantini and Atkinson for tracing rays through octrees using neighbor-finding routines and rational arithmetic to avoid precision errors [S1]. It was later adapted for sparse voxel octrees by Wald et al. (2006), who replaced neighbor-finding with fully sorting child octants by their intersection order with X, Y, and Z mid-planes, optimizing it to exploit binary arithmetic on integer coordinates [S3][S4]. This variant emerged as faster than Sung's and Samet's methods for their hashing scheme [S3][S4].

## Sources
[S1] Implementing ray tracing with octrees and neighbor finding, https://doi.org/10.1016/0097-8493(89)90006-x, fetched 2026-10-26
[S2] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S3] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S4] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://collections.lib.utah.edu/dl_files/1d/58/1d589a03a725c9d894a3866ad32f1386f0613f9d.pdf, fetched 2026-10-28
[S5] Interactive isosurface ray tracing of large octree volumes, https://www.researchgate.net/publication/310054812_Interactive_isosurface_ray_tracing_of_large_octree_volumes, fetched 2026-10-29 (unofficial)
[S6] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S7] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
