# Neighbor Finding

Also called: Octree Hashing (Neighbor-Finding)

## Overview
Neighbor finding locates the octree node containing a destination coordinate relative to a start coordinate by backtracing up the hierarchy to a common ancestor and performing point location [S1][S2, unofficial][S3, unofficial]. It differs from sibling methods like [Morton Key Vertex Neighbor Iteration](3318-morton-key-vertex-neighbor-iteration.md) by relying on explicit coordinate masking and a parent trace array rather than arithmetic on Morton keys [S3, unofficial].

## How it works
**Inputs:**
*   `start`: The 3D integer coordinates of the origin node [S1][S2, unofficial].
*   `dest`: The 3D integer coordinates of the desired neighbor [S1][S2, unofficial].
*   `depth`: The integer depth of the `start` node in the octree [S1][S2, unofficial].
*   `parent_trace[]`: An array storing node indices or pointers, allowing the tree to use 1-way pointers and minimizing memory footprint [S1][S2, unofficial].
*   `child_bit_depth[]`: An array where `child_bit_depth[up]` contains the bitmask for the child index at depth `up` [S1].

**Outputs:**
*   The index or pointer to the node containing `dest` [S1][S2, unofficial].

**Data Structures:**
*   `child_bit_depth[]`: Implementation-specific array of bitmasks for each octree level [S1].
*   `parent_trace[]`: Array of node indices indexed by depth, populated during ray traversal [S3, unofficial].

**Algorithm Steps:**
1.  Iterate from the current depth down to 0: `for up = depth down to 0` [S1][S2, unofficial].
2.  Retrieve the child bit mask for the current level: `child_bit = child_bit_depth[up]` [S1][S2, unofficial].
3.  Check if `start` and `dest` share the same bits at this depth level for all three dimensions [S1][S2, S3, unofficial]. This is done by masking both coordinates with the corresponding depth bit and performing integer equality [S3, unofficial].
    *   Condition: `(dest.x & child_bit) == (start.x & child_bit)` AND `(dest.y & child_bit) == (start.y & child_bit)` AND `(dest.z & child_bit) == (start.z & child_bit)` [S1][S2, unofficial].
4.  If the condition is true, a common parent is found at this level [S1][S3, unofficial]. Call `point_locate(dest, up, parent_trace[up])` to retrieve the leaf at `dest` starting from that parent [S1][S2, unofficial]. Return the result [S1][S2, unofficial].
5.  If the loop completes without returning, check the root level match by reusing the `child_bit` variable from the final loop iteration (`up=0`) [S1][S2, unofficial].
6.  If the root check passes, call `point_locate(dest, 0, 0)` to find the leaf at the root level [S1][S2, unofficial].
7.  If no match is found, return `0` [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neighbor_find(start: Vec3i, dest: Vec3i, depth: int, parent_trace: List[int], child_bit_depth: List[int]) -> int:
    """
    Finds the node containing dest starting from start by backtracing to a common ancestor.
    Assumes Vec3i is a 3D integer vector and Node is a standard octree node structure.
    """
    child_bit = 0  # Initialize to avoid undefined behavior in Python
    # Iterate from current depth down to 0
    for up in range(depth, -1, -1):
        child_bit = child_bit_depth[up]
        # Check if start and dest share the same bits at this depth
        if ((dest.x & child_bit) == (start.x & child_bit) and
            (dest.y & child_bit) == (start.y & child_bit) and
            (dest.z & child_bit) == (start.z & child_bit)):
            # Common parent found; perform point location from this parent
            return point_locate(dest, up, parent_trace[up])
            
    # Root node check: reuses child_bit from the final loop iteration (up=0) [S1][S2, unofficial]
    if ((dest.x & child_bit) == (start.x & child_bit) and
        (dest.y & child_bit) == (start.y & child_bit) and
        (dest.z & child_bit) == (start.z & child_bit)):
        return point_locate(dest, 0, 0)
        
    return 0

def point_locate(dest: Vec3i, start_depth: int, start_node: Node) -> int:
    """
    Standard downward traversal from start_node to find the leaf at dest [G].
    """
    node = start_node
    for d in range(start_depth, -1, -1):
        child_idx = ((dest.x >> d) & 1) << 2 | ((dest.y >> d) & 1) << 1 | ((dest.z >> d) & 1)
        if node.children[child_idx] is None:
            return 0
        node = node.children[child_idx]
    return node.index
```

**Parameters:**
*   `child_bit_depth`: Implementation-specific bitmask array [S1].

**Edge Cases and Pitfalls:**
*   **Parent Pointers:** Explicit parent pointers are omitted from node structures to minimize memory footprint [S3, unofficial]. Parent indices are provided by the ray traversal algorithm filling the `parent_trace[]` array [S3, unofficial].
*   **Root Handling:** The algorithm explicitly handles the case where the common ancestor is the root node [S1][S2, unofficial].
*   **Optimization:** Static polymorphism via templates can be used for X, Y, Z dimensions to reduce equality tests to one or two per iteration for neighbors along designated axes [S2, unofficial].

## Subtopics

### [Wyvill and Kunii's Ray Tracing / Neighbor Finding Algorithm](3876-wyvill-and-kunii-s-ray-tracing-neighbor-finding-algorithm.md)
A ray-tracing method for hierarchical spatial structures that determines the next intersected cell by calculating a point guaranteed to lie inside it, rather than computing a direction vector. It sets itself apart by locating the calculated point using a spatial search procedure similar to `FIND_3D_BLOCK`. Choose this variant when ray-tracing hierarchical structures and avoiding explicit direction vector calculations.

### [Octree Neighbor Finding without Parent Pointers](5593-octree-neighbor-finding-without-parent-pointers.md)
Locates a voxel at a coordinate direction relative to an origin node by traversing up to a common parent and using point location, but omits explicit parent pointers to minimize memory footprint. It distinguishes itself by relying on an `index trace[]` array populated during ray traversal and using bitwise AND masking with integer equality checks instead of Frisken and Perry’s exclusive OR with depth masks. Choose this variant when memory footprint is critical and parent pointers are unavailable.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the octree depth, $O(D)$, due to the single loop iterating from the start depth down to 0 [S1][S2, unofficial].
*   **Memory Complexity:** $O(D)$ for the `parent_trace` array, which is reused during traversal [S1][S2, S3, unofficial].
*   **Strengths:** Minimizes memory footprint by avoiding explicit parent pointers in node structures [S3, unofficial].
*   **Limitations:** Requires a valid `parent_trace` array populated by a prior traversal step [S3, unofficial].
*   **When to use:** Used during sparse octree ray traversal when a neighbor node is required [S1][S3, unofficial].

## Background
The method builds on earlier work by Frisken and Perry, who required foreknowledge of whether the neighbor is "left" or "right" on each X,Y,Z midplane [S3, unofficial]. This implementation omits that distinction, simplifying the logic by using coordinate masking and a parent trace array [S3, unofficial]. It is used during sparse octree ray traversal when a neighbor node is required [S1][S3, unofficial].

## Sources
[S1] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S2] Interactive isosurface ray tracing of large octree volumes, https://www.researchgate.net/publication/310054812_Interactive_isosurface_ray_tracing_of_large_octree_volumes, fetched 2026-10-29 (unofficial)
[S3] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
