# Priority Queue MIP with Min/Max Grids

Also called: Front-to-Back MIP, Maximum Intensity Projection (MIP) with Priority Queue, Min/Max Grid MIP, Min/Max Multilevel Grid MIP, Parker et al. MIP, Priority Queue MIP

## Overview
Priority Queue MIP with Min/Max Grids is a ray-casting technique that efficiently finds the maximum voxel value along a ray by traversing a hierarchical min/max grid using a priority queue [S1]. It sets itself apart from standard ray casting by skipping empty or low-intensity regions early, and from sibling methods like [Fast Maximum Intensity Projection (MIP)](6635-fast-maximum-intensity-projection-mip.md) by using a strict priority-based traversal order rather than fixed step sizes or offset lookups [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset stored in a min/max multilevel grid (or similar hierarchical structure where each node stores the minimum and maximum values of its contained voxels) [S1].
*   **Output:** The maximum density value encountered along the ray, mapped to color intensity [S1].

**Data Structures:**
*   **Min/Max Grid:** A hierarchical tree structure where each node stores `min_val` and `max_val` for its bounding volume [S1].
*   **Priority Queue:** A max-heap storing nodes to be processed, ordered by their `max_val` [S1]. Each entry contains the node reference and its `max_val` [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Initialize the priority queue with the root node of the min/max grid and its `max_val` [S1]. Initialize the global maximum for the ray, `global_max`, to negative infinity [G].
2.  **Iteration Loop:** Iteratively extract the node `N` with the highest `max_val` from the priority queue [S1].
3.  **Termination Check:** If a leaf cell appears at the head of the priority queue, terminate the algorithm [S1].
4.  **Internal Node:** If `N` is not a leaf, insert all children of `N` into the priority queue with their respective `max_val` [S1].
5.  **Leaf Node Traversal (Macro-Cell Traversal):** If `N` is a leaf, perform a macro-cell traversal along the ray segment passing through the leaf's bounding box [S1]. At each pierced cell-face within the leaf, perform bi-linear interpolation assuming a linear function along the ray segment [S1]. This assumes no extremal value exists strictly within the cell interior [S1]. Track the maximum value encountered during this traversal, `local_max` [S1]. Store `local_max` back into the priority queue, replacing the leaf's entry [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def priority_queue_mip(root_node, ray_origin, ray_direction, cell_size):
    # Priority queue stores tuples: (max_val, node)
    # Max-heap behavior: highest max_val is popped first
    pq = []
    pq_push(pq, (root_node.max_val, root_node))
    
    global_max = float('-inf')
    
    while pq:
        # Peek at head for termination check
        if pq[0].node.is_leaf():
            global_max = pq[0].max_val
            break
            
        current_max, node = pq_pop(pq)
        
        if node.is_leaf():
            # Macro-cell traversal along ray segment through leaf bounds
            local_max = float('-inf')
            t_start, t_end = ray_intersect_box(ray_origin, ray_direction, node.bounds, cell_size)
            num_faces = count_cell_faces_along_ray(t_start, t_end)
            
            for i in range(num_faces):
                t = t_start + (t_end - t_start) * (i / max(1, num_faces - 1))
                pos = ray_at(ray_origin, ray_direction, t)
                val = bi_linear_interpolate(pos, node.data)
                if val > local_max:
                    local_max = val
            
            # Store maximum value encountered along ray segment back into PQ
            pq_push(pq, (local_max, node))
        else:
            # Internal node: insert children
            for child in node.children:
                pq_push(pq, (child.max_val, child))
                
    return global_max

# Helper functions (standard geometric/math operations)
def pq_push(heap, item):
    heap.append(item)
    # Standard max-heap bubble-up omitted for brevity
def pq_pop(heap):
    return heap.pop(0) if len(heap) > 1 else heap.pop()
def ray_intersect_box(origin, direction, bounds, cell_size):
    # Returns parametric t-range [t_start, t_end] where ray enters/exits bounding box
    # Standard slab method implementation [G]
    pass
def count_cell_faces_along_ray(t_start, t_end):
    # Returns number of grid cell boundaries crossed along ray segment [G]
    pass
def ray_at(origin, direction, t):
    return origin + direction * t
def bi_linear_interpolate(pos, data):
    # Samples volume data at pos using bi-linear interpolation along ray direction [G]
    pass
```

**Parameters:**
*   `cell_size`: Physical size of a single voxel/cell in the grid [G].
*   `sampling_rate`: Controls traversal granularity; not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Bi-linear interpolation assumes linearity within cells; significant non-linearity may cause the true maximum to be missed [S1].
*   **Boundaries:** Ray intersection with leaf bounding boxes must be handled correctly to avoid out-of-bounds access [G].
*   **Degenerate Input:** Empty volumes or volumes with uniform values should be handled efficiently via trivial termination [G].

## Subtopics

### Priority-based Cell Projection with Heuristic Upper Bounds
A variant that sorts cells by their maximum value ($C_{max}$) and renders them in descending order to reduce redundant evaluations [S4, unofficial]. It uses a heuristic upper bound estimation for the ray maximum within a cell: $\min(C_{max}, \max(\text{entry}, \text{exit}) + \text{deviation})$, where deviation is approximated as $\max(0, \max(v_i + v_j)/2 - c)$, with $v_i, v_j$ being data values at vertices at ends of space-diagonals and $c$ being the trilinearly interpolated value at the cell center [S4, unofficial]. This estimation is not a strict upper bound in all cases (~99% accuracy) but reduces expensive trilinear evaluations by ~60% [S4, unofficial]. Choose this when performance is critical and slight inaccuracies are acceptable [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the distribution of high-intensity values [S1]. In the best case (high-intensity structure near the front), it terminates early [S1]. In the worst case, it may traverse many nodes [S1]. Generally faster than brute-force ray casting for sparse or structured data [S1].
*   **Memory Complexity:** Requires storage for the min/max grid hierarchy and the priority queue [S1]. Not given in the sources.
*   **Measured Performance:** Parker et al. reported significant speedups over conventional ray-casting, especially for medical imaging data with thin structures [S1]. The heuristic variant [S4, unofficial] reduces interpolations to ~1.3% of brute-force levels for certain datasets.
*   **Strengths:** Efficiently skips low-intensity regions; suitable for real-time visualization of thin structures like blood vessels [S1].
*   **Limitations:** Performance degrades if high-intensity values are distributed throughout the volume or if the min/max grid is not well-constructed [S1]. The heuristic variant's non-strict upper bound may lead to incorrect results in rare cases [S4, unofficial].
*   **When to Use:** Ideal for medical imaging and visualization of high-contrast structures where the maximum intensity is the primary feature of interest [S1].

## Background
The method was proposed by Parker et al. in [PPL* 99] as an important technique for real-world medical imaging applications, particularly for visualizing thin structures like blood vessels or contrast-enhanced tissues [S1]. It leverages the min/max multilevel grid data structure to accelerate the search for the maximum intensity along rays [S1]. The approach has been discussed in interactive volume rendering surveys [S1][S2, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S3] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S4] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
