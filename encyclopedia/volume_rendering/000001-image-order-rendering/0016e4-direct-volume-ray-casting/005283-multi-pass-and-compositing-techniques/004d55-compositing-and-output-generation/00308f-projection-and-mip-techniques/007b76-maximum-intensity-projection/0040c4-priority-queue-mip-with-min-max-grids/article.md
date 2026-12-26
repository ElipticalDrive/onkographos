# Priority Queue MIP with Min/Max Grids

Also called: Front-to-Back MIP, Maximum Intensity Projection (MIP) with Priority Queue, Min/Max Grid MIP, Min/Max Multilevel Grid MIP, Parker et al. MIP, Priority Queue MIP

## Overview
Priority Queue MIP with Min/Max Grids is a ray-casting technique that efficiently finds the maximum voxel value along a ray by traversing a hierarchical min/max grid using a priority queue [S1]. It sets itself apart from standard ray casting by skipping empty or low-intensity regions early, and from sibling methods like [Fast Maximum Intensity Projection (MIP)](6635-fast-maximum-intensity-projection-mip.md) by using a strict priority-based traversal order rather than fixed step sizes or offset lookups [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset stored in a min/max multilevel grid (or a similar hierarchical structure where each node stores the minimum and maximum values of its contained voxels) [S1].
*   **Output:** The maximum density value encountered along the ray, mapped to color intensity [S1].

**Data Structures:**
*   **Min/Max Grid:** A hierarchical tree structure where each node stores `min_val` and `max_val` for its bounding volume [S1].
*   **Priority Queue:** A max-heap storing nodes to be processed, ordered by their `max_val` [S1]. Each entry contains the node reference and its `max_val` [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize the priority queue with the root node of the min/max grid and its maximum value [S1].
2.  **Iteration:** Iteratively extract the node with the highest maximum value from the priority queue [S1].
3.  **Termination:** If a leaf cell appears at the head of the priority queue, terminate the algorithm [S1].
4.  **Internal Node:** If the extracted node is not a leaf, insert all its children into the priority queue with their respective maximum values [S1].
5.  **Leaf Node Traversal:** If the extracted node is a leaf, start a macro-cell traversal along the ray segment passing through the leaf's bounding box [S1]. At each pierced cell-face, perform bi-linear interpolation assuming a linear function along the ray, which implies no extremal value exists strictly within the cell [S1]. Track the maximum value encountered during this traversal [S1]. Store this maximum value back into the priority queue [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def priority_queue_mip(root_node, ray_origin, ray_direction, cell_size):
    # Priority queue stores tuples: (max_val, node)
    # Max-heap behavior: highest max_val is popped first
    pq = []
    pq_push(pq, (root_node.max_val, root_node))
    
    while pq:
        # Termination check: if leaf at head, return its max value
        if pq[0].node.is_leaf():
            return pq[0].max_val
            
        current_max, node = pq_pop(pq)
        
        if node.is_leaf():
            # Macro-cell traversal along ray segment through leaf bounds
            local_max = float('-inf')
            t_start, t_end = ray_intersect_box(ray_origin, ray_direction, node.bounds)
            if t_start is None:
                continue
                
            num_faces = max(1, int((t_end - t_start) / cell_size))
            
            for i in range(num_faces):
                t = t_start + (t_end - t_start) * (i / (num_faces - 1))
                pos = ray_origin + ray_direction * t
                val = bi_linear_interpolate(pos, node.data)
                if val > local_max:
                    local_max = val
            
            # Store maximum value encountered along ray segment back into PQ
            pq_push(pq, (local_max, node))
        else:
            # Internal node: insert children
            for child in node.children:
                pq_push(pq, (child.max_val, child))
                
    return float('-inf')

# Helper functions (standard geometric/math operations)
def pq_push(heap, item):
    heap.append(item)
    i = len(heap) - 1
    while i > 0:
        parent = (i - 1) // 2
        if heap[i][0] > heap[parent][0]:
            heap[i], heap[parent] = heap[parent], heap[i]
            i = parent
        else:
            break
def pq_pop(heap):
    if len(heap) == 1:
        return heap.pop()
    top = heap[0]
    heap[0] = heap.pop()
    i = 0
    while True:
        left = 2 * i + 1
        right = 2 * i + 2
        largest = i
        if left < len(heap) and heap[left][0] > heap[largest][0]:
            largest = left
        if right < len(heap) and heap[right][0] > heap[largest][0]:
            largest = right
        if largest != i:
            heap[i], heap[largest] = heap[largest], heap[i]
            i = largest
        else:
            break
    return top
def ray_intersect_box(origin, direction, bounds):
    # Standard slab method to find parametric t-range [t_min, t_max]
    t_min = -float('inf')
    t_max = float('inf')
    for axis in range(3):
        if direction[axis] == 0:
            if origin[axis] < bounds.min[axis] or origin[axis] > bounds.max[axis]:
                return None
        else:
            t1 = (bounds.min[axis] - origin[axis]) / direction[axis]
            t2 = (bounds.max[axis] - origin[axis]) / direction[axis]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return None
    return t_min, t_max
def bi_linear_interpolate(pos, data):
    # Samples volume data at pos using bi-linear interpolation along ray direction [G]
    return data.sample(pos)
```

**Parameters:**
*   `cell_size`: Physical size of a single voxel/cell in the grid [G].
*   `sampling_rate`: Controls traversal granularity; Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Bi-linear interpolation assumes linearity within cells; significant non-linearity may cause the true maximum to be missed [S1].
*   **Boundaries:** Ray intersection with leaf bounding boxes must be handled correctly to avoid out-of-bounds access [G].
*   **Degenerate Input:** Empty volumes or volumes with uniform values should be handled efficiently via trivial termination [G].

## Subtopics

### Priority-based Cell Projection with Heuristic Upper Bounds
A variant that sorts cells by their maximum value ($C_{max}$) and renders them in descending order to reduce redundant evaluations [S4, unofficial]. It uses a heuristic upper bound estimation for the ray maximum within a cell: $\min(C_{max}, \max(\text{entry}, \text{exit}) + \text{deviation})$, where deviation is approximated as $\max(0, \max(v_i + v_j)/2 - c)$, with $v_i, v_j$ being data values at vertices at ends of space-diagonals and $c$ being the trilinearly interpolated value at the cell center [S4, unofficial]. This estimation is not a strict upper bound in all cases (~99% accuracy) but reduces expensive trilinear evaluations by ~60% [S4, unofficial]. Choose this when performance is critical and slight inaccuracies are acceptable [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Requires storage for the min/max grid hierarchy and the priority queue [S1].
*   **Measured Performance:** Parker et al. reported significant speedups over conventional ray-casting, especially for medical imaging data with thin structures [S1].
*   **Strengths:** Efficiently skips low-intensity regions; suitable for real-time visualization of thin structures like blood vessels [S1].
*   **Limitations:** Performance degrades if high-intensity values are distributed throughout the volume or if the min/max grid is not well-constructed [S1].
*   **When to Use:** Not given in the sources.

## Background
The method was proposed by Parker et al. in [PPL* 99] as an important technique for real-world medical imaging applications, particularly for visualizing thin structures like blood vessels or contrast-enhanced tissues [S1]. It leverages the min/max multilevel grid data structure to accelerate the search for the maximum intensity along rays [S1]. The approach has been discussed in interactive volume rendering surveys [S1][S2, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S3] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S4] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
