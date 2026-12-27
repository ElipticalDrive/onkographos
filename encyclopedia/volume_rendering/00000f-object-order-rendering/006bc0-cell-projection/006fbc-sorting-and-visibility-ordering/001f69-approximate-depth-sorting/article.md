# Approximate Depth Sorting

Also called: Depth Sorting for Blocks

## Overview
Approximate depth sorting is a method for ordering volume rendering cells (blocks) to reduce ray-segment list length and manipulation costs during scan conversion [S2, unofficial]. It differs from octree-based searches by using a simplified, view-dependent heuristic—sorting by the distance of cell centers of gravity to the camera—rather than computing exact geometric occlusion boundaries [S2, unofficial]. This approach is significantly less costly to compute but requires recalculation whenever the viewpoint changes [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of volume cells (blocks) $C = \{c_1, c_2, \dots, c_n\}$, where each cell $c_i$ has a defined center of gravity (centroid) $P_i = (x_i, y_i, z_i)$ and a camera position $V = (v_x, v_y, v_z)$ [S1].
*   **Output:** A sorted list of cell indices ordered by the computed depth metric [S1].

**Data Structures:**
*   Each cell $c_i$ stores its centroid coordinates $(x_i, y_i, z_i)$ [S1].
*   A list of tuples containing the computed depth metric and the cell index [G].

**Steps:**
1.  **Compute Approximate Depth:** Calculate the distance from each block’s center point to the camera using only their $xy$-components [S1].
    $$ d_i = \sqrt{(x_i - v_x)^2 + (y_i - v_y)^2} $$
    *Note: Using squared distance preserves the sort order while avoiding square roots [G].*
2.  **Sort:** Sort the cells by the calculated distance metric [S1].
3.  **Render:** Process the cells in the sorted order during scan conversion [S2, unofficial].

**Parameters:**
*   **Plane Assumption:** The method assumes scene segmentation occurs solely in the $xy$ plane, without division along the $z$-axis [S1].

**Edge Cases and Pitfalls:**
*   **Viewpoint Dependency:** The depth order of cells may change pixel-by-pixel due to perspective projection, so the sort must be recalculated when the viewpoint changes [S2, unofficial].
*   **Accuracy vs. Cost:** Perfect depth order is impossible to determine efficiently for all pixels [S2, unofficial]. This approximation does not cause any quality error in the final image [S2, unofficial].
*   **Degenerate Input:** If multiple cells have identical $xy$ distances, their relative order is undefined by this metric [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def approximate_depth_sort(cells, camera_position):
    """
    Sorts cells for depth-sorted scan conversion using approximate depth sorting.
    
    Args:
        cells: List of cell objects, each with attributes .x, .y, .z (centroid).
        camera_position: Tuple (vx, vy, vz).
        
    Returns:
        List of cell indices sorted by distance to camera in the xy-plane.
    """
    vx, vy, vz = camera_position
    
    # Step 1: Compute depth metric for each cell
    # Using only xy-components as per source [S1]
    depth_metrics = []
    for i, cell in enumerate(cells):
        dx = cell.x - vx
        dy = cell.y - vy
        # Squared distance in xy-plane preserves order without sqrt [G]
        dist_sq = dx * dx + dy * dy
        depth_metrics.append((dist_sq, i))
        
    # Step 2: Sort cells by the computed metric
    # Ascending order places nearest cells first for standard front-to-back compositing [G]
    depth_metrics.sort(key=lambda item: item[0])
    
    # Extract sorted indices
    sorted_indices = [item[1] for item in depth_metrics]
    
    return sorted_indices
```

## Subtopics

### Keyframe Ordering
A variant used in visibility-aware direct volume rendering where focus structures are sorted to explore volume data from outside to inside and front to back [S3]. If focus structures belong to different segmentation classes, they are sorted ascendingly by the minimum depth of their respective segments [S3]. Otherwise, they are sorted ascendingly by their own minimum depths (shortest distance to the viewplane) [S3].

### Scanline Conversion
An image-space technique that calculates the image pixel-by-pixel [S4, unofficial]. It sorts edge lines of surfaces into buckets based on the edge's $y$-coordinate, then sorts edges within each bucket by the $x$-coordinate [S4, unofficial]. Buckets are processed from bottom to top and left to right across the scene [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Sorting $N$ cells typically requires $O(N \log N)$ time [G].
*   **Memory Complexity:** Not given in the sources. Requires $O(N)$ space to store depth metrics and the sorted list [G].
*   **Performance:** Significantly simpler and less costly than octree-based searches because it avoids the computational cost of sorting and list manipulation required for near-perfect order [S2, unofficial].
*   **Strengths:** Low computational overhead, suitable for scenes where segmentation occurs solely in the $xy$ plane [S1].
*   **Limitations:** Order is not pixel-perfect and relies on the $xy$-plane assumption [S1]. Requires recalculation on viewpoint changes [S2, unofficial].
*   **When to Use:** When rendering speed is critical and scene segmentation is planar in $xy$ [S1].
*   **When Not to Use:** Not given in the sources.

## Background
The method was proposed in the context of parallel volume rendering with early ray termination to reduce ray-segment list length and manipulation costs [S2, unofficial]. It addresses the difficulty of determining a perfect depth order for cells, which may change pixel-by-pixel, by adopting a simpler, less costly sorting scheme based on the center of gravity [S2, unofficial]. The approach is justified in scenarios where scene segmentation occurs solely in the $xy$ plane [S1].

## Sources
[S1] City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web, https://doi.org/10.1007/978-3-031-72970-6_22, fetched 2026-10-26
[S2] PDF Cell-projection Parallel Volume Rendering With Early Ray Termination, http://www.tomitaken.org/project/papers/ReVolver/2004/VIIP.pdf, fetched 2026-10-27 (unofficial)
[S3] Visibility-Aware Direct Volume Rendering, https://doi.org/10.1007/s11390-011-9428-3, fetched 2026-10-26
[S4] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
