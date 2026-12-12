# Connected Component Labeling for Voxel Filtering

Also called: CCL Voxel Filtering, Large Component Filtering, Max Connected Component Extraction

## Overview
Connected Component Labeling (CCL) for Voxel Filtering identifies spatially connected subsets of voxels in a 3D grid and removes components smaller than a specified threshold, effectively despeckling segmentation noise or isolating the largest object of interest [S1, unofficial][S2, unofficial]. Unlike simple bit-packing for ID generation which assigns arbitrary identifiers, this method explicitly links adjacent voxels to form maximal connected clusters, allowing for size-based retention or rejection [S1, unofficial]. It serves as a post-processing step on boolean voxel grids to clean up artifacts before downstream operations like meshing or ray casting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D boolean voxel grid `voxels` of shape `[D, H, W]` (Depth, Height, Width), where `True` indicates an occupied voxel [S2, unofficial].
*   **Parameters:**
    *   `min_size`: Integer. The minimum number of voxels a connected component must have to be kept [S1, unofficial]. Components with fewer than `min_size` voxels are removed; components of exactly `min_size` are kept [S1, unofficial]. Source [S2, unofficial] uses a fixed threshold of 10 for this parameter.
    *   `distance`: Integer. The neighborhood radius for connectivity checks (default 3) [S2, unofficial]. Two voxels are considered connected if their squared Euclidean distance is $\le distance^2$ [S2, unofficial].
    *   `connectivity`: Integer. The neighborhood connectivity for component analysis [S1, unofficial]. Options are 6 (face-sharing) or 26 (face, edge, and corner sharing) [S1, unofficial]. Source [S2, unofficial] approximates connectivity using a spherical distance check within a cubic search range.
*   **Output:** A boolean voxel grid of the same shape as input, where only voxels belonging to components with size $\ge min\_size$ are `True` [S1, unofficial][S2, unofficial].

**Data Structures:**
*   `voxels_copy`: A boolean grid of shape `[D, H, W]`, initialized as a copy of `voxels` [S2, unofficial]. Used to track visited voxels and remaining unprocessed voxels [S2, unofficial].
*   `component`: A boolean grid of shape `[D, H, W]`, initialized to all `False` [S2, unofficial]. Used to store the current connected component being explored [S2, unofficial].
*   `stack`: A list of coordinate tuples `[x, y, z]` [S2, unofficial]. Used for depth-first search (DFS) or breadth-first search (BFS) expansion [S2, unofficial].
*   `component_list`: A list of `component` grids (or boolean masks) representing all identified connected components [S2, unofficial].

**Algorithm Steps:**

1.  **Validation:** Assert that `distance > 0` [S2, unofficial].
2.  **Initialization:** Create `voxels_copy` as a deep copy of the input `voxels` [S2, unofficial]. Initialize `component_list` as an empty list [S2, unofficial].
3.  **Iteration:** Iterate through every voxel index `(startx, starty, startz)` in the grid dimensions `[0, D)`, `[0, H)`, `[0, W)` [S2, unofficial].
4.  **Skip Visited/Empty:** If `voxels_copy[startx, starty, startz]` is `False`, continue to the next voxel (it is either empty or already visited) [S2, unofficial].
5.  **Component Start:**
    *   Initialize `component` grid to all `False` [S2, unofficial].
    *   Initialize `stack` with `[startx, starty, startz]` [S2, unofficial].
    *   Mark `component[startx, starty, startz] = True` [S2, unofficial].
    *   Mark `voxels_copy[startx, starty, startz] = False` to mark as visited [S2, unofficial].
6.  **Expansion (Flood Fill):** While `stack` is not empty:
    *   Pop `(x, y, z)` from `stack` [S2, unofficial].
    *   Iterate through neighbors `(i, j, k)` in the cubic range `[x-distance, x+distance+1]`, `[y-distance, y+distance+1]`, `[z-distance, z+distance+1]` [S2, unofficial].
    *   **Distance Check:** Calculate squared Euclidean distance $d^2 = (i-x)^2 + (j-y)^2 + (k-z)^2$ [S2, unofficial]. If $d^2 > distance^2$, skip this neighbor [S2, unofficial].
    *   **Boundary & Occupancy Check:** Check if `(i, j, k)` is within grid bounds and `voxels_copy[i, j, k]` is `True` (occupied and unvisited) [S2, unofficial].
    *   **Marking:** If valid:
        *   Set `component[i, j, k] = True` [S2, unofficial].
        *   Set `voxels_copy[i, j, k] = False` [S2, unofficial].
        *   Push `(i, j, k)` to `stack` [S2, unofficial].
7.  **Store Component:** After the stack is empty, append `component` to `component_list` [S2, unofficial].
8.  **Filtering:**
    *   *Method A (Source [S2, unofficial]):* Initialize `max_component` as a zeroed boolean grid. Iterate through each `component` in `component_list` [S2, unofficial]. If the sum of `True` values in `component` is greater than 10 (or `min_component_size`), perform a logical OR with `max_component` [S2, unofficial].
    *   *Method B (Source [S1, unofficial]):* Compute connected components and labels using a library function (e.g., `connected_components`). Calculate component sizes using `np.bincount(labels, minlength=n_comp)` [S1, unofficial]. Filter the input voxels by keeping only those where `sizes[labels] >= min_size` [S1, unofficial].
9.  **Edge Case:** If no connected components are found (e.g., input is all `False`), return an empty array or the original empty grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def connected_component_filter(voxels: np.ndarray, min_size: int, distance: int = 3) -> np.ndarray:
    """
    Filters a 3D boolean voxel grid by removing connected components smaller than min_size.
    Uses spherical connectivity within a cubic search range as per [S2, unofficial].
    """
    if not np.any(voxels):
        return np.zeros_like(voxels)

    # 1. Copy input to track visited status
    voxels_copy = np.copy(voxels)
    component_list = []
    
    D, H, W = voxels.shape
    dist_sq = distance * distance

    # 2. Iterate over all voxels to find unvisited occupied ones
    for startx in range(D):
        for starty in range(H):
            for startz in range(W):
                if not voxels_copy[startx, starty, startz]:
                    continue
                
                # 3. Start new component
                component = np.zeros_like(voxels, dtype=bool)
                stack = [[startx, starty, startz]]
                component[startx, starty, startz] = True
                voxels_copy[startx, starty, startz] = False
                
                # 4. Flood fill
                while stack:
                    x, y, z = stack.pop()
                    
                    # Define search range based on distance
                    x_min = max(0, x - distance)
                    x_max = min(D, x + distance + 1)
                    y_min = max(0, y - distance)
                    y_max = min(H, y + distance + 1)
                    z_min = max(0, z - distance)
                    z_max = min(W, z + distance + 1)
                    
                    for i in range(x_min, x_max):
                        for j in range(y_min, y_max):
                            for k in range(z_min, z_max):
                                # Squared Euclidean distance check
                                if (i - x)**2 + (j - y)**2 + (k - z)**2 > dist_sq:
                                    continue
                                
                                # Check if occupied and unvisited
                                if voxels_copy[i, j, k]:
                                    component[i, j, k] = True
                                    voxels_copy[i, j, k] = False
                                    stack.append([i, j, k])
                
                component_list.append(component)

    # 5. Filter components by size
    result = np.zeros_like(voxels, dtype=bool)
    for comp in component_list:
        if np.sum(comp) >= min_size:
            result = np.logical_or(result, comp)
            
    return result
```

## Subtopics

### [Connected Component Labeling](20133-connected-component-labeling.md)
Identifies and labels spatially connected subsets of voxels in a 3D grid, where connectivity is defined by shared faces (6-connectivity) or faces, edges, and corners (26-connectivity). It solves the problem of grouping unconnected segmentation artifacts or noise into distinct objects (VOIs) for further processing. Unlike simple bit-packing for ID generation, which assigns arbitrary identifiers, CCL explicitly links adjacent voxels to form maximal connected clusters.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R^3)$ in the worst case, where $N$ is the number of occupied voxels and $R$ is the `distance` radius [G]. Each voxel is visited once, but for each voxel, a cubic neighborhood of size $(2R+1)^3$ is checked [S2, unofficial]. Using standard 6/26 connectivity (as in [S1, unofficial]), the complexity is $O(N)$ with a small constant factor for neighbor lookups [G].
*   **Memory Complexity:** $O(N)$ for storing `voxels_copy`, `component`, and `stack` [S2, unofficial]. If storing all components in `component_list`, memory usage scales with the number of components and their sizes [S2, unofficial].
*   **Performance:** Source [S1, unofficial] reports that for a 5.56M-voxel dataset, optimized CCL implementations (e.g., using `dijkstra3d-sparse`) can achieve significant speedups (0.93 s vs 9.4 s for naive numpy) [S1, unofficial].
*   **Strengths:** Effective at removing small noise artifacts and isolating dominant structures [S1, unofficial][S2, unofficial]. Simple to implement [S2, unofficial].
*   **Limitations:** The spherical distance check in [S2, unofficial] is computationally expensive due to the cubic search range. Standard 6/26 connectivity is faster but may not capture diagonal connections if `distance` > 1 is intended [S1, unofficial][S2, unofficial].
*   **When to Use:** When despeckling segmentation results before meshing or when isolating the largest object in a noisy voxel grid [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When real-time performance is critical and the grid is very large with many small components, as the cubic search range can be prohibitive [S2, unofficial].

## Background
Connected Component Labeling is a fundamental image processing technique adapted for 3D voxel grids [G]. In the context of volume rendering and voxel operations, it is used to clean up data produced by voxelization or segmentation pipelines [G]. Source [S1, unofficial] highlights its use in `sparsecubes` for filtering noise before tube profile extraction and meshing. Source [S2, unofficial] demonstrates its application in evaluating occupancy predictions for autonomous driving scenarios, where large components are retained to match ground truth objects.

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S2] ZZY816/VoxelSplat, https://github.com/ZZY816/VoxelSplat, fetched 2026-10-27 (unofficial)
