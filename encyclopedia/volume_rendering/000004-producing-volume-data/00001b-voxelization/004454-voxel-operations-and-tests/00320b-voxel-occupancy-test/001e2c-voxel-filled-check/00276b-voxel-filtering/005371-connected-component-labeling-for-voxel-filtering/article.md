# Connected Component Labeling for Voxel Filtering

Also called: CCL Voxel Filtering, Large Component Filtering, Max Connected Component Extraction

## Overview
Connected Component Labeling for Voxel Filtering identifies spatially connected subsets of voxels in a 3D grid and removes components smaller than a specified size threshold, effectively despeckling segmentation noise or isolating the largest object [S1, S2, unofficial]. It differs from simple occupancy tests by enforcing spatial continuity constraints, making it suitable for linking adjacent voxels into coherent volumes (VOIs) before downstream processing like meshing [S1, unofficial]. Unlike [Sample Uniform and Occupied Cells](4651-sample-uniform-and-occupied-cells.md) which samples density, or [Volume Subset Extraction](5602-volume-subset-extraction.md) which extracts arbitrary subsets, this method specifically targets topological integrity by filtering based on component magnitude [S1, S2, unofficial].

## How it works
**Inputs:**
- `voxels`: A 3D boolean grid of shape `[D, H, W]` representing occupied voxels [S2, unofficial].
- `min_size`: An integer specifying the minimum number of voxels a connected component must have to be retained. Components with fewer voxels are removed; components of exactly `min_size` are kept [S1, unofficial].
- `connectivity`: An integer specifying the neighborhood connectivity for component analysis. Options are 6 (face-adjacent) or 26 (face/edge/corner-adjacent) [S1, unofficial].
- `distance`: An integer neighborhood radius for connectivity checks, used in spherical connectivity variants. Default is 3 [S2, unofficial].

**Outputs:**
- `filtered_voxels`: A boolean grid of the same shape as `voxels`, where voxels belonging to connected components with size `< min_size` are set to `False` [S1, S2, unofficial].

**Data Structures:**
- `voxels_copy`: A mutable copy of the input `voxels` grid used to track visited status during flood-fill [S2, unofficial].
- `component`: A temporary boolean grid of shape `[D, H, W]` used to accumulate the current connected component during traversal [S2, unofficial].
- `stack`: A list of `[x, y, z]` coordinates used for depth-first search (DFS) or breadth-first search (BFS) expansion [S2, unofficial].
- `labels`: An integer array of shape `[D, H, W]` storing the component ID for each voxel [S1, unofficial].
- `sizes`: An integer array where `sizes[i]` holds the count of voxels in component `i` [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization**:
    -   Assert `distance > 0` if using spherical connectivity [S2, unofficial].
    -   Create `voxels_copy` as a deep copy of `voxels` [S2, unofficial].
    -   Initialize `labels` array with zeros [S1, unofficial].
    -   Initialize `component_id` counter to 1 [S1, S2, unofficial].

2.  **Component Identification**:
    -   Iterate over all grid positions `(startx, starty, startz)` in the volume [S2, unofficial].
    -   If `voxels_copy[startx, starty, startz]` is `False`, continue to the next voxel (already visited or empty) [S2, unofficial].
    -   Initialize `component` grid to all `False` [S2, unofficial].
    -   Initialize `stack` with `[startx, starty, startz]` [S2, unofficial].
    -   Mark `voxels_copy[startx, starty, startz]` as `False` (visited) and `component[startx, starty, startz]` as `True` [S2, unofficial].
    -   While `stack` is not empty:
        -   Pop `(x, y, z)` from `stack` [S2, unofficial].
        -   Determine neighbors based on `connectivity` or `distance`:
            -   **Standard Connectivity (6/26)**: Iterate through immediate neighbors defined by the connectivity kernel [S1, unofficial].
            -   **Spherical Connectivity**: Iterate through a cubic range `[x-distance, x+distance+1]` for all axes. For each neighbor `(i, j, k)`, calculate squared Euclidean distance: $d^2 = (i-x)^2 + (j-y)^2 + (k-z)^2$. If $d^2 > distance^2$, skip the neighbor [S2, unofficial].
        -   For each valid neighbor `(i, j, k)`:
            -   Check if `(i, j, k)` is within bounds [S2, unofficial].
            -   Check if `voxels_copy[i, j, k]` is `True` (occupied and unvisited) [S2, unofficial].
            -   If valid:
                -   Mark `voxels_copy[i, j, k]` as `False` (visited) [S2, unofficial].
                -   Mark `component[i, j, k]` as `True` [S2, unofficial].
                -   Push `(i, j, k)` to `stack` [S2, unofficial].
    -   After the stack is empty, the `component` grid contains all voxels in the current connected component [S2, unofficial].
    -   Assign the current `component_id` to all voxels in `component` within the `labels` array [S1, S2, unofficial].
    -   Increment `component_id` [S1, S2, unofficial].

3.  **Size Calculation**:
    -   Count the occurrences of each label in `labels` using `np.bincount(labels, minlength=component_id)` to produce `sizes` [S1, unofficial].
    -   Note: If `n_comp == 0` (no components found), return an empty array of the input dtype [S1, unofficial].

4.  **Filtering**:
    -   Create a boolean mask where `sizes[labels] >= min_size` [S1, unofficial].
    -   Apply the mask to the original `voxels` grid to produce `filtered_voxels` [S1, unofficial].
    -   (Alternative Variant): If retaining only the largest component, initialize `max_component` as a zeroed boolean grid. Iterate through `component_list`, and if the sum of `True` values in a component is greater than a threshold (e.g., 10), OR it into `max_component` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def connected_component_labeling_filter(voxels: np.ndarray, min_size: int, connectivity: int = 6, distance: int = 3) -> np.ndarray:
    """
    Filters a 3D boolean voxel grid by removing connected components smaller than min_size.
    
    Args:
        voxels: 3D boolean array [D, H, W].
        min_size: Minimum number of voxels to keep a component.
        connectivity: 6 or 26 for standard connectivity. Use 0 for spherical mode.
        distance: Neighborhood radius for spherical connectivity.
        
    Returns:
        Filtered boolean array.
    """
    if not np.any(voxels):
        return np.zeros_like(voxels)

    # Copy for visited tracking
    voxels_copy = voxels.copy()
    D, H, W = voxels.shape
    
    # Initialize labels array
    labels = np.zeros((D, H, W), dtype=np.int32)
    component_id = 1
    
    # Define neighbor offsets based on connectivity
    if connectivity == 6:
        offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    elif connectivity == 26:
        offsets = [(dx, dy, dz) for dx in (-1,0,1) for dy in (-1,0,1) for dz in (-1,0,1) if not (dx == 0 and dy == 0 and dz == 0)]
    else:
        raise ValueError("Connectivity must be 6 or 26")

    for startx in range(D):
        for starty in range(H):
            for startz in range(W):
                if not voxels_copy[startx, starty, startz]:
                    continue
                
                # Start new component
                component_mask = np.zeros((D, H, W), dtype=bool)
                stack = [(startx, starty, startz)]
                voxels_copy[startx, starty, startz] = False
                component_mask[startx, starty, startz] = True
                
                while stack:
                    x, y, z = stack.pop()
                    
                    if connectivity == 0:
                        # Spherical connectivity search
                        x_min, x_max = max(0, x - distance), min(D, x + distance + 1)
                        y_min, y_max = max(0, y - distance), min(H, y + distance + 1)
                        z_min, z_max = max(0, z - distance), min(W, z + distance + 1)
                        
                        for i in range(x_min, x_max):
                            for j in range(y_min, y_max):
                                for k in range(z_min, z_max):
                                    if i == x and j == y and k == z:
                                        continue
                                    dist_sq = (i-x)**2 + (j-y)**2 + (k-z)**2
                                    if dist_sq > distance * distance:
                                        continue
                                    if voxels_copy[i, j, k]:
                                        voxels_copy[i, j, k] = False
                                        component_mask[i, j, k] = True
                                        stack.append((i, j, k))
                    else:
                        # Standard connectivity search
                        for dx, dy, dz in offsets:
                            ni, nj, nk = x + dx, y + dy, z + dz
                            if 0 <= ni < D and 0 <= nj < H and 0 <= nk < W:
                                if voxels_copy[ni, nj, nk]:
                                    voxels_copy[ni, nj, nk] = False
                                    component_mask[ni, nj, nk] = True
                                    stack.append((ni, nj, nk))
                
                # Assign label to current component
                comp_indices = np.argwhere(component_mask)
                if len(comp_indices) > 0:
                    labels[comp_indices[:, 0], comp_indices[:, 1], comp_indices[:, 2]] = component_id
                    component_id += 1

    # Calculate sizes
    sizes = np.bincount(labels.ravel(), minlength=component_id)
    
    # Filter: keep components with size >= min_size
    valid_labels = np.where(sizes[1:] >= min_size)[0] + 1
    
    if len(valid_labels) == 0:
        return np.zeros_like(voxels)
        
    filtered_voxels = np.isin(labels, valid_labels)
    return filtered_voxels
```

**Edge Cases and Pitfalls:**
- The algorithm modifies `voxels_copy` in-place to prevent re-processing, relying on `voxels_copy` being `False` for visited nodes [S2, unofficial].
- If no connected components are found (`n_comp == 0`), return an empty array of the input dtype [S1, unofficial].
- Precision and boundary checks must be enforced when iterating neighbor ranges to avoid out-of-bounds memory access [S2, unofficial].

## Subtopics

### [Connected Component Labeling](20133-connected-component-labeling.md)
Identifies and labels all spatially connected subsets in a 3D grid. It is suitable for linking adjacent voxels spatially, though noted as potentially overkill for simple ID generation compared to bit-packing. It aggregates unconnected components resulting from segmentation into merged objects (VOIs) based on spatial connectivity.

## Operating characteristics
- **Time Complexity**: $O(N \cdot R^3)$ for spherical connectivity where $N$ is the number of occupied voxels and $R$ is the distance radius, or $O(N)$ for standard 6/26 connectivity, where each voxel is visited once [G]. The neighbor iteration dominates in spherical mode [G].
- **Memory Complexity**: $O(N)$ for storing `labels`, `voxels_copy`, and `component` masks [G]. The `component` mask is temporary and can be reused or allocated per component [G].
- **Measured Performance**: Specific timings for CCL are not provided in the sources, but related voxel operations (like ray exits) on 5.56M-voxel datasets show significant speedups with optimized backends (0.93s vs 3.5s for numpy) [S1, unofficial].
- **Strengths**: Effective for removing small noise artifacts (speckles) and isolating dominant structures. Configurable connectivity allows for flexibility in defining "adjacency" [S1, S2, unofficial].
- **Limitations**: Can be memory-intensive for large volumes due to the need for label and copy arrays. Spherical connectivity is computationally expensive due to the cubic search range [S2, unofficial].
- **When to Use**: When segmentation results contain significant noise or isolated artifacts that need to be removed before meshing or further analysis [S1, unofficial]. When the largest object needs to be extracted [S2, unofficial].
- **When Not to Use**: When simple occupancy is sufficient, or when bit-packing is preferred for ID generation [S1, unofficial].

## Background
Connected Component Labeling is adapted for 3D voxel grids to clean up voxel data produced by segmentation or meshing pipelines. The method is implemented in libraries such as `sparsecubes` [S1, unofficial] and `VoxelSplat` [S2, unofficial]. The spherical connectivity variant is particularly noted in recent voxel-based neural rendering pipelines for handling non-adjacent but spatially proximate voxels [S2, unofficial].

## Sources
[S1] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S2] ZZY816/VoxelSplat, https://github.com/ZZY816/VoxelSplat, fetched 2026-10-27 (unofficial)
