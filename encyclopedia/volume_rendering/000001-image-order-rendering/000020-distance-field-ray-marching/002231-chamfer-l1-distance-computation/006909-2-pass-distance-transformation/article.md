# 2-Pass Distance Transformation

Also called: Borgefors 2-pass Distance Transformation, Borgefors distance transform, DT-based Wall Thickness, DT-based reasoning, Quantitative Wall Thickness Evaluation

## Overview
The 2-Pass Distance Transformation computes the shortest distance from every voxel in a volume to the nearest object boundary, enabling quantitative wall thickness evaluation in manufacturing contexts such as die casting [S1, unofficial]. It distinguishes itself from standard distance transforms by simultaneously processing both the part and the die within a single voxel volume, using bit-level tagging to distinguish ownership [S1, unofficial]. Unlike [Sphere Assisted Raymarching](4497-sphere-assisted-raymarching.md) which uses geometric primitives for acceleration, or [STEVE 4D Normal Vector Computation](16340-steve-4d-normal-vector-computation.md) which focuses on normal estimation, this method relies on discrete grid propagation to derive scalar field values for thickness analysis [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid representing the part and the die, along with a chamfer metric mask [S1, unofficial].
*   **Output:** A distance field where each voxel contains the shortest distance to the boundary between the part and the die [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array of integers representing the spatial domain [S1, unofficial].
*   **Voxel Value Layout:** The least significant bit (LSB) indicates ownership: odd values for part voxels, even values for die voxels [S1, unofficial]. The remaining bits store the distance value [S1, unofficial]. Memory usage is typically 2-3 bytes per voxel [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Identify all boundary voxels during the scan-conversion of the CAD model into voxels [S1, unofficial]. Assign a value of 0 to all boundary voxels [S1, unofficial]. Initialize all non-boundary voxels to the largest possible distance value representable in the voxel type (e.g., 255 for 8-bit) [S1, unofficial]. Set the LSB of each voxel to indicate its material (part or die) [S1, unofficial].
2.  **Forward Pass:** Traverse the volume in a specific order (e.g., $x, y, z$ increasing) [S1, unofficial]. For each voxel, compare its current value with the values of its neighbors defined by the forward mask [S1, unofficial]. The constants on the mask are added to the values of the voxels it covers, and the minimum value is assigned to the voxel [S1, unofficial].
3.  **Backward Pass:** Traverse the volume in the reverse order (e.g., $x, y, z$ decreasing) [S1, unofficial]. For each voxel, compare its current value with the values of its neighbors defined by the backward mask [S1, unofficial]. The constants on the mask are added to the values of the voxels it covers, and the minimum value is assigned to the voxel [S1, unofficial].
4.  **Result Extraction:** The distance value for a voxel is derived from the propagated values [S1, unofficial]. The wall thickness is approximated as twice the maximum distance value found in the part voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_distance_transform(material_grid, shape, forward_mask, backward_mask):
    """
    Computes the 2-pass distance transform for a part/die volume.
    material_grid: 3D array where 1 indicates part material, 0 indicates die material.
    shape: Tuple (D, H, W) dimensions of the volume.
    forward_mask: List of (dz, dy, dx, weight) tuples for positive directions.
    backward_mask: List of (dz, dy, dx, weight) tuples for negative directions.
    Returns: distance_volume: 3D array with distance values.
    """
    D, H, W = shape
    MAX_DIST = 2**31 - 1
    
    # Step 1: Initialization
    # Identify boundary voxels (voxels adjacent to a different material or empty space)
    boundary_grid = [[[False]*W for _ in range(H)] for _ in range(D)]
    for d in range(D):
        for h in range(H):
            for w in range(W):
                is_boundary = False
                for dz, dy, dx, _ in forward_mask + backward_mask:
                    nd, nh, nw = d + dz, h + dy, w + dx
                    if 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:
                        if material_grid[d][h][w] != material_grid[nd][nh][nw]:
                            is_boundary = True
                            break
                boundary_grid[d][h][w] = is_boundary

    # Initialize combined volume: (distance << 1) | ownership_bit
    combined_volume = [[[0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for d in range(D):
        for h in range(H):
            for w in range(W):
                dist = 0 if boundary_grid[d][h][w] else MAX_DIST
                ownership_bit = material_grid[d][h][w] # 1 for part, 0 for die
                combined_volume[d][h][w] = (dist << 1) | ownership_bit

    # Step 2: Forward Pass
    for d in range(D):
        for h in range(H):
            for w in range(W):
                current_val = combined_volume[d][h][w]
                current_dist = current_val >> 1
                current_own = current_val & 1
                
                for dz, dy, dx, weight in forward_mask:
                    nd, nh, nw = d + dz, h + dy, w + dx
                    if 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:
                        neighbor_val = combined_volume[nd][nh][nw]
                        neighbor_dist = neighbor_val >> 1
                        new_dist = min(current_dist, neighbor_dist + weight)
                        combined_volume[d][h][w] = (new_dist << 1) | current_own

    # Step 3: Backward Pass
    for d in range(D - 1, -1, -1):
        for h in range(H - 1, -1, -1):
            for w in range(W - 1, -1, -1):
                current_val = combined_volume[d][h][w]
                current_dist = current_val >> 1
                current_own = current_val & 1
                
                for dz, dy, dx, weight in backward_mask:
                    nd, nh, nw = d + dz, h + dy, w + dx
                    if 0 <= nd < D and 0 <= nh < H and 0 <= nw < W:
                        neighbor_val = combined_volume[nd][nh][nw]
                        neighbor_dist = neighbor_val >> 1
                        new_dist = min(current_dist, neighbor_dist + weight)
                        combined_volume[d][h][w] = (new_dist << 1) | current_own

    # Step 4: Result Extraction
    distance_volume = [[[0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for d in range(D):
        for h in range(H):
            for w in range(W):
                distance_volume[d][h][w] = combined_volume[d][h][w] >> 1
                
    return distance_volume
```

**Parameters:**
*   **Metric:** A 3x3x3 integer-based chamfer metric is recommended to better approximate Euclidean distance than city-block or chess-board metrics [S1, unofficial].
*   **Initial Value (Non-boundary):** Largest possible distance value (e.g., 255 for 8-bit) [S1, unofficial].
*   **Initial Value (Boundary):** 0 [S1, unofficial].
*   **Memory:** 2-3 bytes per voxel [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Resolution Error Type 1:** The distance is computed only at voxel grid points [S1, unofficial]. The actual maximum inscribed sphere may not be centered at a voxel, so the local maximum in DT may not represent the true radius (half wall thickness) [S1, unofficial].
*   **Resolution Error Type 2:** Voxelization approximates the boundary [S1, unofficial]. The error from binary voxel approximation can be up to $\sqrt{3}/2$ times voxel size [S1, unofficial].
*   **Total Error Bounds:** Actual wall thickness can be up to $\sqrt{3}$ times voxel size larger than DT-based thickness, or up to $\sqrt{3}/2$ times voxel size smaller [S1, unofficial].
*   **Thin Region Detection:** Applying heavy-mass extraction to thin regions incorrectly selects all boundary voxels as thin [S1, unofficial]. This is solved by restricting thin-region detection to medial surface voxels with small inscribed sphere radii [S1, unofficial].
*   **Memory Efficiency:** For elongated objects, use non-cubic volumes to avoid empty voxels [S1, unofficial]. Use coarse resolution as a filter for regions of interest, then apply fine resolution locally [S1, unofficial].

## Subtopics

### Threshold-Based Animation for Defect Visualization
A visualization technique using animation of thresholded distance transforms to identify heavy mass (thick) and thin sections in die casting parts [S1, unofficial]. It highlights regions in red based on a threshold; as the threshold varies, red regions appear to shrink or erode, indicating thick sections [S1, unofficial]. Breaks in the red core pattern indicate non-uniformity in wall thickness [S1, unofficial]. Places where red regions vanish and turn completely gray are thin regions [S1, unofficial]. If 3-D thinning analysis is performed, skeletal voxels (thin sections) stand out explicitly with a green color once the shrinking core reaches the medial surface [S1, unofficial]. The threshold value is dynamically adjusted based on the average distance value of all voxels in the part or the average DT of skeletal points only [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as it requires two full traversals of the volume [S1, unofficial].
*   **Memory Complexity:** $O(N)$, requiring 2-3 bytes per voxel [S1, unofficial]. For a $300^3$ volume, memory demand is at least 54 M-Bytes [S1, unofficial].
*   **Strengths:** Efficient for quantitative wall thickness evaluation; handles both part and die in a single pass; allows for dynamic thresholding and animation for defect visualization [S1, unofficial].
*   **Limitations:** Accuracy is limited by voxel resolution; errors can be up to $\sqrt{3}$ times voxel size [S1, unofficial]; not suitable for arbitrarily high precision without adaptive refinement [S1, unofficial].
*   **When to Use:** When quantitative wall thickness analysis is needed for die casting parts and computational efficiency is prioritized over sub-voxel accuracy [S1, unofficial].
*   **When Not to Use:** When sub-voxel precision is required without adaptive refinement, or for objects with complex geometries where voxelization errors are unacceptable [S1, unofficial].

## Background
The method is based on the Borgefors 2-pass distance transformation algorithm, extended to handle both part and die volumes simultaneously [S1, unofficial]. It was developed for die casting part and die design analysis to quantitatively identify thick and thin sections [S1, unofficial]. The approach addresses the limitations of city-block and chess-board metrics by using chamfer metrics to better approximate Euclidean distance [S1, unofficial].

## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
