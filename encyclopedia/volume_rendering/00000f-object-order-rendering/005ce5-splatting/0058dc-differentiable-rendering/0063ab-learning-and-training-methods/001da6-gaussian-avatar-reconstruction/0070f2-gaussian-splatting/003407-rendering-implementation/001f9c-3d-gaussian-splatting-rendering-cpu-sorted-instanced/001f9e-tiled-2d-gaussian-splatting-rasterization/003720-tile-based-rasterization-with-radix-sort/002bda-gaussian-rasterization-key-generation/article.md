# Gaussian Rasterization Key Generation

Also called: Gaussian Tile Key Generation, Gaussian Tile Overlap Key Generation, Gaussian to Tile Mapping, Gaussian-to-Tile Key Generation, duplicateWithKeys, duplicateWithKeys kernel

## Overview
Gaussian Rasterization Key Generation is the preprocessing step that maps 3D Gaussians to the 2D tiles they intersect, creating a list of (Gaussian, Tile) pairs [S2, unofficial]. It solves the problem of organizing variable-length lists of Gaussian-tile overlaps for efficient tile-based rasterization [S2, unofficial]. It sets itself apart from its siblings by generating the raw key-value pairs required by the global radix sort, which simultaneously bins splats by tile ID and sorts them by depth within each tile [S1, S3, unofficial].

## How it works
**Inputs:**
*   $P$: Total number of Gaussians [S1, unofficial].
*   `points_xy`: 2D screen-space centers of Gaussians (shape: $P \times 2$) [S3, S4, unofficial].
*   `radii`: 2D radii of Gaussians in tile/screen space (shape: $P \times 2$) [S3, S4, unofficial].
*   `depths`: Camera-space depth of each Gaussian (shape: $P$) [S1, S4, unofficial].
*   `grid`: Tile grid dimensions $(grid.x, grid.y)$ [S3, S4, unofficial].
*   `offsets`: Precomputed prefix sums of the number of tiles each Gaussian overlaps, used to determine write offsets in the output buffers [S1, unofficial].

**Outputs:**
*   `gaussian_keys_unsorted`: Array of 64-bit integers (uint64_t), size equal to total number of Gaussian-tile overlaps [S1, S3, unofficial].
*   `gaussian_values_unsorted`: Array of 32-bit integers (uint32_t), size equal to total number of Gaussian-tile overlaps. Stores the original Gaussian index `idx` [S1, S3, unofficial].

**Data Structures:**
*   **Key**: 64-bit integer [S3, unofficial].
    *   Upper 32 bits: 1D Tile ID [S3, unofficial].
    *   Lower 32 bits: Depth (cast to uint32) [S3, unofficial].
*   **Value**: 32-bit integer. The original Gaussian index `idx` [S3, unofficial].

**Steps:**
1.  **Thread Assignment**: Each GPU thread processes one Gaussian index `idx` from $0$ to $P-1$ [S1, unofficial].
2.  **Validity Check**: Skip the Gaussian if any radius dimension is zero or non-positive. Condition: `radii_x[idx] > 0 && radii_y[idx] > 0` (and `radii_z[idx] > 0` for volume space) [S1, S3, unofficial].
3.  **Bounding Box/Rect Calculation**: Compute the bounding box of the Gaussian in tile coordinates [S4, unofficial]. For 2D rasterization: Calculate `rect_min` and `rect_max` in tile coordinates based on the screen-space center `points_xy[idx]` and radius `radii[idx]` [S3, S4, unofficial]. For 3D/Voxel variants: Compute the bounding cube `[cube_min, cube_max]` using `points_xyz_vol[idx]`, radii, and grid dimensions via a helper function `getCube` [S1, S2, unofficial].
4.  **Tile Iteration**: Iterate over all tiles $(y, x)$ within the calculated bounding box/rect [S4, unofficial]. Range for $y$: $[rect\_min.y, rect\_max.y)$ [S3, S4, unofficial]. Range for $x$: $[rect\_min.x, rect\_max.x)$ [S3, S4, unofficial].
5.  **Key Construction**: For each overlapping tile $(y, x)$: Calculate the 1D Tile ID: $TileID = y \times grid.x + x$ [S3, S4, unofficial]. Cast the Gaussian's depth to a 32-bit unsigned integer. This cast preserves the monotonicity of depth for sorting purposes [S1, S4, unofficial]. Construct the 64-bit key: $Key = (TileID \ll 32) \mid (uint32\_t)Depth$ [S1, S4, unofficial]. Or equivalently: $Key = (TileID \times 2^{32}) + Depth$ [S4, unofficial].
6.  **Write to Output Buffers**: Determine the write offset `off` in the output arrays. This is typically derived from precomputed prefix sums (`offsets`) to ensure contiguous writes [S1, unofficial]. $off = (idx == 0) ? 0 : offsets[idx - 1]$ [S1, unofficial]. Store the `Key` at `gaussian_keys_unsorted[off]` [S1, unofficial]. Store the Gaussian index `idx` at `gaussian_values_unsorted[off]` [S1, unofficial]. Increment `off` for the next overlap of this Gaussian [S1, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_gaussian_keys(
    points_xy,      # P x 2, float, screen-space centers
    radii,          # P x 2, float, tile-space radii
    depths,         # P, float, camera-space depth
    grid,           # (grid_x, grid_y), int
    offsets         # P, int, prefix sum of tile overlaps
):
    """
    Generates key-value pairs for Gaussian-tile overlaps.
    
    Args:
        points_xy: 2D screen-space centers of Gaussians.
        radii: 2D radii in tile space.
        depths: Camera-space depth.
        grid: Tuple (x, y) defining tile grid dimensions.
        offsets: Precomputed offsets for each Gaussian's start position in output buffers.
        
    Returns:
        keys: List of 64-bit integers (uint64).
        values: List of 32-bit integers (uint32).
    """
    P = len(depths)
    keys = []
    values = []
    
    grid_x, grid_y = grid
    
    for idx in range(P):
        # Step 2: Validity Check
        r_x = radii[idx][0]
        r_y = radii[idx][1]
        
        if r_x <= 0 or r_y <= 0:
            continue
            
        # Step 3: Bounding Rect Calculation
        center_x = points_xy[idx][0]
        center_y = points_xy[idx][1]
        
        rect_min_x = int(math.floor(center_x - r_x))
        rect_max_x = int(math.ceil(center_x + r_x))
        rect_min_y = int(math.floor(center_y - r_y))
        rect_max_y = int(math.ceil(center_y + r_y))
        
        # Clamp to grid bounds [G]
        rect_min_x = max(0, rect_min_x)
        rect_max_x = min(grid_x, rect_max_x)
        rect_min_y = max(0, rect_min_y)
        rect_max_y = min(grid_y, rect_max_y)
        
        # Step 6: Determine start offset for this Gaussian
        current_off = offsets[idx - 1] if idx > 0 else 0
        
        depth_val = depths[idx]
        depth_uint32 = int(depth_val) # Cast to uint32, preserving monotonicity [S1, S4, unofficial]
        
        # Step 4 & 5: Tile Iteration and Key Construction
        for y in range(rect_min_y, rect_max_y):
            for x in range(rect_min_x, rect_max_x):
                tile_id = y * grid_x + x
                key = (tile_id << 32) | depth_uint32
                
                # Step 6: Store and increment offset
                keys.append(key)
                values.append(idx)
                current_off += 1
                
    return keys, values
```

**Parameters:**
*   `grid`: Determined by the image resolution and tile size (e.g., 16x16 or 32x32 pixels per tile) [S1, unofficial].
*   `offsets`: Precomputed array of size $P$. `offsets[i]` is the starting index in the output arrays for Gaussian `i`. This is typically computed by counting the number of tiles each Gaussian overlaps and performing a prefix sum [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Radius**: Gaussians with zero or negative radii in any dimension must be skipped to avoid invalid bounding boxes [S1, S3, unofficial].
*   **Depth Cast**: The depth must be cast to `uint32` carefully to preserve monotonicity. Floating-point depth values should be converted such that larger depth values map to larger integers [S1, S4, unofficial].
*   **Offset Calculation**: The `offsets` array must be correctly computed to ensure that writes from different threads (processing different Gaussians) do not collide. This is usually done via a parallel prefix sum (scan) operation on the counts of overlaps per Gaussian [S1, unofficial].

## Subtopics

### Cluster-based Gaussian-Tile Sorting
A sorting strategy that assigns a single 64-bit sorting key to each Gaussian-tile pair within a cluster, reducing the total number of pairs processed compared to per-view key generation [S5]. It sets itself apart by grouping multiple views into a cluster and generating keys for unique tile-cluster pairs rather than per-view pairs [S5]. Choose this when rendering light fields or multi-view scenes where significant overlap exists between views, reducing sorting overhead [S5]. The key packs the tile ID, cluster ID, and depth [S5]. A pitfall is that a Gaussian may be assigned to a tile where it is not actually visible for some views in the cluster; this is handled during alpha blending as unnecessary Gaussians yield negligible opacity [S5]. Default cluster size is 8 [S5].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the total number of Gaussian-tile overlaps. The dominant cost is the iteration over overlapping tiles for each Gaussian [S1, unofficial]. The subsequent radix sort is $O(N \log N)$ or $O(N)$ depending on the radix sort implementation, where $N$ is the number of overlaps [S1, unofficial].
*   **Memory Complexity**: Linear with respect to the number of overlaps. Requires storage for `gaussian_keys_unsorted` and `gaussian_values_unsorted`, each of size $N$ [S1, unofficial].
*   **Performance**: Efficient on GPU due to parallel thread-per-Gaussian execution [S1, unofficial].
*   **Strengths**: Simple, parallelizable, and directly compatible with global radix sort [S1, unofficial].
*   **Limitations**: Generates duplicate entries for Gaussians overlapping multiple tiles. The number of duplicates depends on Gaussian size and tile granularity [S1, unofficial].
*   **When to Use**: Standard tile-based rasterization for 3D Gaussian Splatting [S1, unofficial].
*   **When Not to Use**: When memory bandwidth is extremely constrained and tile overlap is very high, alternative culling methods might be preferred [S1, unofficial].

## Background
Originated from the implementation of 3D Gaussian Splatting [Kerbl et al. 2023], specifically the tile-based rasterization variant [S1, unofficial]. It is a critical component of the rendering pipeline, enabling the efficient sorting of Gaussians by tile and depth [S1, unofficial]. The method is widely used in modern differentiable rendering frameworks for Gaussian Splatting [S1, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] yulunwu0108/Perturbed-Gaussian-Ensemble, https://github.com/yulunwu0108/Perturbed-Gaussian-Ensemble, fetched 2026-10-26 (unofficial)
[S3] NorahCadeJS/GAI-GS, https://github.com/NorahCadeJS/GAI-GS, fetched 2026-10-27 (unofficial)
[S4] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
[S5] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
