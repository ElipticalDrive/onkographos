# Architectural Elevation & Section View Generation

Also called: 2D Voxel Slice Projection, Voxel Elevation Profile Rendering

## Overview
This method generates 2D elevation and cross-section views from a 3D voxel grid by projecting the highest non-empty block per column or row onto a 2D plane, mapping colors via a palette, and rendering with matplotlib [S1, unofficial]. It differs from standard rasterization by treating the voxel grid as a categorical height map where only the maximum category ID per column is rendered, effectively creating a silhouette or profile view [G]. It is distinct from [Scanline Projection (Nearest Neighbor)](19549-scanline-projection-nearest-neighbor.md) in that it does not perform a general 3D-to-2D transform but rather extracts orthogonal slices (X-Z or Z-Y planes) and resolves occlusion by selecting the extremal value along the remaining axis [G].

## How it works
**Inputs:**
- `cat_grid`: 3D NumPy array of shape `(width, depth, height)` storing integer block category IDs [S1, unofficial].
- `palette_rgb`: Dictionary mapping integer category IDs to RGB tuples [S1, unofficial].
- `view_type`: String indicating `'elevation'` (X-Z plane projection) or `'section'` (Z-Y plane projection) [S1, unofficial].
- `bounds`: Viewport boundaries `(x_min, x_max, y_min, y_max, z_min, z_max)` defining the region of interest [S1, unofficial].

**Outputs:**
- `ew_img`: 3D NumPy array of shape `(height, width, 3)` with dtype `uint8`, storing RGB values for the generated view [S1, unofficial].

**Data Structures:**
- `ew_img`: Output image array. Shape `(H, W, 3)`, dtype `uint8`. Initialized to a background color (e.g., 235) [S1, unofficial].

**Steps:**
1. Initialize `ew_img` with dimensions matching the target view bounds, filled with a background color (e.g., 235) [S1, unofficial].
2. For **Elevation View** (X-Z plane): Iterate over X coordinates (`gx`) and relative Y coordinates (`gy`) within the view bounds [S1, unofficial].
3. Extract the column slice along the Z-axis for the current `(gx, gy)` using relative indexing: `col_slice = cat_grid[gx, z_start - z_min : z_end - z_min, gy]` [S1, unofficial].
4. Filter non-zero blocks: `nz = col_slice[col_slice > 0]` [S1, unofficial].
5. If blocks exist, find the maximum category ID and map to palette color: `c_val = int(np.max(nz))` [S1, unofficial].
6. Assign the mapped RGB value to the output image at the corresponding 2D coordinate, inverting the Y-axis for standard image rendering: `ew_img[height - 1 - gy, gx] = palette_rgb[c_val]` [S1, unofficial].
7. For **Section View** (Z-Y plane): Iterate over Z coordinates (`gz`) and relative Y coordinates (`gy`), extract the row slice along the X-axis, filter for non-water blocks (`nz > 1`), take the maximum category ID, and map to palette [S1, unofficial].
8. If no non-water blocks exist in a section column, fallback to the water color (ID 1) [S1, unofficial].
9. Render the image with `matplotlib.pyplot.imshow` using world coordinate extent and `aspect='auto'` [S1, unofficial].

**Formulas:**
- $c_{\text{val}} = \max(\text{nz})$ where $\text{nz}$ is the filtered 1D array of block IDs along the projection axis [S1, unofficial].
- Output coordinate mapping: $y_{\text{out}} = H - 1 - y_{\text{rel}}$, $x_{\text{out}} = x_{\text{rel}}$ [G].

**Parameters:**
- `palette_rgb`: Dictionary mapping block IDs to RGB tuples. Same as top-down method [S1, unofficial].
- Background color: Integer or RGB tuple (e.g., 235) [S1, unofficial].

**Edge Cases & Pitfalls:**
- Section views must handle non-water blocks specifically (`nz > 1`) to avoid rendering water as solid terrain [S1, unofficial].
- Fallback to water color (ID 1) if no non-water blocks exist in a column [S1, unofficial].
- Y-coordinate inversion is required to match standard image rendering origins [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_view(cat_grid, palette_rgb, view_type, bounds):
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    if view_type == 'elevation':
        width = x_max - x_min + 1
        height = y_max - y_min + 1
        ew_img = np.full((height, width, 3), 235, dtype=np.uint8)
        for gx in range(width):
            for gy in range(height):
                z_start = max(0, z_min - z_min)
                z_end = min(cat_grid.shape[1], z_max - z_min + 1)
                col_slice = cat_grid[gx, z_start:z_end, gy]
                nz = col_slice[col_slice > 0]
                if len(nz) > 0:
                    c_val = int(np.max(nz))
                    rgb = palette_rgb.get(c_val, (0, 0, 0))
                    ew_img[height - 1 - gy, gx] = rgb
        return ew_img
    elif view_type == 'section':
        width = z_max - z_min + 1
        height = y_max - y_min + 1
        ew_img = np.full((height, width, 3), 235, dtype=np.uint8)
        for gz in range(width):
            for gy in range(height):
                x_start = max(0, x_min - x_min)
                x_end = min(cat_grid.shape[0], x_max - x_min + 1)
                row_slice = cat_grid[x_start:x_end, gy, gz]
                nz = row_slice[row_slice > 1]
                if len(nz) > 0:
                    c_val = int(np.max(nz))
                    rgb = palette_rgb.get(c_val, (0, 0, 0))
                    ew_img[height - 1 - gy, gz] = rgb
                else:
                    ew_img[height - 1 - gy, gz] = palette_rgb.get(1, (0, 0, 0))
        return ew_img
```

## Operating characteristics
- **Time Complexity:** $O(W \cdot H \cdot D)$ for the full grid, but effectively $O(W \cdot H)$ for the output resolution if the slice extraction is optimized, as each output pixel requires scanning one dimension of the grid [G].
- **Memory Complexity:** $O(W \cdot H)$ for the output image. The input grid is read-only [G].
- **Strengths:** Extremely fast for generating architectural profiles; simple logic; handles categorical data well [G].
- **Limitations:** Only shows the "front" or "back" surface (highest block); occluded details are hidden; requires careful handling of water/air distinctions in section views [G].
- **When to use:** Quick visualization of building silhouettes or interior cross-sections [G].
- **When not to use:** When depth perception or internal structure visibility (without slicing) is required [G].

## Background
This method is derived from voxel-based game development and procedural generation tools, specifically used in the `VoxelGenesis` project for visualizing Minecraft-style structures [S1, unofficial]. It serves as a diagnostic and presentation tool for architects and developers to inspect the vertical profile and internal composition of voxel buildings [S1, unofficial].

## Sources
[S1] uronic0x/VoxelGenesis, https://github.com/uronic0x/VoxelGenesis, fetched 2026-11-06 (unofficial)
