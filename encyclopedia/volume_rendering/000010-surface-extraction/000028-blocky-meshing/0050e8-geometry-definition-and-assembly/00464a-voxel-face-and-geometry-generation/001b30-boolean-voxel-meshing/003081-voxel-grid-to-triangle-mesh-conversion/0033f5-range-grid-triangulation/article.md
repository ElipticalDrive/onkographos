# Range Grid Triangulation
## Overview
Range Grid Triangulation converts a 2D range grid, where each cell points to a 3D vertex or is marked invalid, into a triangular mesh [S1, unofficial]. It solves the problem of generating a surface from sparse or incomplete voxel data while minimizing sliver triangles by intelligently selecting diagonal split directions [S1, unofficial]. It sets itself apart from [Naive Voxel Triangulation](14035-naive-voxel-triangulation.md) by explicitly handling invalid vertices and optimizing diagonal choice to reduce geometric artifacts [S1, unofficial].
## How it works
**Inputs:**
- `grid`: A 1D array of integers. `grid[i]` is the index of the 3D vertex corresponding to grid cell `i`, or `GRID_INVALID` if the cell is empty/invalid [S1, unofficial].
- `vertices`: A list or array of 3D vertex positions, indexed by the values in `grid` [S1, unofficial].
- `remove_slivers`: Boolean flag (default `true`) indicating whether to remove degenerate 'sliver' triangles after triangulation [S1, unofficial].

**Outputs:**
- `triangles`: A list of triangle indices, where each triangle is defined by three vertex indices [S1, unofficial].

**Data Structures:**
- `GRID_INVALID`: A sentinel value (typically -1) indicating an empty grid cell [S1, unofficial].
- `nvalid`: Integer count of valid vertices in a quad [S1, unofficial].
- `ntris`: Integer counter for total triangles [S1, unofficial].

**Steps:**
1. **Count Valid Triangles:** Iterate over all grid quads (defined by `ll`, `lr`, `ul`, `ur`) [S1, unofficial]. For each quad, count the number of valid vertices (`nvalid`) [S1, unofficial]. If `nvalid == 4`, add 2 to `ntris`. If `nvalid == 3`, add 1 to `ntris` [S1, unofficial].
2. **Create Triangles for Quads with 4 Valid Vertices:** Calculate squared distances for both diagonals: $d_{ll\_ur}^2 = \|v_{ll} - v_{ur}\|^2$ and $d_{lr\_ul}^2 = \|v_{lr} - v_{ul}\|^2$ [S1, unofficial]. If $d_{ll\_ur}^2 < d_{lr\_ul}^2$, create triangles `(ll, lr, ur)` and `(ll, ur, ul)` [S1, unofficial]. Otherwise, create triangles `(ll, lr, ul)` and `(lr, ur, ul)` [S1, unofficial].
3. **Create Triangles for Quads with 3 Valid Vertices:** Identify the missing vertex (where `grid[index] < 0`) [S1, unofficial]. If `ll` is missing, create triangle `(lr, ur, ul)` [S1, unofficial]. If `lr` is missing, create triangle `(ll, ur, ul)` [S1, unofficial]. If `ul` is missing, create triangle `(ll, lr, ur)` [S1, unofficial]. If `ur` is missing, create triangle `(ll, lr, ul)` [S1, unofficial].
4. **Remove Slivers (Optional):** If `remove_slivers` is `true` and the triangle list is not empty, call `remove_sliver_faces` to clean up degenerate triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def range_grid_triangulation(grid, vertices, width, remove_slivers=True):
    """
    Converts a 2D range grid into a triangular mesh.
    
    Args:
        grid (list[int]): 1D array of vertex indices or GRID_INVALID.
        vertices (list[vec3]): 3D vertex positions.
        width (int): Grid width (number of columns).
        remove_slivers (bool): Whether to remove degenerate triangles.
        
    Returns:
        list[list[int]]: List of triangles, each with 3 vertex indices.
    """
    GRID_INVALID = -1
    triangles = []
    height = len(grid) // width
    
    for y in range(height - 1):
        for x in range(width - 1):
            ll_idx = y * width + x
            lr_idx = y * width + x + 1
            ul_idx = (y + 1) * width + x
            ur_idx = (y + 1) * width + x + 1
            
            ll_valid = grid[ll_idx] != GRID_INVALID
            lr_valid = grid[lr_idx] != GRID_INVALID
            ul_valid = grid[ul_idx] != GRID_INVALID
            ur_valid = grid[ur_idx] != GRID_INVALID
            
            nvalid = sum([ll_valid, lr_valid, ul_valid, ur_valid])
            
            if nvalid == 4:
                v_ll = vertices[grid[ll_idx]]
                v_lr = vertices[grid[lr_idx]]
                v_ul = vertices[grid[ul_idx]]
                v_ur = vertices[grid[ur_idx]]
                
                d_ll_ur_sq = (v_ll - v_ur).length_squared()
                d_lr_ul_sq = (v_lr - v_ul).length_squared()
                
                if d_ll_ur_sq < d_lr_ul_sq:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ur_idx]])
                    triangles.append([grid[ll_idx], grid[ur_idx], grid[ul_idx]])
                else:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ul_idx]])
                    triangles.append([grid[lr_idx], grid[ur_idx], grid[ul_idx]])
                    
            elif nvalid == 3:
                if not ll_valid:
                    triangles.append([grid[lr_idx], grid[ur_idx], grid[ul_idx]])
                elif not lr_valid:
                    triangles.append([grid[ll_idx], grid[ur_idx], grid[ul_idx]])
                elif not ul_valid:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ur_idx]])
                elif not ur_valid:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ul_idx]])
            
    if remove_slivers and triangles:
        # remove_sliver_faces implementation not provided in sources [G]
        pass
        
    return triangles
```

**Edge Cases and Pitfalls:**
- **Invalid Vertices:** The algorithm handles invalid vertices by skipping them and adjusting the triangulation pattern [S1, unofficial].
- **Sliver Triangles:** Degenerate triangles can be removed using the `remove_slivers` flag [S1, unofficial].
- **Grid Dimensions:** The algorithm assumes a 2D grid structure. The width and height must be known to iterate over quads correctly [G].
## Subtopics

### [Snake-like Triangle Strip Generation](18321-snake-like-triangle-strip-generation.md)
Snake-like Triangle Strip Generation is a method for converting a 2D grid of vertices into a single, continuous triangle strip mesh. It solves the problem of maintaining consistent face winding (orientation) across a rectangular grid without generating degenerate triangles or requiring explicit index buffers for connectivity. It sets itself apart from standard triangle list generation by reducing draw calls and from other strip generation techniques by using a deterministic "snake" (boustrophedon) traversal pattern that guarantees valid strip continuity for any rectangular grid topology.

### Depth Map to Triangle Mesh Conversion
Depth Map to Triangle Mesh Conversion converts a depth map and 3D points into a triangular mesh (OBJ format) using valid depth regions [S2, unofficial]. It computes `diff_depth` using `depth_filter` and sets depth values to 0 where `diff_depth > 0.04` [S2, unofficial]. It identifies valid depth pixels (`depth != 0`) and applies morphological erosion with a 3x3 kernel to clean noise [S2, unofficial]. It iterates over grid indices `i, j` from `0` to `S-2` [S2, unofficial]. If `valid_depth[i, j]` and `valid_depth[i+1, j+1]` are true, it adds triangles [S2, unofficial]. If `valid_depth[i+1, j]` is true, it adds face `[i*S+j+1, (i+1)*S+j+1, (i+1)*S+j+2]` [S2, unofficial]. If `valid_depth[i, j+1]` is true, it adds face `[i*S+j+1, (i+1)*S+j+2, i*S+j+2]` [S2, unofficial]. It creates a `trimesh.Trimesh` object from flattened vertices and faces, and returns it [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Scaling:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to Use:** Not given in the sources. [S1, unofficial]
- **When Not to Use:** Not given in the sources. [S1, unofficial]
## Background
Range Grid Triangulation is described in the context of high-resolution sparse voxel DAGs [S1, unofficial].
## Sources
[S1] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
[S2] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
