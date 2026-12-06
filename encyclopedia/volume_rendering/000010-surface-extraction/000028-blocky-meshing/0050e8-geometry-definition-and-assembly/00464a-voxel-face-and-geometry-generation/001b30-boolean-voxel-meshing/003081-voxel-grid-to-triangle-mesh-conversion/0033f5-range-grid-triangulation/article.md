# Range Grid Triangulation


## Overview
Range Grid Triangulation converts a 2D range grid, where each cell points to a 3D vertex or is marked invalid, into a triangular mesh [S1, unofficial]. It solves the problem of generating a manifold surface from sparse or incomplete voxel data while minimizing sliver triangles by intelligently selecting diagonal split directions [S1, unofficial]. It sets itself apart from [Naive Voxel Triangulation](14035-naive-voxel-triangulation.md) by explicitly handling invalid vertices and optimizing diagonal choice to reduce geometric artifacts [S1, unofficial].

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
1. **Count Valid Triangles:** Iterate over all grid quads. A quad is defined by four cells: `ll` (lower-left), `lr` (lower-right), `ul` (upper-left), `ur` (upper-right). For each quad, count the number of valid vertices (`nvalid`).
   - If `nvalid == 4`, add 2 to `ntris`.
   - If `nvalid == 3`, add 1 to `ntris`.
   - If `nvalid < 3`, add 0 to `ntris` [S1, unofficial].

2. **Create Triangles for Quads with 4 Valid Vertices:**
   - Calculate squared distances for both diagonals:
     - $d_{ll\_ur}^2 = \|v_{ll} - v_{ur}\|^2$
     - $d_{lr\_ul}^2 = \|v_{lr} - v_{ul}\|^2$
   - If $d_{ll\_ur}^2 < d_{lr\_ul}^2$, create triangles `(ll, lr, ur)` and `(ll, ur, ul)`.
   - Otherwise, create triangles `(ll, lr, ul)` and `(lr, ur, ul)` [S1, unofficial].

3. **Create Triangles for Quads with 3 Valid Vertices:**
   - Identify the missing vertex (where `grid[index] < 0`).
   - If `ll` is missing, create triangle `(lr, ur, ul)`.
   - If `lr` is missing, create triangle `(ll, ur, ul)`.
   - If `ul` is missing, create triangle `(ll, lr, ur)`.
   - If `ur` is missing, create triangle `(ll, lr, ul)` [S1, unofficial].

4. **Remove Slivers (Optional):**
   - If `remove_slivers` is `true` and the triangle list is not empty, call `remove_sliver_faces` to clean up degenerate triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def range_grid_triangulation(grid, vertices, remove_slivers=True):
    """
    Converts a 2D range grid into a triangular mesh.
    
    Args:
        grid (list[int]): 1D array of vertex indices or GRID_INVALID.
        vertices (list[vec3]): 3D vertex positions.
        remove_slivers (bool): Whether to remove degenerate triangles.
        
    Returns:
        list[list[int]]: List of triangles, each with 3 vertex indices.
    """
    GRID_INVALID = -1
    triangles = []
    
    # Determine grid dimensions
    # Assuming grid is a 2D grid flattened to 1D.
    # We need to know the width W to calculate neighbors.
    # This information is not explicitly given in the source, 
    # so we assume it is passed or derived from context.
    # For the sake of this implementation, we assume W is known.
    # If not, the source does not specify how to determine grid dimensions.
    # [G] We assume W is provided or can be inferred from the grid size and height H.
    # Let's assume W is passed as an argument or derived. 
    # Since the source doesn't specify, we'll add W as a parameter for completeness.
    # However, the source only mentions 'grid' and 'vertices'. 
    # We will assume W is available in the context or passed.
    # To make this self-contained, we'll assume W is passed.
    # But the source doesn't show W. 
    # Let's re-read: "Iterate over all grid quads". 
    # This implies a 2D structure. 
    # We need W to compute neighbors. 
    # [G] We assume W is passed as a parameter.
    pass # Placeholder for W

def range_grid_triangulation_with_width(grid, vertices, width, remove_slivers=True):
    GRID_INVALID = -1
    triangles = []
    height = len(grid) // width
    
    for y in range(height - 1):
        for x in range(width - 1):
            # Indices of the four corners of the quad
            ll_idx = y * width + x
            lr_idx = y * width + (x + 1)
            ul_idx = (y + 1) * width + x
            ur_idx = (y + 1) * width + (x + 1)
            
            ll_valid = grid[ll_idx] != GRID_INVALID
            lr_valid = grid[lr_idx] != GRID_INVALID
            ul_valid = grid[ul_idx] != GRID_INVALID
            ur_valid = grid[ur_idx] != GRID_INVALID
            
            nvalid = sum([ll_valid, lr_valid, ul_valid, ur_valid])
            
            if nvalid == 4:
                # Get vertex positions
                v_ll = vertices[grid[ll_idx]]
                v_lr = vertices[grid[lr_idx]]
                v_ul = vertices[grid[ul_idx]]
                v_ur = vertices[grid[ur_idx]]
                
                # Calculate squared distances for diagonals
                d_ll_ur_sq = (v_ll - v_ur).length_squared()
                d_lr_ul_sq = (v_lr - v_ul).length_squared()
                
                if d_ll_ur_sq < d_lr_ul_sq:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ur_idx]])
                    triangles.append([grid[ll_idx], grid[ur_idx], grid[ul_idx]])
                else:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ul_idx]])
                    triangles.append([grid[lr_idx], grid[ur_idx], grid[ul_idx]])
                    
            elif nvalid == 3:
                # Identify missing vertex
                if not ll_valid:
                    triangles.append([grid[lr_idx], grid[ur_idx], grid[ul_idx]])
                elif not lr_valid:
                    triangles.append([grid[ll_idx], grid[ur_idx], grid[ul_idx]])
                elif not ul_valid:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ur_idx]])
                elif not ur_valid:
                    triangles.append([grid[ll_idx], grid[lr_idx], grid[ul_idx]])
            
            # nvalid < 3: no triangles added
            
    if remove_slivers and triangles:
        triangles = remove_sliver_faces(triangles, vertices)
        
    return triangles

def remove_sliver_faces(triangles, vertices):
    """
    Removes degenerate triangles (slivers) from the mesh.
    A sliver is typically a triangle with very small area or near-zero volume.
    [G] The source mentions calling remove_sliver_faces but does not provide its implementation.
    We implement a basic check for degenerate triangles (area ~ 0).
    """
    valid_triangles = []
    for tri in triangles:
        v0 = vertices[tri[0]]
        v1 = vertices[tri[1]]
        v2 = vertices[tri[2]]
        
        # Calculate area of the triangle
        # Area = 0.5 * |(v1 - v0) x (v2 - v0)|
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross_product = edge1.cross(edge2)
        area = 0.5 * cross_product.length()
        
        # If area is greater than a small epsilon, keep the triangle
        if area > 1e-6:
            valid_triangles.append(tri)
            
    return valid_triangles
```

**Edge Cases and Pitfalls:**
- **Invalid Vertices:** The algorithm handles invalid vertices by skipping them and adjusting the triangulation pattern [S1, unofficial].
- **Sliver Triangles:** Degenerate triangles can be removed using the `remove_slivers` flag [S1, unofficial].
- **Grid Dimensions:** The algorithm assumes a 2D grid structure. The width and height must be known to iterate over quads correctly [G].

## Subtopics

### [Snake-like Triangle Strip Generation](18321-snake-like-triangle-strip-generation.md)
Snake-like Triangle Strip Generation is a method for converting a 2D grid of vertices into a single, continuous triangle strip mesh. It solves the problem of maintaining consistent face winding (orientation) across a rectangular grid without generating degenerate triangles or requiring explicit index buffers for connectivity. It sets itself apart from standard triangle list generation by reducing draw calls and from other strip generation techniques by using a deterministic "snake" (boustrophedon) traversal pattern that guarantees valid strip continuity for any rectangular grid topology.

### Depth Map to Triangle Mesh Conversion
Depth Map to Triangle Mesh Conversion converts a depth map and 3D points into a triangular mesh (OBJ format) using valid depth regions [S2, unofficial]. It computes `diff_depth` using `depth_filter` and sets depth values to 0 where `diff_depth > 0.04`. It identifies valid depth pixels (`depth != 0`) and applies morphological erosion with a 3x3 kernel to clean noise. It iterates over grid indices `i, j` from `0` to `S-2`. If `valid_depth[i, j]` and `valid_depth[i+1, j+1]` are true, it adds triangles. If `valid_depth[i+1, j]` is true, it adds face `[i*S+j+1, (i+1)*S+j+1, (i+1)*S+j+2]`. If `valid_depth[i, j+1]` is true, it adds face `[i*S+j+1, (i+1)*S+j+2, i*S+j+2]`. It creates a `trimesh.Trimesh` object from flattened vertices and faces, and returns it [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of grid cells, as each cell is processed once [S1, unofficial].
- **Memory Complexity:** $O(T)$, where $T$ is the number of triangles generated [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with the number of grid cells [S1, unofficial].
- **Strengths:** Handles invalid vertices gracefully, minimizes sliver triangles, and is simple to implement [S1, unofficial].
- **Limitations:** May produce non-manifold geometry if not handled carefully, and requires a 2D grid structure [G].
- **When to Use:** When converting sparse voxel data to a mesh and sliver triangles are a concern [S1, unofficial].
- **When Not to Use:** When a continuous triangle strip is required, or when the input is not a 2D grid [S1, unofficial].

## Background
Range Grid Triangulation is described in the context of high-resolution sparse voxel DAGs [S1, unofficial]. It is used in computer graphics for surface extraction from voxel data [S1, unofficial].

## Sources
[S1] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
[S2] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
