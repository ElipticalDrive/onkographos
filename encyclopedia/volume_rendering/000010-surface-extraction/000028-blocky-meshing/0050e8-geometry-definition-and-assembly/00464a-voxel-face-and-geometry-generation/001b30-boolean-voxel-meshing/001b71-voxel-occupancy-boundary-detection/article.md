# Voxel Occupancy Boundary Detection

Also called: Boundary Detection

## Overview
Voxel Occupancy Boundary Detection identifies voxels in a 3D occupancy grid that lie on the interface between occupied and unoccupied space, producing a boundary mask for downstream geometry assembly [S1, S2, unofficial]. It differs from its siblings by explicitly computing boundary status via local neighborhood checks (corner-based or radius-based) rather than traversing octrees or greedily merging triangles [S1, S2, S3, unofficial].

## How it works
**Inputs and outputs:**
- Input: A 3D boolean occupancy grid `occ` [S2, unofficial].
- Output: A 3D boolean boundary grid `boundary` [S1, S2, unofficial].
- Parameter: `boundarySize` (integer radius in voxels) defining the neighborhood extent for boundary detection [S1, unofficial].

**Data structures:**
- `occ`: 3D array of booleans.
- `boundary`: 3D array of booleans, same shape as `occ`.
- `gridDims`: Tuple $(D_x, D_y, D_z)$ [S1, unofficial].

**Steps:**
1. **Compute Occupied Voxels:** A voxel is considered "fully occupied" if all 8 of its corner neighbors are occupied. This is computed by checking the logical AND of the 8 shifted slices of the occupancy grid [S2, unofficial].
   $$ \text{occupied}[x,y,z] = \bigwedge_{i,j,k \in \{0,1\}} \text{occ}[x+i, y+j, z+k] $$
   where indices are valid within the grid bounds [G]. In practice, this involves slicing the grid with offsets $[:-1, :-1, :-1]$ through $[1:, 1:, 1:]$ and performing element-wise AND [S2, unofficial].

2. **Compute Unoccupied Voxels:** A voxel is considered "fully unoccupied" if all 8 of its corner neighbors are empty. This is computed by checking the negation of the logical OR of the 8 shifted slices [S2, unofficial].
   $$ \text{unoccupied}[x,y,z] = \neg \left( \bigvee_{i,j,k \in \{0,1\}} \text{occ}[x+i, y+j, z+k] \right) $$
   Equivalently, using De Morgan's laws, this is the negation of the OR of the 8 slices [S2, unofficial].

3. **Determine Boundary:** A voxel is a boundary voxel if it is neither fully occupied nor fully unoccupied. This is the logical AND of the negation of the occupied grid and the negation of the unoccupied grid [S2, unofficial].
   $$ \text{boundary} = \neg \text{occupied} \land \neg \text{unoccupied} $$

4. **Expand Boundary (Optional):** If `boundarySize` > 1, expand the boundary mask by applying a morphological dilation or neighborhood check up to `boundarySize` voxels away from the initial boundary [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_occupancy_boundary_detection(occ, boundary_size=1):
    """
    Detects boundary voxels in a 3D occupancy grid.
    
    Args:
        occ: 3D list of booleans, shape (Dx, Dy, Dz).
        boundary_size: Integer radius for boundary expansion.
        
    Returns:
        boundary: 3D list of booleans, same shape as occ.
    """
    Dx, Dy, Dz = len(occ), len(occ[0]), len(occ[0][0])
    
    # Pad occupancy grid with False to handle boundary conditions safely [G]
    padded = [[[False] * (Dz + 2) for _ in range(Dy + 2)] for _ in range(Dx + 2)]
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                padded[x+1][y+1][z+1] = occ[x][y][z]
                
    # Initialize output grids
    occupied = [[[False] * Dz for _ in range(Dy)] for _ in range(Dx)]
    unoccupied = [[[False] * Dz for _ in range(Dy)] for _ in range(Dx)]
    boundary = [[[False] * Dz for _ in range(Dy)] for _ in range(Dx)]
    
    # Compute fully occupied voxels: all 8 corners must be True
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                corners = [
                    padded[x][y][z], padded[x][y][z+1], padded[x][y+1][z], padded[x][y+1][z+1],
                    padded[x+1][y][z], padded[x+1][y][z+1], padded[x+1][y+1][z], padded[x+1][y+1][z+1]
                ]
                occupied[x][y][z] = all(corners)
                
    # Compute fully unoccupied voxels: all 8 corners must be False
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                corners = [
                    padded[x][y][z], padded[x][y][z+1], padded[x][y+1][z], padded[x][y+1][z+1],
                    padded[x+1][y][z], padded[x+1][y][z+1], padded[x+1][y+1][z], padded[x+1][y+1][z+1]
                ]
                unoccupied[x][y][z] = all(not c for c in corners)
                
    # Determine boundary: neither fully occupied nor fully unoccupied
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                boundary[x][y][z] = not occupied[x][y][z] and not unoccupied[x][y][z]
                
    # Expand boundary if boundary_size > 1 [G]
    if boundary_size > 1:
        expanded = [[[False] * Dz for _ in range(Dy)] for _ in range(Dx)]
        for x in range(Dx):
            for y in range(Dy):
                for z in range(Dz):
                    if boundary[x][y][z]:
                        # Mark all voxels within radius boundary_size
                        for dx in range(-boundary_size, boundary_size + 1):
                            for dy in range(-boundary_size, boundary_size + 1):
                                for dz in range(-boundary_size, boundary_size + 1):
                                    nx, ny, nz = x + dx, y + dy, z + dz
                                    if 0 <= nx < Dx and 0 <= ny < Dy and 0 <= nz < Dz:
                                        expanded[nx][ny][nz] = True
        boundary = expanded
    return boundary
```

**Edge cases and pitfalls:**
- **Grid Boundaries:** Voxels on the edge of the grid have fewer than 8 neighbors. Padding with `False` (empty) is a common strategy, but may introduce artificial boundaries if the volume is not known to be empty outside [G].
- **Precision:** Boolean operations are exact, but memory usage scales with $D_x \times D_y \times D_z$. For large grids, consider using GPU compute shaders or sparse representations [S1, unofficial].
- **Degenerate Input:** If the grid is entirely occupied or entirely empty, the boundary grid will be all `False` [S2, unofficial].

## Subtopics

### [Grid Boundary Detection](10353-grid-boundary-detection.md)
Grid Boundary Detection determines if a voxel at $(x,y,z)$ lies on the boundary of an occupied region by checking if any voxel in its local neighborhood is empty. It differs from its sibling, [3D Chain Code Representation](15714-3d-chain-code-representation.md), by directly querying grid occupancy rather than tracing surface contours.

### [3D Chain Code Representation](15714-3d-chain-code-representation.md)
The 3D Chain Code Representation is a method for describing the surfaces of voxelised solids by encoding boundary faces into a Hierarchical List of Chains (HLoC). It solves the problem of explicitly representing complex voxel geometries, including those with holes, cavities, and multiple components, while supporting edge-connectivity. Unlike methods restricted to solids without holes, this approach generates shorter, more compressible token sequences by pruning redundant paths and restructuring the hierarchy.

### Binary Volume Cell Classification
Binary Volume Cell Classification is a method for classifying octree leaf cells in a binary volume (values 0 for internal, 1 for external) to determine if an isosurface intersects the cell [S3, unofficial]. It checks the 8 corner voxels of the cell: if all corners have the same value, the cell is homogeneous; if at least one corner differs, it is heterogeneous [S3, unofficial]. Heterogeneous cells contain bipolar edges (edges with endpoints of different values), which indicate isosurface intersection [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed once with a constant number of neighbor checks [G].
- **Memory Complexity:** $O(N)$ for storing the occupancy and boundary grids [G].
- **Performance:** GPU implementations using compute shaders can achieve high throughput for large grids [S1, unofficial].
- **Strengths:** Simple, parallelizable, and robust for boolean volumes [S2, unofficial].
- **Limitations:** Does not directly produce a mesh; requires a subsequent meshing step [G]. Sensitive to grid resolution and boundary conditions [G].

## Background
Voxel Occupancy Boundary Detection is used in differentiable volumetric rendering and voxel-based machine learning pipelines [S2, S1, unofficial]. The method has been adapted for GPU acceleration using compute shaders to handle large-scale volumes [S1, unofficial].

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
