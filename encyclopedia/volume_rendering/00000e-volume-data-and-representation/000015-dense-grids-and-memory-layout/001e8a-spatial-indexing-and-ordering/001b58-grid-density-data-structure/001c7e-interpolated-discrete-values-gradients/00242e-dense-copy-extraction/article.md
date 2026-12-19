# Dense Copy Extraction

Also called: OpenVDB to Dense Array Conversion, SDF to Dense Volume Conversion

## Overview
Dense Copy Extraction extracts a spatial region defined by a bounding box from a sparse grid into a contiguous dense 3D array [S1, S2, unofficial]. It converts sparse, hierarchical data structures into fixed-resolution dense volumes [S2, unofficial]. It differs from sibling methods by explicitly filling the entire output volume with sampled values from the source grid, rather than querying individual points or building hierarchical mipmaps [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sparse grid (e.g., `openvdb::Grid` or tree), a world-space bounding box (`bbox`), and a coordinate transform (`transform`) [S2, unofficial].
- Output: A dense 3D array of shape `(dx, dy, dz)` containing the sampled values [S1, S2, unofficial].

**Data Structures:**
- `bbox`: Axis-aligned bounding box defining the extraction region in world space [S1, unofficial].
- `transform`: Maps world coordinates to voxel indices [S2, unofficial].
- `result`: A 3D array of shape `(dx, dy, dz)` [S1, unofficial].

**Steps:**
1. Calculate dimensions `dx, dy, dz` from the bounding box extent and grid spacing [S1, unofficial].
2. Initialize `result` array filled with the grid's background value [S1, unofficial].
3. Triple nested loop over `ix, iy, iz` [S1, unofficial].
4. Compute world coordinate `c` for each voxel index [S1, unofficial].
5. Query the sparse grid at `c` using `get_value` [S1, unofficial].
6. Store the result in `result[ix, iy, iz]` [S1, unofficial].
*(OpenVDB implementation note: Compute center and dense bounding box, create `openvdb::tools::Dense` with `transform->worldToIndexNodeCentered(bbox_dense)`, and call `copyToDense(*grid, dense)` [S2, unofficial].)*

**Formulas:**
Let $bbox_{min}$ and $bbox_{max}$ be the min/max corners of the bounding box in world space [S1, unofficial].
Let $s$ be the uniform voxel spacing [G].
$$dx = \lfloor (bbox_{max}.x - bbox_{min}.x) / s \rfloor + 1$$
$$dy = \lfloor (bbox_{max}.y - bbox_{min}.y) / s \rfloor + 1$$
$$dz = \lfloor (bbox_{max}.z - bbox_{min}.z) / s \rfloor + 1$$
For voxel index $(i, j, k)$, the world coordinate $c$ is:
$$c = (bbox_{min}.x + i, bbox_{min}.y + j, bbox_{min}.z + k)$$ [S1, unofficial]

**Parameters:**
- `flag_cube`: Forces bounding box to be cubic. Default: `true` [S2, unofficial].
- `background`: Value for empty voxels, defaults to grid background [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point errors in transform inversion can cause off-by-one errors at boundaries [G].
- **Boundaries:** Voxels partially outside the sparse grid's active tiles are filled with the background value [S1, unofficial].
- **Degenerate Input:** If the bounding box has zero volume, the output array is empty [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dense_copy_extraction(grid, bbox, transform, background_value):
    """
    Extracts a region from a sparse grid into a dense array.
    
    Args:
        grid: Sparse grid object with get_value(coord) method.
        bbox: Tuple (min_x, min_y, min_z, max_x, max_y, max_z) in world space.
        transform: Object with world_to_index(world_coord) method.
        background_value: Scalar value for empty regions.
        
    Returns:
        3D list of shape (dx, dy, dz).
    """
    min_x, min_y, min_z, max_x, max_y, max_z = bbox
    s = 1.0
    dx = int((max_x - min_x) / s) + 1
    dy = int((max_y - min_y) / s) + 1
    dz = int((max_z - min_z) / s) + 1
    
    # Initialize result with background value
    result = [[[background_value for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]
    
    # Triple nested loop over indices
    for ix in range(dx):
        for iy in range(dy):
            for iz in range(dz):
                # Compute world coordinate for the voxel
                world_x = min_x + ix
                world_y = min_y + iy
                world_z = min_z + iz
                coord = (world_x, world_y, world_z)
                
                # Query the sparse grid
                value = grid.get_value(coord)
                
                result[ix][iy][iz] = value
                
    return result
```

## Subtopics

### Volume Copy
A variant that copies all or a subregion of a map to a new map, potentially changing the value type or subsampling [S3].
- **Parameters:** `valueType`: Defaults to input map type. Options: `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`, `float32`, `float64` [S3]. `subregion`: Grid indices `i1,j1,k1,i2,j2,k2` or `'all'` [S3]. `step`: Subsample step `N` or `Nx,Ny,Nz` [S3].
- **Usage:** Useful for creating lower-resolution representations or changing data precision during extraction [S3].

## Operating characteristics
Not given in the sources.

## Background
Dense copy extraction is used in volume rendering pipelines to bridge sparse simulation data with dense rendering engines [G]. It is implemented in the OpenVDB library [S2, unofficial] and referenced in Julia-based rendering frameworks like Lyr.jl [S1, unofficial].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] zzilch/Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
