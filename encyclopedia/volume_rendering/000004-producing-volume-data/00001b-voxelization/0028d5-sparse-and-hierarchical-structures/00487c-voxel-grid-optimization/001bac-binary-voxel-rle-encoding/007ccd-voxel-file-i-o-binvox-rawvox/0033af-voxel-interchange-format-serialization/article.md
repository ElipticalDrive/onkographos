# Voxel Interchange Format Serialization

Also called: voxel interchange format, voxel serialization

## Overview
Serializes a 3D voxel region into a flat 1D array with metadata for transport or storage [S1, unofficial]. It differs from hierarchical variants by using a single contiguous memory block for the entire region rather than chunked or sparse structures [S1, unofficial].

## How it works
**Inputs:** A voxel data source capable of retrieving voxel values at arbitrary 3D coordinates, and a bounding box defined by `length`, `width`, `depth`, and a `start` coordinate offset [S1, unofficial].
**Outputs:** A serialized object containing a packed 1D array of voxel data and metadata [S1, unofficial].

**Data Structures:**
* `voxels`: A 1D array of size `length * width * depth` [S1, unofficial].
* `dimensions`: An array `[length, width, height]` where `height` corresponds to `depth` [S1, unofficial].
* `position`: An array `[startX, startY, startZ]` representing the origin offset [S1, unofficial].

**Steps:**
1. Initialize `length`, `width`, `depth`, and `start` coordinates [S1, unofficial].
2. Create an output array `voxels` of size `length * width * depth` [S1, unofficial].
3. Initialize an index counter `idx = 0` [S1, unofficial].
4. Loop `z` from `start[2]` to `start[2] + depth - 1` [S1, unofficial].
5. Loop `y` from `start[1]` to `start[1] + width - 1` [S1, unofficial].
6. Loop `x` from `start[0]` to `start[0] + length - 1` [S1, unofficial].
7. Retrieve voxel data: `val = getVoxelDataFor(x, y, z)` [S1, unofficial].
8. Assign `voxels[idx] = val` [S1, unofficial].
9. Increment `idx` [S1, unofficial].
10. Return the structure `{ "voxels": voxels, "dimensions": [length, width, height], "position": [startX, startY, startZ] }` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def serialize_voxel_region(get_voxel_data, start, length, width, depth):
    """
    Serializes a 3D voxel region into a flat 1D array.
    
    Args:
        get_voxel_data: Function(x, y, z) -> int/float
        start: List[int] of length 3 [x, y, z]
        length: int, size along x-axis
        width: int, size along y-axis
        depth: int, size along z-axis
        
    Returns:
        dict: { "voxels": list, "dimensions": list, "position": list }
    """
    total_voxels = length * width * depth
    voxels = [0] * total_voxels
    idx = 0
    start_x, start_y, start_z = start
    for z in range(start_z, start_z + depth):
        for y in range(start_y, start_y + width):
            for x in range(start_x, start_x + length):
                val = get_voxel_data(x, y, z)
                voxels[idx] = val
                idx += 1
    return {
        "voxels": voxels,
        "dimensions": [length, width, depth],
        "position": [start_x, start_y, start_z]
    }
```

**Parameters:**
* `length`, `width`, `depth`: Dimensions of the bounding box [S1, unofficial].
* `start`: The minimum coordinate of the bounding box [S1, unofficial].

**Edge Cases and Pitfalls:**
The source snippet originally uses `depth` and `height` variables that are not defined, and `z`/`y`/`x` loop bounds mix absolute world coordinates with relative dimensions, which may cause out-of-bounds access or incorrect indexing if not adapted to local chunk coordinates [S1, unofficial]. Implementers must ensure the loop ranges correspond to local chunk coordinates relative to the `start` offset [G]. The source specifies an `Int8Array`, implying 8-bit signed integers [S1, unofficial]. If voxel data requires higher precision or unsigned values, the array type must be adjusted accordingly [G].

## Subtopics

### Voxel Grid Serialization
Serializes a voxel grid by reading and writing dimensions and indices with explicit byte-order conversion [S2, unofficial]. Load operations read three `uint32_t` values for dimensions, convert them from big-endian to host byte order, then read `x*y*z` `uint16_t` indices, convert each from big-endian, and append them to `mIndices` [S2, unofficial]. Write operations convert dimensions `x, y, z` to big-endian `uint32_t` and write them, followed by writing the `mIndices` vector elements [S2, unofficial]. The byte order is big-endian for both dimensions and indices to ensure cross-platform and file compatibility [S2, unofficial].

### [Hierarchical Sparse Voxel Format (glTF-based)](13799-hierarchical-sparse-voxel-format-gltf-based.md)
A hierarchical sparse voxel data format that divides a single voxel object into volumes and primitives (chunks) to handle sparsity, modeled after glTF's mesh/primitive structure. It differs from its sibling [Voxel Interchange Format Serialization](7065-voxel-interchange-format-serialization.md) by introducing a hierarchical structure of volumes and primitives rather than a flat 1D array, allowing for efficient storage of large, sparse 3D scenes.

### [FAV (Fabricatable Voxel) Format](19476-fav-fabricatable-voxel-format.md)
FAV (Fabricatable Voxel) is a voxel-based 3D data format that represents models as a 3D buildup of volume cells (voxels) on a grid, allowing free design of internal structures, materials, colors, and connection intensities. Unlike mesh-based formats (STL, AMF, 3MF) which are limited to surface definitions, FAV enables intensive 3D structure modeling and seamless data flow to 3D printers by retaining optimized information for fabrication.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S2] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
