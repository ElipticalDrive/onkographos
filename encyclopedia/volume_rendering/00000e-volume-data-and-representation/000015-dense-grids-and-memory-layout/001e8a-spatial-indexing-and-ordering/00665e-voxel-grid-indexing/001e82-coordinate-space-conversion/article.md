# Coordinate Space Conversion

Also called: Voxel Coordinate Conversion, Voxel Coordinate Mapping, Voxel Space Mapping, Voxel/Block/World coordinate conversions, VoxelGridBase::getCell, VoxelGridBase::getCellId

## Overview
Coordinate Space Conversion defines the mappings between continuous world positions, continuous voxel coordinates, discrete integer voxel indices, and linear cell IDs within a voxel grid [S4, unofficial][S6, unofficial]. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment [S2, unofficial][S3, unofficial]. It sets itself apart from [Voxel Space Setup](3520-voxel-space-setup.md) by explicitly handling the initialization of the bounding volume and transformation matrices, and from [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md) by defining the spatial extent and padding rather than just the value sampling point [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
The method takes continuous world coordinates (floating-point vectors), grid parameters (resolution, voxel size, bounding box, block size), and optionally a linear cell ID [S4, unofficial][S6, unofficial]. It outputs discrete integer voxel indices $(x, y, z)$, linear cell IDs, continuous voxel coordinates, or world-space positions [S4, unofficial][S5, unofficial][S6, unofficial].

**Data Structures:**
*   **Grid Parameters:**
    *   `dims`: Array of 3 integers $(D_x, D_y, D_z)$ representing the resolution in voxels along each axis [S4, unofficial][S5, unofficial].
    *   `bounds`: Axis-aligned bounding box defined by `min` and `max` world coordinates, or `lb` (lower bound) and `ub` (upper bound) [S4, unofficial][S5, unofficial][S2, unofficial].
    *   `voxel_size`: Physical size of a single voxel in meters [S6, unofficial].
    *   `block_size`: Number of voxels along one axis of a sparse block (if applicable) [S6, unofficial].
    *   `size_yz_`: Precomputed $D_x \times D_y$ [S2, unofficial].
    *   `size_xz_`: Precomputed $D_x \times D_z$ [S2, unofficial].
    *   `scale_`: Precomputed factor for mapping local space to world space, typically $bound / size$ [S2, unofficial].
    *   `half_unit_`: Offset vector $(0.5, 0.5, 0.5)$ in voxel units [S2, unofficial].

**Numbered Steps:**

1.  **World to Continuous Voxel Coordinate:**
    Convert a world position $P_{world}$ to a continuous voxel coordinate $v$ [S6, unofficial].
    *   If using a bounding box:
        $$pos_{UVW} = \frac{P_{world} - bounds.min}{bounds.max - bounds.min}$$
        $$v = pos_{UVW} \times dims$$
        [S4, unofficial]
    *   If using voxel size directly:
        $$v = \frac{P_{world}}{voxel\_size}$$
        [S6, unofficial]

2.  **Continuous Voxel to Discrete Integer Index:**
    Convert continuous voxel coordinate $v$ to integer index $i$ [S5, unofficial].
    *   **Standard Floor (Clamped):**
        $$i_{axis} = \left\lfloor \frac{P_{world}[axis] - bounds.min[axis]}{voxel\_dim[axis]} \right\rfloor$$
        Clamp $i_{axis}$ to $[0, dims[axis] - 2]$ to avoid out-of-bounds reads at the upper edge [S5, unofficial]. Alternatively, clamp to $[0, dims[axis] - 1]$ for inclusive boundary access [S4, unofficial].
    *   **Nearest Neighbor (Tie-to-Even):**
        For sparse grids or specific alignment requirements, round to the nearest integer using a custom tie-to-even rounding derived from `floor` to ensure deterministic behavior across CPU/GPU/GLSL [S6, unofficial]:
        $$lower = \lfloor v \rfloor$$
        $$frac = v - lower$$
        If $frac < 0.5$, return $lower$.
        If $frac > 0.5$, return $lower + 1$.
        If $frac = 0.5$, return $lower$ if $\text{fmod}(lower, 2.0) == 0$, else $lower + 1$ [S6, unofficial].

3.  **Discrete Index to Linear Cell ID:**
    Convert 3D index $(x, y, z)$ to a 1D linear index using row-major ordering:
    $$cellId = x + D_x \cdot (y + D_y \cdot z)$$
    [S1, unofficial][S4, unofficial]
    Alternatively, using precomputed strides:
    $$cellId = x + size\_yz\_ \cdot y + size\_xz\_ \cdot z$$
    [S2, unofficial]

4.  **Linear Cell ID to Discrete Index:**
    Convert linear index $cellId$ back to 3D index:
    $$x = cellId \mod D_x$$
    $$cellId = \lfloor cellId / D_x \rfloor$$
    $$y = cellId \mod D_y$$
    $$z = \lfloor cellId / D_y \rfloor$$
    [S4, unofficial]

5.  **Voxel to Block Index (Sparse Grids):**
    Convert a voxel index to a block index. C++ integer division truncates toward zero, but block indexing requires flooring toward negative infinity [S6, unofficial]. Negative voxel coordinates must be biased by `block_size - 1` before division [S6, unofficial]:
    $$if \ voxel.x < 0: \ voxel.x -= block\_size - 1$$
    $$block.x = \lfloor voxel.x / block\_size \rfloor$$
    Repeat for $y$ and $z$ [S6, unofficial].

6.  **Block to World Center:**
    Compute the world-space center of the minimum-index voxel in a block:
    $$origin = block \times block\_size$$
    $$world = origin \times voxel\_size$$
    [S6, unofficial]

**Formulas Summary:**
*   **Local Space (0-1):** Maps full extents of the voxel buffer to $[0, 1]$ [S3, unofficial].
    $$loc_{local} = \frac{loc_{world} - lb}{bound}$$
    [S2, unofficial]
*   **Discrete to Continuous (Center):**
    $$c = i + 0.5$$
    [S3, unofficial]
*   **Continuous to Discrete (Floor):**
    $$i = \lfloor c \rfloor$$
    [S3, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def world_to_voxel_index(world_pos, bounds_min, bounds_max, dims):
    """Converts a world position to a clamped voxel index."""
    # Step 1: World to UVW (normalized 0-1)
    uvw = [
        (world_pos[0] - bounds_min[0]) / (bounds_max[0] - bounds_min[0]),
        (world_pos[1] - bounds_min[1]) / (bounds_max[1] - bounds_min[1]),
        (world_pos[2] - bounds_min[2]) / (bounds_max[2] - bounds_min[2])
    ]
    # Step 2: UVW to Continuous Voxel
    v = [uvw[0] * dims[0], uvw[1] * dims[1], uvw[2] * dims[2]]
    # Step 3: Continuous to Discrete (Floor)
    idx = [math.floor(v[0]), math.floor(v[1]), math.floor(v[2])]
    # Step 4: Clamp to valid range [0, dims-2] for sampling safety [S5, unofficial]
    # Alternative inclusive clamp uses dims[axis]-1 [S4, unofficial]
    clamped_idx = [
        max(0, min(idx[0], dims[0] - 2)),
        max(0, min(idx[1], dims[1] - 2)),
        max(0, min(idx[2], dims[2] - 2))
    ]
    return clamped_idx

def voxel_index_to_cell_id(idx, dims):
    """Converts 3D voxel index to linear cell ID (row-major)."""
    x, y, z = idx
    return x + dims[0] * (y + dims[1] * z)

def cell_id_to_voxel_index(cell_id, dims):
    """Converts linear cell ID to 3D voxel index."""
    x = cell_id % dims[0]
    cell_id //= dims[0]
    y = cell_id % dims[1]
    z = cell_id // dims[1]
    return (x, y, z)

def voxel_to_block_index(voxel, block_size):
    """Converts voxel index to block index, handling negative coordinates correctly."""
    # C++ integer division truncates toward zero, but block indexing requires flooring toward negative infinity [S6, unofficial]
    # Negative voxel coordinates must be biased by block_size - 1 before division [S6, unofficial]
    bx = voxel[0]
    by = voxel[1]
    bz = voxel[2]
    if bx < 0: bx -= block_size - 1
    if by < 0: by -= block_size - 1
    if bz < 0: bz -= block_size - 1
    bx //= block_size
    by //= block_size
    bz //= block_size
    return (bx, by, bz)

def round_tie_to_even(v):
    """Round to nearest integer with ties to even, derived from floor to ignore dynamic rounding modes [S6, unofficial]."""
    lower = math.floor(v)
    frac = v - lower
    if frac < 0.5:
        return lower
    if frac > 0.5:
        return lower + 1
    if frac == 0.5:
        if math.fmod(lower, 2.0) == 0.0:
            return lower
        else:
            return lower + 1
    return lower

def continuous_to_discrete(cont_coord):
    """Standard discrete conversion: floor."""
    return math.floor(cont_coord)

def discrete_to_continuous(disc_coord):
    """Standard continuous conversion: add 0.5 for center."""
    return disc_coord + 0.5
```

**Edge Cases and Pitfalls:**
*   **Boundary Precision:** A point exactly on the upper boundary of the grid may map to `dims[axis]` due to floating-point errors or `floor()` behavior. The `getCellInclusive` method or explicit clamping to `dims[axis] - 1` (or `dims[axis] - 2` for sampling) is required to prevent out-of-bounds access [S4, unofficial][S5, unofficial].
*   **Rounding Mode Dependency:** Standard rounding functions like `std::rint` respect the dynamic floating-point rounding mode (`fesetround`). If the host changes this mode, host code will round differently from the fixed round-half-to-even of the device path (`__float2int_rn`) and GLSL mirror (`roundEven`), causing samples to be assigned to the wrong voxel [S6, unofficial]. Use the custom tie-to-even logic derived from `floor` to ensure byte-identical results across host, CUDA, and GLSL [S6, unofficial].
*   **Negative Block Indexing:** C++ integer division truncates toward zero. For negative voxel coordinates, this results in incorrect block indices (e.g., voxel -1 maps to block 0 instead of -1). Biasing by `block_size - 1` before division or using a floor-based division is required [S6, unofficial].

## Subtopics

### [Voxel Space Setup](3520-voxel-space-setup.md)
Voxel Space Setup transforms continuous world coordinates into discrete voxel grid indices and establishes the geometric data structures (bounding boxes, transformation matrices) required for efficient ray casting, traversal, and statistical analysis. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment. It sets itself apart from Coordinate Space Conversion by explicitly handling the initialization of the bounding volume and transformation matrices, and from Voxel Grid Value Location Convention by defining the spatial extent and padding rather than just the value sampling point.

### [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md)
This convention defines a coordinate system for dense volume grids where scalar field values are stored at the lower corners of voxels rather than at their centers, aligning with the OpenVDB sampling model. It eliminates the need for manual 0.5 voxel offsets during grid-to-mesh conversion and OpenVDB file import, ensuring symmetric rendering across different engines and consistent bounding box calculations.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Limitations:** Precision issues at boundaries [S4, unofficial]; requires careful handling of negative coordinates in sparse grids [S6, unofficial]; dependent on consistent coordinate system definitions (e.g., corner vs. center) [S3, unofficial]; not applicable for boundless fields where local space is not defined [S3, unofficial].

## Background
The concept of coordinate space conversion in voxel grids is fundamental to production volume rendering [S3, unofficial]. It is discussed in the context of transforming between world, local, and voxel spaces to place voxel buffers in a renderer's global coordinate system [S3, unofficial]. The distinction between integer access for direct voxel manipulation and floating-point access for interpolation is highlighted, along with the convention that the center of voxel $[0,0,0]$ is at $[0.5, 0.5, 0.5]$ [S3, unofficial]. The need for robust conversion functions to handle these transformations is emphasized, referencing Heckbert's work on pixel coordinates [S3, unofficial]. Modern implementations in sparse voxel grids (e.g., volumetric_kit) extend this to include block indexing and deterministic rounding to ensure consistency across different hardware and software environments [S6, unofficial].

## Sources
[S1] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S4] whoiszzj/FDS-GS, https://github.com/whoiszzj/FDS-GS, fetched 2026-10-27 (unofficial)
[S5] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S6] taojin-6/volumetric_kit_grid, https://github.com/taojin-6/volumetric_kit_grid, fetched 2026-10-28 (unofficial)
