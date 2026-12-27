# Voxel Coordinate Conversion

Also called: BoundedVolume Access, Coordinate & Index Conversion Utilities, Coordinate Conversion Utilities, LocalToVoxel, SDF Coordinate Mapping, Voxel to World Transform, VoxelToLocal, World-to-Voxel Coordinate Conversion, World/LUT/Atlas Conversion

## Overview
Voxel Coordinate Conversion maps between continuous world-space positions, discrete voxel grid indices, and normalized texture coordinates [S5, unofficial]. It solves the problem of accessing volumetric data stored in dense grids by translating geometric queries into array lookups [S1, S2, S5, unofficial].

## How it works
The method supports bidirectional conversion between World Space, Voxel Index Space, and Normalized/Texture Space [S5, unofficial]. Implementations vary based on whether the volume is chunked, uses a Look-Up Table (LUT) atlas, or requires metric precision [S1, S4, S5, unofficial].

### Inputs and Outputs
*   **World Position ($P_w$):** A 3D vector $(x, y, z)$ in continuous world units [G].
*   **Voxel Index ($I_v$):** A 3D integer vector $(i, j, k)$ representing the grid cell [G].
*   **Normalized Coordinate ($N$):** A 3D vector in $[0, 1]$ or $[0, 255]$ range for texture sampling [S5, unofficial].
*   **Bounding Box ($B$):** Defined by minimum corner $B_{min}$ and size $B_{size}$ (or dimensions $D$) [S2, unofficial].
*   **Chunk Parameters:** For chunked grids, chunk size $C_{size}$ and chunk coordinate $C_{idx}$ [S4, unofficial].

### Data Structures
1.  **Bounding Box:**
    *   `bbox.Min`: `vec3` (world space minimum corner).
    *   `bbox.Size`: `vec3` (world space dimensions).
    *   `bbox.Dim`: `ivec3` (voxel dimensions, e.g., $W \times H \times D$) [S2, unofficial].
2.  **LUT/Atlas Uniforms (for GPU):**
    *   `uVoxelSide`: `vec3` or `vec4` containing inverse voxel dimensions or scaling factors.
    *   `uVolumeExtent`: `vec4` containing `LutSize.x`, `InvLutSize.y`, `AtlasXYSize.z`, `AtlasDepth.w` [S5, unofficial].
3.  **Chunk Index:**
    *   `ChunkCoord`: `ivec3` identifying the chunk in the global grid.
    *   `LocalPos`: `ivec3` identifying the voxel within the chunk [S4, unofficial].

### Conversion Formulas

#### 1. World to Voxel Index (Standard Bounding Box)
Converts a world position to a fractional voxel position, then to an integer index [S2, unofficial].

$$
P_{frac} = \frac{P_w - B_{min}}{B_{size}}
$$

$$
I_v = \lfloor P_{frac} \cdot (D - 1) \rfloor
$$

Where $D$ is the voxel dimension count (e.g., width) [S2, unofficial].

#### 2. Voxel Index to World Position
Reconstructs the world position from the voxel index [S2, unofficial].

$$
P_w = B_{min} + \frac{I_v}{D - 1} \cdot B_{size}
$$

#### 3. Multivox Coordinate Mapping
Converts voxel grid indices to world space coordinates using a scaling factor and an offset position [S1, unofficial].

$$
position[i] = \frac{voxel[i] - center[i]}{world\_scale} + world\_position[i]
$$

where $center[0] = VOXELS\_X/2$, $center[1] = VOXELS\_Y/2$, $center[2] = 0$ [S1, unofficial].

#### 4. World to LUT/Atlas Coordinates (GPU Shader)
Used for SDF atlases or LUTs where coordinates are packed into 2D textures [S5, unofficial].

*   **World to LUT Coord (Integer):**
    $$
    Coord = \lfloor P_w \cdot uVoxelSide.y + 0.5 \cdot uVolumeExtent.x \rfloor
    $$
*   **World to LUT UVW (Float for Sampling):**
    $$
    UVW = (P_w \cdot uVoxelSide.y + 0.5 \cdot uVolumeExtent.x) \cdot uVolumeExtent.y
    $$
*   **LUT Coord to World:**
    $$
    P_w = (Coord + 0.5 - 0.5 \cdot uVolumeExtent.x) \cdot uVoxelSide.x
    $$

#### 5. Index <-> Coord Packing (32-bit Integer)
For efficient storage or transmission, 3D coordinates $(x, y, z)$ are packed into a single 32-bit integer, assuming each axis fits in 8 bits [S5, unofficial].

*   **Coord to Index:**
    $$
    idx = x \ | \ (y \ll 8) \ | \ (z \ll 16)
    $$
*   **Index to Coord:**
    $$
    x = idx \ \& \ 0xFF
    $$
    $$
    y = (idx \gg 8) \ \& \ 0xFF
    $$
    $$
    z = (idx \gg 16) \ \& \ 0xFF
    $$

#### 6. Chunked Voxel Conversion
Converts between global and local voxel coordinates within a chunked grid [S4, unofficial].

*   **Global Voxel to Local Voxel:**
    $$
    Local.X = I_{global}.X \mod ChunkSize
    $$
    $$
    Local.Y = I_{global}.Y \mod ChunkSize
    $$
    $$
    Local.Z = I_{global}.Z \mod ChunkSize
    $$
*   **Local Voxel to Global Voxel:**
    $$
    I_{global} = (ChunkCoord \cdot ChunkSize) + LocalPos
    $$

### Parameters and Typical Values
*   **Voxel Dimensions:** Typically powers of 2 (e.g., 64, 128, 256) for texture alignment [S5, unofficial].
*   **Chunk Size:** Often 16, 32, or 64 voxels per side [S4, unofficial].
*   **Bit Packing:** 8 bits per axis allows $256^3$ voxels per chunk [S5, unofficial].
*   **Heightmap Parameters:** `scale` (default 1), `flipx` (default FALSE), `flipy` (default TRUE), `ground` (default 'xy'), `solid` (default TRUE), `check_visibility` (default FALSE) [S7, unofficial].

### Edge Cases and Pitfalls
1.  **Negative Coordinates:** Modulo operations on negative numbers in some languages return negative results. Always add the modulus if the result is negative [S4, unofficial].
2.  **Boundary Precision:** Floating-point errors near the bounding box edges can cause index out-of-bounds. Always clamp indices to $[0, D-1]$ [S2, unofficial].
3.  **Dimension Off-by-One:** Using $D$ vs $D-1$ in scaling affects whether the last voxel is included [S2, unofficial].
4.  **LUT Packing:** When using LUT atlases, ensure the coordinate transformation matches the atlas layout (e.g., xzy vs xyz) [S5, unofficial].
5.  **Solid Operation:** The `solid` operation (extruding cubes down to the floor) can be expensive in memory and CPU; set to FALSE if slow [S7, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def world_to_voxel_index(world_pos, bbox_min, bbox_size, voxel_dims):
    """
    Converts world position to voxel index.
    world_pos: vec3
    bbox_min: vec3
    bbox_size: vec3
    voxel_dims: vec3 (W, H, D)
    Returns: ivec3
    """
    # Step 1: Convert to fractional position [0, 1]
    frac_pos = (world_pos - bbox_min) / bbox_size
    
    # Step 2: Scale to voxel dimensions
    # Using (dim - 1) to map 0..1 to 0..dim-1
    index = floor(frac_pos * (voxel_dims - 1))
    
    # Step 3: Clamp to valid range
    index = clamp(index, 0, voxel_dims - 1)
    
    return index

def voxel_index_to_world(index, bbox_min, bbox_size, voxel_dims):
    """
    Converts voxel index to world position.
    index: ivec3
    Returns: vec3
    """
    # Step 1: Normalize index to [0, 1]
    frac_pos = index / (voxel_dims - 1)
    
    # Step 2: Scale to world units
    world_pos = bbox_min + frac_pos * bbox_size
    
    return world_pos

def coord_to_index_8bit(x, y, z):
    """
    Packs 3D coordinates into a 32-bit integer.
    Assumes x, y, z are in [0, 255].
    """
    return x | (y << 8) | (z << 16)

def index_to_coord_8bit(idx):
    """
    Unpacks a 32-bit integer into 3D coordinates.
    """
    x = idx & 0xFF
    y = (idx >> 8) & 0xFF
    z = (idx >> 16) & 0xFF
    return (x, y, z)

def global_to_local_voxel(global_idx, chunk_size):
    """
    Converts global voxel index to local chunk index.
    Handles negative coordinates.
    """
    local_x = global_idx.x % chunk_size
    local_y = global_idx.y % chunk_size
    local_z = global_idx.z % chunk_size
    
    if local_x < 0:
        local_x += chunk_size
    if local_y < 0:
        local_y += chunk_size
    if local_z < 0:
        local_z += chunk_size
        
    return (local_x, local_y, local_z)
```

## Subtopics

### [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md)
Adaptive Coordinate Conversion is a technique for visualizing 3D ultrasound datasets by dynamically transforming points from their native pyramidal coordinate system into a Cartesian grid during rendering. Unlike methods that rely on pre-interpolation or iterative mapping where one polar pixel maps to many Cartesian pixels, this approach leverages a direct one-to-one correspondence between grid rings to perform grid transformation. It is primarily used in GPU-accelerated raycasting to enable real-time visualization of volumetric data acquired in non-Cartesian geometries.

### [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md)
Sliced Volume Coordinate Mapping converts 3D voxel coordinates into 2D texture coordinates for volumetric data stored as a tiled grid of 2D slices within a single 2D image. This technique enables GPU texture sampling of 3D data using standard 2D texture units. It differs from standard 3D texture sampling by flattening the volume into a 2D grid of slices, which requires specific coordinate mapping logic to resolve 3D coordinates to 2D image pixels.

### [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md)
Metric Coordinate Conversion transforms a point in DICOM LPS (Left-Posterior-Superior) world coordinates, measured in millimeters, into voxel indices within a dense volume grid. It solves the problem of mapping continuous physical space to discrete grid cells for sampling or ray-casting. It is distinguished from [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) by its use of a fixed linear transformation based on DICOM headers, and from [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) by operating on the full 3D volume rather than specific planar slices.

### [Coordinate System Conversion](12990-coordinate-system-conversion.md)
This method maps world coordinates (used for a view volume) to display coordinates (used for an Omniview or swept-volume display) based on user-controlled center, radius, and z-range parameters. It solves the translation of geometric data from a standard Cartesian space into a display-specific coordinate system that may involve cylindrical transformations or non-uniform scaling. It differs from its siblings by explicitly handling the mapping of view volume bounds to display volume bounds, often involving a transition from Cartesian to cylindrical coordinates for swept-volume displays, whereas [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) focuses on resolution adaptation, [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) on slice-based indexing, [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md) on physical units, and [Coordinate Alignment](14251-coordinate-alignment.md) on axis orientation [G].

### [Coordinate Alignment](14251-coordinate-alignment.md)
Coordinate alignment adjusts the spatial position of a voxel-based object by shifting its coordinates so that a specific statistical property (minimum, mean, median, or maximum) of each axis aligns with a target location. It solves the problem of centering or positioning discrete voxel data relative to a coordinate system without altering the underlying voxel topology or requiring resampling [G]. It differs from [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md) by operating on raw coordinate values rather than physical units, and from [Volume Geometry Transformations](17760-volume-geometry-transformations.md) by modifying the coordinate data directly rather than metadata [G].

### Coordinate System Bit Encoding
Coordinate System Bit Encoding represents axis directions and orientations using a compact 32-bit integer enum, allowing efficient comparison and transformation between different coordinate systems (e.g., LDB, RUF) [S6, unofficial].
*   **Layout:** `uint32_t` enum with 16 valid values (1-16). Bit 0: Left(0)/Right(1). Bit 1: Down(0)/Up(1). Bit 2: Back(0)/Front(1). Value 0 is UNSPECIFIED. Examples: LDB=1, RDB=2, LUB=3, RUB=4, LDF=5, RDF=6, LUF=7, RUF=8, LFD=9, RFD=10, LFU=11, RFU=12, LBD=13, RBD=14, LBU=15, RBU=16 [S6, unofficial].
*   **Steps:**
    1.  `axesMatch(a, b)`: Converts enums to 0-based indices ($aNum = a-1$, $bNum = b-1$). If either is UNSPECIFIED (<0), returns `{true, true, true}` [S6, unofficial]. Otherwise, compares bit $i$ of $aNum$ and $bNum$ for $i=0,1,2$. Returns a 3-element bool array indicating match per axis [S6, unofficial].
    2.  `needRotation(a, b)`: Checks if a $\pm \pi/2$ rotation is required by comparing bit 3 of the 0-based indices. If either is UNSPECIFIED, returns false. Otherwise, returns true if bit 3 differs [S6, unofficial].

### Heightmap Coordinate Calculation
Heightmap Coordinate Calculation converts a 2D integer matrix representing height above ground into a list of 3D voxel coordinates [S7, unofficial].
*   **Parameters:**
    *   `mat`: Integer matrix. Values indicate height above the page [S7, unofficial].
    *   `fill`: Matrix of colors (same dimensions as `mat`). If not NULL, includes a fill column in the returned coordinates [S7, unofficial].
    *   `scale`: Scale factor for values in matrix. Default: 1 [S7, unofficial].
    *   `flipx`, `flipy`: Flip matrix horizontally/vertically. Default: `flipx=FALSE`, `flipy=TRUE`. `flipy` defaults to TRUE because matrices are indexed top-down, but isometric space increases bottom-up [S7, unofficial].
    *   `ground`: Orientation of ground plane. Default: 'xy'. Possible: 'xz', 'xy' [S7, unofficial].
    *   `check_visibility`: Whether non-visible cubes are removed. Default: FALSE. If TRUE, non-visible voxels entirely removed from returned coordinates [S7, unofficial].
*   **Pitfall:** The `solid` operation (extruding cubes down to the floor) can be expensive in memory and CPU; set to FALSE if slow [S7, unofficial].
*   **Output:** Returns a `data.frame` of voxel coordinates [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Voxel coordinate conversion is a fundamental technique in volume rendering and voxel-based game engines. Early implementations in raycasting used simple scaling and offsetting [S2, unofficial]. The method evolved with the advent of GPU-based rendering, where coordinate conversion was moved to shaders using uniform variables for LUT atlases [S5, unofficial]. Chunked coordinate systems were introduced to manage large-scale worlds, requiring modular arithmetic for local/global index translation [S4, unofficial]. Metric conversions are standard in medical imaging (DICOM) to align physical patient coordinates with voxel grids [S1, unofficial].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S3] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S4] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S5] GitHub - Sondro/SDFEditor: Signed Distance Field CSG Editor, https://github.com/Sondro/SDFEditor, fetched 2026-11-16 (unofficial)
[S6] nianticlabs/spz, https://github.com/nianticlabs/spz, fetched 2026-10-27 (unofficial)
[S7] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
