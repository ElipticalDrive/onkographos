# Coordinate Conversion Utilities

Also called: Voxel to World Transform, World-to-Voxel Coordinate Conversion, Voxel Coordinate Conversion, LocalToVoxel, VoxelToLocal

## Overview
Coordinate Conversion Utilities provide the bidirectional mapping between continuous world-space coordinates and discrete voxel grid indices. They solve the problem of locating which voxel contains a given point in space and reconstructing the physical position of a voxel center from its integer indices. This method differs from [Voxel Space Setup](3520-voxel-space-setup.md) by focusing on the runtime arithmetic of index/position translation rather than the initialization of bounding boxes and transformation matrices, and from [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md) by handling static linear mappings rather than iterative camera-relative adjustments.

## How it works
The method consists of two primary conversion paths: World-to-Voxel (sampling) and Voxel-to-World (rendering/debugging). Implementations vary between global grid indexing and chunk-based hierarchical indexing.

### Inputs and Outputs
*   **World-to-Voxel**:
    *   Input: World-space position vector $\mathbf{p}_{world} = [x, y, z]$, voxel grid resolution (voxel size $s$ or scale factor), grid origin/center $\mathbf{c}$, and optionally chunk size $C$ and chunk coordinate $\mathbf{k}$.
    *   Output: Voxel indices $\mathbf{v} = [i, j, k]$ (global or local) and chunk identifier.
*   **Voxel-to-World**:
    *   Input: Voxel indices $\mathbf{v}$, voxel size $s$, grid origin/center $\mathbf{c}$, and optionally chunk coordinate $\mathbf{k}$.
    *   Output: World-space position $\mathbf{p}_{world}$, typically representing the center of the voxel.

### Data Structures
*   **Voxel Index**: Integer triplet $(i, j, k)$.
*   **Chunk Coordinate**: Integer triplet $(k_x, k_y, k_z)$ identifying the chunk in a hierarchical grid.
*   **Chunk Size**: Integer $C$ (e.g., 16, 32, 64).
*   **Voxel Size**: Float $s$ (world units per voxel).
*   **Grid Center/Origin**: Float triplet $\mathbf{c}$ or $\mathbf{o}$.

### Formulas

#### 1. Global Grid Conversion (Uniform)
Based on [S1, unofficial], the conversion assumes a centered grid.
$$ \mathbf{p}_{world}[i] = \left( \frac{\mathbf{v}[i] - \mathbf{center}[i]}{world\_scale[i]} \right) + world\_position[i] $$
Where:
*   $\mathbf{v}$ is the voxel index.
*   $\mathbf{center}$ is the center index of the grid. For a grid of size $N$, $\mathbf{center}[0] = N_x/2$, $\mathbf{center}[1] = N_y/2$, $\mathbf{center}[2] = 0$ (or $N_z/2$ depending on axis alignment) [S1, unofficial].
*   $world\_scale$ is the inverse of the voxel size (voxels per world unit).
*   $world\_position$ is the world-space offset of the grid center.

Inverting this for World-to-Voxel:
$$ \mathbf{v}[i] = \text{floor}\left( ( \mathbf{p}_{world}[i] - world\_position[i] ) \cdot world\_scale[i] + \mathbf{center}[i] \right) $$

#### 2. Chunk-Based Conversion (Hierarchical)
Based on [S3, unofficial], large worlds are divided into chunks of size $C$.

**World to Global Voxel**:
$$ \mathbf{v}_{global} = \text{floor}(\mathbf{p}_{world} / s) $$
*(Note: [S3, unofficial] mentions `WorldToVoxel` uses floor division. Precision issues with negative coordinates must be handled by ensuring floor behavior, not truncation.)*

**Global Voxel to Chunk and Local**:
$$ \mathbf{k} = \text{floor}(\mathbf{v}_{global} / C) $$
$$ \mathbf{v}_{local} = \mathbf{v}_{global} \pmod C $$
If $\mathbf{v}_{local} < 0$, add $C$ to each component [S3, unofficial].

**Local Voxel to Global Voxel**:
$$ \mathbf{v}_{global} = \mathbf{k} \cdot C + \mathbf{v}_{local} $$

**Local Voxel to World (Center)**:
$$ \mathbf{p}_{world} = \mathbf{o}_{chunk} + (\mathbf{v}_{local} + 0.5) \cdot s $$
Where $\mathbf{o}_{chunk}$ is the world-space origin (minimum corner) of the chunk [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def world_to_voxel_global(world_pos, voxel_size, grid_origin):
    """
    Converts world position to global voxel index.
    grid_origin: World position of voxel (0,0,0).
    """
    # Calculate offset from origin
    offset = [world_pos[i] - grid_origin[i] for i in range(3)]
    # Convert to voxel indices using floor
    voxel_idx = [math.floor(offset[i] / voxel_size) for i in range(3)]
    return voxel_idx

def voxel_global_to_chunk(voxel_idx, chunk_size):
    """
    Converts global voxel index to chunk coordinate and local voxel index.
    """
    # Chunk coordinate (floor division)
    chunk_coord = [math.floor(voxel_idx[i] / chunk_size) for i in range(3)]
    
    # Local voxel index (modulo)
    local_idx = [voxel_idx[i] % chunk_size for i in range(3)]
    
    # Handle negative modulo results (Python % handles this correctly, 
    # but C++/Java require adjustment)
    for i in range(3):
        if local_idx[i] < 0:
            local_idx[i] += chunk_size
            
    return chunk_coord, local_idx

def voxel_local_to_global(chunk_coord, local_idx, chunk_size):
    """
    Converts chunk coordinate and local voxel index to global voxel index.
    """
    global_idx = [
        chunk_coord[i] * chunk_size + local_idx[i] 
        for i in range(3)
    ]
    return global_idx

def voxel_local_to_world(local_idx, chunk_coord, chunk_size, voxel_size, chunk_origin):
    """
    Converts local voxel index to world position (center of voxel).
    chunk_origin: World position of the minimum corner (0,0,0) of the chunk.
    """
    # World position of the chunk origin
    # Note: chunk_origin is typically calculated as chunk_coord * chunk_size * voxel_size + grid_origin
    # Here we assume chunk_origin is pre-calculated or passed.
    
    # Center of the voxel relative to chunk origin
    # Add 0.5 to get the center of the voxel cell
    center_offset = [(local_idx[i] + 0.5) * voxel_size for i in range(3)]
    
    world_pos = [chunk_origin[i] + center_offset[i] for i in range(3)]
    return world_pos

def voxel_to_world_centered(voxel_idx, voxel_size, grid_center_idx, grid_world_center):
    """
    Converts voxel index to world position using the centered grid model from [S1, unofficial].
    """
    # Inverse of the formula in [S1, unofficial]:
    # p = ((v - center) / scale) + world_pos
    # scale = 1 / voxel_size
    
    world_pos = [
        ((voxel_idx[i] - grid_center_idx[i]) * voxel_size) + grid_world_center[i]
        for i in range(3)
    ]
    return world_pos
```

### Parameters and Typical Values
*   **Voxel Size**: Depends on scene scale. Common values: 0.1 to 1.0 units.
*   **Chunk Size**: Powers of 2 are common for bitwise optimization (e.g., 16, 32, 64) [S3, unofficial].
*   **Grid Center**: Often $(N_x/2, N_y/2, N_z/2)$ for symmetric volumes [S1, unofficial].

### Edge Cases and Pitfalls
*   **Negative Coordinates**: Modulo operations on negative numbers behave differently in different languages. In C++/Java, `-5 % 3` is `-2`. The algorithm must add the chunk size to negative remainders to ensure valid local indices [S3, unofficial].
*   **Boundary Conditions**: Voxels on the edge of the grid may map to indices outside the allocated array bounds. Implementers must clamp indices or handle out-of-bounds sampling (e.g., returning empty/transparent) [G].
*   **Floating Point Precision**: When converting very large world coordinates to voxel indices, floating-point precision loss can cause index jitter. Using integer arithmetic for chunk offsets is recommended [G].
*   **Center vs. Corner**: Ensure consistency between whether the voxel index refers to the corner (0,0,0) or the center. The formulas above assume index $i$ corresponds to the cell $[i \cdot s, (i+1) \cdot s]$, and the world position returned is the center $(i+0.5) \cdot s$ [S3, unofficial].

## Subtopics

### [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md)
Adaptive Coordinate Conversion is a technique for visualizing 3D ultrasound datasets by dynamically transforming points from their native pyramidal coordinate system into a Cartesian grid during rendering. Unlike methods that rely on pre-interpolation or iterative mapping where one polar pixel maps to many Cartesian pixels, this approach leverages a direct one-to-one correspondence between grid rings to perform grid transformation. It is primarily used in GPU-accelerated raycasting to enable real-time visualization of volumetric data acquired in non-Cartesian geometries.

### [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md)
Sliced Volume Coordinate Mapping converts 3D voxel coordinates into 2D texture coordinates for volumetric data stored as a tiled grid of 2D slices within a single 2D image. This technique enables GPU texture sampling of 3D data using standard 2D texture units, which is necessary when hardware 3D texture support is unavailable or inefficient. It differs from standard 3D texture sampling by flattening the volume into a 2D grid of slices, requiring specific coordinate mapping logic to resolve 3D coordinates to 2D image pixels.

### [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md)
Metric Coordinate Conversion transforms a point in DICOM LPS (Left-Posterior-Superior) world coordinates, measured in millimeters, into voxel indices within a dense volume grid. It solves the problem of mapping continuous physical space to discrete grid cells for sampling or ray-casting. It is distinguished from [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) by its use of a fixed linear transformation based on DICOM headers, and from [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) by operating on the full 3D volume rather than specific planar slices.

### [Coordinate System Conversion](12990-coordinate-system-conversion.md)
This method maps world coordinates (used for a view volume) to display coordinates (used for an Omniview or swept-volume display) based on user-controlled center, radius, and z-range parameters. It solves the translation of geometric data from a standard Cartesian space into a display-specific coordinate system that may involve cylindrical transformations or non-uniform scaling. It differs from its siblings by explicitly handling the mapping of view volume bounds to display volume bounds, often involving a transition from Cartesian to cylindrical coordinates for swept-volume displays, whereas [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) focuses on resolution adaptation, [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) on slice-based indexing, [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md) on physical units, and [Coordinate Alignment](14251-coordinate-alignment.md) on axis orientation.

### [Coordinate Alignment](14251-coordinate-alignment.md)
Coordinate alignment adjusts the spatial position of a voxel-based object by shifting its coordinates so that a specific statistical property (minimum, mean, median, or maximum) of each axis aligns with a target location. It solves the problem of centering or positioning discrete voxel data relative to a coordinate system without altering the underlying voxel topology or requiring resampling [G]. It differs from [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md) by operating on raw coordinate values rather than physical units, and from [Volume Geometry Transformations](17760-volume-geometry-transformations.md) by modifying the coordinate data directly rather than metadata [G].

### Coordinate System Bit Encoding
Coordinate System Bit Encoding represents 3D axis orientations as a compact `uint32_t` enum to facilitate fast rotation detection and coordinate system alignment [S4, unofficial]. It solves the problem of efficiently determining if two coordinate systems require rotation to align and which axes correspond to each other.
*   **Layout**: The enum uses bits 0-2 for axis direction (Left/Right, Down/Up, Back/Front) and bit 3 for rotation requirement [S4, unofficial].
*   Bit 0: 0=Left, 1=Right.
*   Bit 1: 0=Down, 1=Up.
*   Bit 2: 0=Back, 1=Front.
*   Value 0 is UNSPECIFIED. Valid values are 1-16.
*   Examples: LDB=1, RDB=2, LUB=3, RUB=4, LDF=5, RDF=6, LUF=7, RUF=8, LFD=9, RFD=10, LFU=11, RFU=12, LBD=13, RBD=14, LBU=15, RBU=16 [S4, unofficial].
*   **Step**:
*   `axesMatch(a, b)`: Converts enums to 0-based indices ($a-1, b-1$). If either is UNSPECIFIED (<0), returns `{true, true, true}`. Otherwise, compares bit $i$ of $a$ and $b$ for $i=0,1,2$. Returns a 3-element bool array indicating match per axis [S4, unofficial].
*   `needRotation(a, b)`: Checks if a $\pm \pi/2$ rotation is required by comparing bit 3 of the 0-based indices. If either is UNSPECIFIED, returns false. Otherwise, returns true if bit 3 differs [S4, unofficial].

### Heightmap Coordinate Calculation
Heightmap Coordinate Calculation converts a 2D integer matrix representing height values into a set of 3D voxel coordinates for isometric visualization [S5, unofficial]. It solves the problem of generating voxel data from heightmap images or procedural matrices.
*   **Parameters**:
*   `mat`: Integer matrix where values indicate height above ground [S5, unofficial].
*   `fill`: Optional matrix of colors for fill columns [S5, unofficial].
*   `scale`: Scale factor for height values (default 1) [S5, unofficial].
*   `flipx`, `flipy`: Boolean flags to flip the matrix. `flipy` defaults to TRUE because matrix indexing is top-down while isometric space is bottom-up [S5, unofficial].
*   `ground`: Ground plane orientation ('xy' or 'xz', default 'xy') [S5, unofficial].
*   `solid`: Boolean to extrude cubes down to the floor to remove holes (default TRUE). Expensive in memory/CPU [S5, unofficial].
*   `check_visibility`: Boolean to remove non-visible cubes (default FALSE) [S5, unofficial].
*   **Layout**: Returns a data frame of voxel coordinates [S5, unofficial].
*   **Pitfall**: The `solid` operation can be expensive; set to FALSE if performance is an issue [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per coordinate conversion. Chunk-based conversion adds a constant overhead for division/modulo operations.
*   **Memory Complexity**: $O(1)$ auxiliary space. No additional data structures are required beyond the input parameters.
*   **Performance**: Integer arithmetic (chunk-based) is generally faster than floating-point arithmetic (global grid) on many architectures, but modern CPUs handle both efficiently.
*   **Strengths**: Simple, deterministic, and fast. Essential for any voxel-based rendering or collision detection.
*   **Limitations**: Does not handle non-linear transformations (e.g., spherical, cylindrical) without extension. Precision issues can arise with very large world coordinates.
*   **When to Use**: Standard voxel rendering, collision detection, spatial hashing.
*   **When Not to Use**: Non-Cartesian coordinate systems (use [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) or [Coordinate System Conversion](12990-coordinate-system-conversion.md)), or when 3D texture mapping is required on 2D hardware (use [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md)).

## Background
Coordinate conversion is a fundamental operation in voxel-based graphics, originating from early 3D graphics and game development where discrete grids were used for terrain and world representation. The specific chunk-based implementation described in [S3, unofficial] is common in procedural generation engines (e.g., Minecraft-like worlds) to manage memory and streaming. The centered grid model in [S1, unofficial] is typical in scientific visualization and medical imaging (DICOM) where the volume center is the natural origin. The bit-encoding scheme in [S4, unofficial] is a specialized optimization for file formats (SPZ) and rendering engines to handle coordinate system alignment efficiently.

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S3] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S4] nianticlabs/spz, https://github.com/nianticlabs/spz, fetched 2026-10-27 (unofficial)
[S5] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
