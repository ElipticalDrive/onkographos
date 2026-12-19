# Coordinate Conversion Utilities

Also called: Voxel to World Transform, World-to-Voxel Coordinate Conversion, Voxel Coordinate Conversion, LocalToVoxel, VoxelToLocal

## Overview
Coordinate Conversion Utilities map continuous world-space coordinates to discrete voxel grid indices and reconstruct the physical position of a voxel center from its integer indices [S1, S2, unofficial]. They solve the problem of locating which voxel contains a given point in space and determining the world-space origin of a specific voxel [S1, S2, unofficial]. This method focuses on runtime arithmetic for index/position translation rather than bounding box initialization or transformation matrix setup [G].

## How it works
The method provides bidirectional conversion between world-space positions and voxel indices using a centered grid model [S1, unofficial].

### Inputs and Outputs
*   **World-to-Voxel**: Input is a world-space position vector $\mathbf{p} = [x, y, z]$ [S2, unofficial]. Output is local voxel coordinates within a chunk [S2, unofficial].
*   **Voxel-to-World**: Input is voxel grid indices $\mathbf{v}$ [S1, unofficial]. Output is world-space position $\mathbf{p}_{world}$, typically representing the voxel center [S1, unofficial].

### Data Structures
*   **Voxel Index**: Integer triplet representing grid coordinates [G].
*   **Scaling Factor**: Float $world\_scale$ representing voxels per world unit [S1, unofficial].
*   **Offset Position**: Float triplet $world\_position$ defining the world-space origin offset [S1, unofficial].
*   **Grid Center**: Integer triplet $\mathbf{center}$ defining the central voxel of the grid [S1, unofficial].

### Formulas
Based on [S1, unofficial], the conversion assumes a centered grid where the origin is at the grid center:
$$ \mathbf{p}_{world}[i] = \left( \frac{\mathbf{v}[i] - \mathbf{center}[i]}{world\_scale[i]} \right) + world\_position[i] $$
Where:
*   $\mathbf{v}$ is the voxel index [S1, unofficial].
*   $\mathbf{center}$ is the center index of the grid, with $\mathbf{center}[0] = \text{VOXELS\_X}/2$, $\mathbf{center}[1] = \text{VOXELS\_Y}/2$, and $\mathbf{center}[2] = 0$ [S1, unofficial].
*   $world\_scale$ is the scaling factor [S1, unofficial].
*   $world\_position$ is the world-space offset position [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_to_world(voxel_idx, world_scale, world_position, center):
    """Converts voxel grid indices to world space coordinates [S1, unofficial]."""
    return [((voxel_idx[i] - center[i]) / world_scale[i]) + world_position[i] for i in range(3)]

def world_to_voxel(world_pos, world_scale, world_position, center):
    """Converts world-space position to voxel grid indices [S1, unofficial]."""
    return [int((world_pos[i] - world_position[i]) * world_scale[i] + center[i]) for i in range(3)]
```

### Parameters and Typical Values
*   $world\_scale$: Inverse of voxel size (voxels per world unit) [S1, unofficial].
*   $world\_position$: World-space offset of the grid center [S1, unofficial].
*   $\mathbf{center}$: Center index of the grid, e.g., $\mathbf{center}[0] = \text{VOXELS\_X}/2$, $\mathbf{center}[1] = \text{VOXELS\_Y}/2$, $\mathbf{center}[2] = 0$ [S1, unofficial].
*   Chunk-based hierarchical indexing parameters are not given in the sources.

### Edge Cases and Pitfalls
*   **Negative Coordinates**: Modulo operations on negative numbers require adjustment by adding the chunk size to ensure valid local indices [G].
*   **Center vs. Corner**: The formulas assume index $i$ corresponds to the cell starting at $i \cdot s$, and the world position returned is the center at $(i + 0.5) \cdot s$ relative to the chunk origin [G].
*   **Boundary Conditions**: Voxels on the edge of the grid may map to indices outside the allocated array bounds [G].
*   **Floating Point Precision**: Converting very large world coordinates to voxel indices can cause index jitter due to precision loss [G].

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
Coordinate System Bit Encoding represents 3D axis orientations as a compact `uint32_t` enum to facilitate fast rotation detection and coordinate system alignment [S4, unofficial]. It solves the problem of efficiently determining if two coordinate systems require rotation to align and which axes correspond to each other [S4, unofficial].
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
Heightmap Coordinate Calculation converts a 2D integer matrix representing height values into a set of 3D voxel coordinates for isometric visualization [S5, unofficial]. It solves the problem of generating voxel data from heightmap images or procedural matrices [S5, unofficial].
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
*   **Time Complexity**: $O(1)$ per coordinate conversion [G].
*   **Memory Complexity**: $O(1)$ auxiliary space [G].
*   **Measured Performance**: Not given in the sources.
*   **Scaling**: Linear scaling with coordinate magnitude [G].
*   **Strengths**: Simple, deterministic, and fast arithmetic operations suitable for real-time rendering and collision detection [G].
*   **Limitations**: Does not handle non-linear transformations (e.g., spherical, cylindrical) without extension [G].
*   **When to Use**: Standard voxel rendering, collision detection, and spatial hashing [G].
*   **When Not to Use**: Non-Cartesian coordinate systems (use [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) or [Coordinate System Conversion](12990-coordinate-system-conversion.md)), or when 3D texture mapping is required on 2D hardware (use [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md)) [G].

## Background
Coordinate conversion is a fundamental operation in voxel-based graphics, originating from early 3D graphics and game development where discrete grids were used for terrain and world representation [G]. The centered grid model in [S1, unofficial] is typical in scientific visualization and medical imaging where the volume center is the natural origin [G].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S3] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S4] nianticlabs/spz, https://github.com/nianticlabs/spz, fetched 2026-10-27 (unofficial)
[S5] isocubes: Voxel Data Visualization with Isometric Cubes, https://doi.org/10.32614/cran.package.isocubes, fetched 2026-10-26 (unofficial)
