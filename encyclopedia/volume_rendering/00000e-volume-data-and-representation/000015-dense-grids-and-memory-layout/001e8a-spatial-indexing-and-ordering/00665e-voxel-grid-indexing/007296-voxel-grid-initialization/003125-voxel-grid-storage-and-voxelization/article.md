# Voxel Grid Storage and Voxelization

Also called: Voxel Grid Storage

## Overview
Voxel Grid Storage and Voxelization converts continuous geometric representations, such as meshes or signed distance fields, into a discrete, dense 3D grid of scalar or boolean values [S1, S2, unofficial]. It maps world-space coordinates to array indices to produce a format suitable for downstream processing [S1, S3, unofficial]. It differs from sparse alternatives by allocating a contiguous block of memory for the entire bounding volume, which simplifies indexing but increases memory consumption for large empty scenes [G].

## How it works
**Inputs:**
- A geometric primitive (mesh or signed distance function) [S1, S3, unofficial].
- A target voxel size (physical units per voxel) [S1, S3, unofficial].
- Optional: A pre-defined grid origin and dimensions [S3, unofficial].

**Outputs:**
- A voxel grid data structure containing the discretized representation [S1, S2, unofficial].

**Data Structures:**
Two primary layouts are documented:
1.  **1D Float Array (SDF):** A single 1D array of floats named `voxels` [S1, unofficial]. The grid dimensions are `width`, `height`, and `depth` [S1, unofficial]. Coordinates $(x, y, z)$ map to the array index using the formula:
    $$ \text{index} = (z \times \text{width} \times \text{height}) + (y \times \text{width}) + x $$
    This layout treats Z as the slowest-varying dimension, Y as the middle, and X as the fastest [S1, unofficial].
2.  **3D Boolean Array (Occupancy):** A 3D array of booleans `bool *** data`, allocated as `new bool ** [dimensions.x.count]` with nested loops for Y and Z [S2, unofficial].

**Parameters:**
- `DEFAULT_VOXEL_SIZE`: A static float constant set to `0.1f`, representing the default physical size of each voxel in world space [S1, unofficial].
- `mode`: A string parameter (default "solid") passed to voxelization functions to specify solid voxelization [S3, unofficial].

**Steps:**

1.  **Grid Initialization (Fit to Shape):**
    If the grid dimensions are not pre-defined, calculate them based on the shape's bounding box [S1, unofficial]:
    a.  Calculate the world-space bounding box of the shape [S1, unofficial].
    b.  Compute the grid origin $(posX, posY, posZ)$ by flooring the bounding box minimum coordinates scaled by the voxel size reciprocal, then subtracting one voxel size:
        $$ \text{origin} = \lfloor \frac{\text{bbox\_min}}{\text{voxel\_size}} \rfloor - \text{voxel\_size} $$
    c.  Compute the grid dimensions $(\text{width}, \text{height}, \text{depth})$ by ceiling the bounding box extents scaled by the voxel size reciprocal, then adding 2 voxels to each dimension for padding:
        $$ \text{dim} = \lceil \frac{\text{bbox\_extent}}{\text{voxel\_size}} \rceil + 2 $$

2.  **Memory Allocation:**
    Before allocation, if the required number of voxels ($\text{width} \times \text{height} \times \text{depth}$) exceeds the current array length, resize the voxels array to the nearest power of 2 greater than or equal to the required size using a bitwise rounding-up algorithm [S1, unofficial]. For the boolean grid, allocate the 3D pointer structure as described in the layout section [S2, unofficial].

3.  **Voxelization Loop:**
    Iterate through all voxel coordinates in nested loops: $z$ from 0 to $\text{depth}$, $y$ from 0 to $\text{height}$, $x$ from 0 to $\text{width}$ [S1, unofficial].
    a.  Compute the world-space center position using `getVoxelCenterPos(x, y, z)` [S1, unofficial].
    b.  Transform this point to the shape's local coordinate system [S1, unofficial].
    c.  Evaluate the shape's signed distance function (SDF) at the local point [S1, unofficial].
    d.  Store the resulting distance value in the voxel array at $(x, y, z)$ [S1, unofficial].

4.  **Shared-Grid Voxelization (Variant):**
    When voxelizing multiple meshes onto a single grid [S3, unofficial]:
    a.  Build the shared grid using the outer mesh: `shared_grid = build_voxelization_grid(outer_mesh, voxel_size=voxel_size, pixel_size=pixel_size)` [S3, unofficial].
    b.  Voxelize the outer mesh: `outer_grid = voxelize_on_grid(outer_mesh, grid=shared_grid, mode="solid")` [S3, unofficial].
    c.  Calculate the translation vector: `translation_xyz = (outer_mesh.center - inner_mesh.center).astype(np.float32)` [S3, unofficial].
    d.  Voxelize the inner mesh with translation: `inner_grid = voxelize_on_grid(inner_mesh, grid=shared_grid, mode="solid", translation_xyz=translation_xyz)` [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class VoxelGrid:
    def __init__(self, width, height, depth, origin, voxel_size):
        self.width = width
        self.height = height
        self.depth = depth
        self.origin = origin
        self.voxel_size = voxel_size
        self.data = np.zeros((width, height, depth), dtype=np.float32)

def get_voxel_center_pos(x, y, z, origin, voxel_size):
    """Compute world-space center of a voxel given its grid coordinates."""
    return origin + np.array([x, y, z], dtype=np.float32) * voxel_size

def resize_array_to_power_of_two(required_length):
    """Resize array to nearest power of 2 >= required_length."""
    power = 1
    while power < required_length:
        power <<= 1
    return power

def build_voxelization_grid(mesh, voxel_size, pixel_size):
    """Build a shared voxel grid from an outer mesh's bounding box."""
    bbox_min, bbox_max = mesh.get_world_space_bounding_box()
    bbox_extent = bbox_max - bbox_min
    origin = np.floor(bbox_min / voxel_size).astype(np.float32) - np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
    width = int(math.ceil(bbox_extent[0] / voxel_size)) + 2
    height = int(math.ceil(bbox_extent[1] / voxel_size)) + 2
    depth = int(math.ceil(bbox_extent[2] / voxel_size)) + 2
    return VoxelGrid(width, height, depth, origin, voxel_size)

def voxelize_on_grid(mesh, grid, mode="solid", translation_xyz=None):
    """Voxelize a mesh onto an existing grid structure."""
    for z in range(grid.depth):
        for y in range(grid.height):
            for x in range(grid.width):
                world_pos = get_voxel_center_pos(x, y, z, grid.origin, grid.voxel_size)
                if translation_xyz is not None:
                    world_pos = world_pos - translation_xyz
                local_pos = mesh.world_to_local(world_pos)
                if mode == "solid":
                    grid.data[x, y, z] = 1.0 if mesh.is_inside(local_pos) else 0.0
                else:
                    grid.data[x, y, z] = mesh.sdf(local_pos)
    return grid

def voxelize_sdf(mesh, voxel_size=0.1):
    """Voxelize a mesh into a 1D float array representing an SDF."""
    bbox_min, bbox_max = mesh.get_world_space_bounding_box()
    bbox_extent = bbox_max - bbox_min
    origin = np.floor(bbox_min / voxel_size).astype(np.float32) - np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
    width = int(math.ceil(bbox_extent[0] / voxel_size)) + 2
    height = int(math.ceil(bbox_extent[1] / voxel_size)) + 2
    depth = int(math.ceil(bbox_extent[2] / voxel_size)) + 2
    required_voxels = width * height * depth
    allocated_size = resize_array_to_power_of_two(required_voxels)
    voxels = np.full(allocated_size, 10000.0, dtype=np.float32)
    for z in range(depth):
        for y in range(height):
            for x in range(width):
                world_pos = get_voxel_center_pos(x, y, z, origin, voxel_size)
                local_pos = mesh.world_to_local(world_pos)
                sdf_value = mesh.sdf(local_pos)
                index = (z * width * height) + (y * width) + x
                voxels[index] = sdf_value
    return {"voxels": voxels, "width": width, "height": height, "depth": depth, "origin": origin, "voxel_size": voxel_size}

def voxelize_boolean(mesh, voxel_size=0.1):
    """Voxelize a mesh into a 3D boolean array representing occupancy."""
    bbox_min, bbox_max = mesh.get_world_space_bounding_box()
    bbox_extent = bbox_max - bbox_min
    origin = np.floor(bbox_min / voxel_size).astype(np.float32) - np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
    width = int(math.ceil(bbox_extent[0] / voxel_size)) + 2
    height = int(math.ceil(bbox_extent[1] / voxel_size)) + 2
    depth = int(math.ceil(bbox_extent[2] / voxel_size)) + 2
    data = [[[False for _ in range(depth)] for _ in range(height)] for _ in range(width)]
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                world_pos = get_voxel_center_pos(x, y, z, origin, voxel_size)
                local_pos = mesh.world_to_local(world_pos)
                data[x][y][z] = mesh.is_inside(local_pos)
    return {"data": data, "width": width, "height": height, "depth": depth, "origin": origin, "voxel_size": voxel_size}

def voxelize_shared_grid(outer_mesh, inner_mesh, voxel_size=0.1):
    """Voxelize multiple meshes onto a single shared grid."""
    shared_grid = build_voxelization_grid(outer_mesh, voxel_size, voxel_size)
    outer_grid = voxelize_on_grid(outer_mesh, shared_grid, mode="solid")
    translation_xyz = (outer_mesh.center - inner_mesh.center).astype(np.float32)
    inner_grid = voxelize_on_grid(inner_mesh, shared_grid, mode="solid", translation_xyz=translation_xyz)
    return {"shared_grid": shared_grid, "outer_grid": outer_grid, "inner_grid": inner_grid}
```

**Edge Cases and Pitfalls:**
-   **Out-of-Bounds Access:** Accessing a voxel coordinate outside the grid bounds does not throw an error [S1, unofficial]. Instead, the `getVoxel` method returns a large default value of `10_000.0f` to indicate out-of-bounds access [S1, unofficial].
-   **Memory Efficiency:** Using `bool` for voxel storage is memory inefficient because each boolean typically occupies a full byte rather than a single bit [S2, unofficial].
-   **Precision:** The bitwise rounding-up algorithm for array resizing ensures power-of-two sizes but may waste memory if the required size is just above a power of two [S1, unofficial].

## Subtopics

### [VoxelizationGrid](6601-voxelizationgrid.md)
`VoxelizationGrid` is a data structure that represents an explicit voxelization grid, defining spatial bounds, grid dimensions, and voxel sizes in 3D space. It serves as a base class for managing a 3D voxel grid in world space, providing utilities for coordinate conversion, ray intersection, and mesh generation. It is distinct from sibling methods like [Instanced Voxel Rendering](10592-instanced-voxel-rendering.md) by focusing on the foundational storage and indexing logic rather than the rendering pipeline itself [G]. Choose it when you need a reusable coordinate transformation and grid management layer [G].

### [Instanced Voxel Rendering](10592-instanced-voxel-rendering.md)
Instanced Voxel Rendering is a technique for visualizing sparse voxel grids by generating a single unit cube mesh and drawing it multiple times at different positions using OpenGL instanced rendering. It solves the problem of high memory overhead and draw call latency associated with storing and rendering full geometry for every individual voxel. Choose it when rendering large sparse voxel datasets on the GPU [G].

### [Adaptive Voxel Hashing Refined by Depth Residual](17590-adaptive-voxel-hashing-refined-by-depth-residual.md)
Adaptive Voxel Hashing Refined by Depth Residual is a hierarchical volume representation that fuses depth data into a stack of uniform voxel grids with halving voxel sizes, refining only those blocks where the depth systematically deviates from the coarser surface. It replaces the retired octree trial by using depth residuals to drive dynamic allocation, allowing finer resolution (e.g., 5 mm) only where necessary while maintaining free-space carving across all levels. Choose it when memory efficiency and adaptive detail are required [G].

### Shared-grid Voxelization
**Definition:** Workflow where multiple meshes are voxelized onto a single, explicitly defined voxel grid, typically defined by the largest or outer mesh [S3, unofficial].
**Steps:**
1.  Build shared grid: Load outer mesh. Call `build_voxelization_grid(outer_mesh, voxel_size=voxel_size, pixel_size=pixel_size)` to create `shared_grid` [S3, unofficial]. Calculate translation vector `translation_xyz = (outer_mesh.center - inner_mesh.center).astype(np.float32)` [S3, unofficial].
2.  Voxelize outer mesh: Call `voxelize_on_grid(outer_mesh, grid=shared_grid, mode="solid")` to produce `outer_grid` [S3, unofficial].
3.  Voxelize inner mesh: Call `voxelize_on_grid(inner_mesh, grid=shared_grid, mode="solid", translation_xyz=translation_xyz)` to produce `inner_grid`, applying the translation to align it with the outer mesh's coordinate system [S3, unofficial].
**Parameters:** `mode` (str, default "solid"): Passed to `voxelize_on_grid`, specifies solid voxelization [S3, unofficial].
**When to choose:** Use this variant when combining multiple meshes into a unified volumetric representation without coordinate misalignment [G].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in Java (JavaFX) for isosurface extraction and voxelization [S1, unofficial], and in C++ for occupancy grid voxelization [S2, unofficial]. The Java implementation (`Chickenkeeper/IsosurfaceExtraction`) uses a 1D float array for SDF storage and a power-of-two resizing strategy [S1, unofficial]. The C++ implementation (`antonmartynov/OBJ-Solidizer-And-Voxelizer`) uses a 3D boolean array for occupancy [S2, unofficial]. The Python implementation (`hsafari68/Voxelerate`) introduces shared-grid voxelization for multi-mesh workflows [S3, unofficial].

## Sources
[S1] Chickenkeeper/IsosurfaceExtraction, https://github.com/Chickenkeeper/IsosurfaceExtraction, fetched 2026-10-27 (unofficial)
[S2] antonmartynov/OBJ-Solidizer-And-Voxelizer, https://github.com/antonmartynov/OBJ-Solidizer-And-Voxelizer, fetched 2026-10-27 (unofficial)
[S3] hsafari68/Voxelerate, https://github.com/hsafari68/Voxelerate, fetched 2026-10-26 (unofficial)
