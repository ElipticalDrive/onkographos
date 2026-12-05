# Multi-Grid Voxel Space Management

Also called: Clunker Voxel Space

## Overview
Multi-Grid Voxel Space Management is a data structure that manages a large voxel world by partitioning it into fixed-size sub-grids (VoxelGrid) indexed by a 3D integer coordinate (Vector3i) [S1, unofficial]. It provides lookup, insertion, and removal of grids, and maps global voxel coordinates to the correct sub-grid and local voxel index [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Global voxel coordinates $(i_x, i_y, i_z)$, a voxel value, or a grid coordinate $(g_x, g_y, g_z)$ [S1, unofficial].
- **Output:** A voxel value, a grid reference, or null [S1, unofficial].

**Data Structures:**
The structure maintains two primary dictionaries and two configuration vectors:
1. `_grids`: A dictionary mapping `Vector3i` grid coordinates to `VoxelGrid` objects [S1, unofficial].
2. `_indices`: A dictionary mapping `VoxelGrid` objects back to their `Vector3i` coordinates [S1, unofficial].
3. `GridSize`: A `Vector3i` defining the dimensions $(W, H, D)$ of each sub-grid in voxels [S1, unofficial].
4. `VoxelSize`: A `float` defining the physical size of a single voxel [S1, unofficial].

**Numbered Steps:**
1. **Global to Local Mapping (Get/Set):** To access a voxel at global index $I = (i_x, i_y, i_z)$:
   - Calculate the grid index $G = (g_x, g_y, g_z)$ using floor division: $g_x = \lfloor i_x / W \rfloor$, $g_y = \lfloor i_y / H \rfloor$, $g_z = \lfloor i_z / D \rfloor$ [S1, unofficial].
   - Calculate the local voxel index $L = (l_x, l_y, l_z)$ within the sub-grid: $l_x = i_x - g_x \cdot W$, $l_y = i_y - g_y \cdot H$, $l_z = i_z - g_z \cdot D$ [S1, unofficial].
   - Retrieve the grid object from `_grids` [S1, unofficial].
   - If null, return void; otherwise return `grid.Data[L]` [S1, unofficial].
2. **Grid Insertion:** To add a new grid at global coordinate $G$:
   - Create a new `VoxelGrid` component [S1, unofficial].
   - Set the transform position of the associated GameObject to $G \cdot \text{GridSize} \cdot \text{VoxelSize}$ [S1, unofficial].
   - Add the GameObject as a child to the parent scene hierarchy [S1, unofficial].
   - Update `_grids[index]` and `_indices[grid]` [S1, unofficial].
   - Subscribe to `grid.VoxelsChanged` if alive [S1, unofficial].
   - Invoke `GridAdded` event [S1, unofficial].
3. **Grid Removal:** To remove a grid at global coordinate $G$:
   - Check if `_grids` contains `index` [S1, unofficial].
   - Retrieve `grid = _grids[index]` [S1, unofficial].
   - Remove `index` from `_grids` and `grid` from `_indices` [S1, unofficial].
   - Unsubscribe from `grid.VoxelsChanged` [S1, unofficial].
   - Remove the grid's GameObject from the scene hierarchy [S1, unofficial].
   - Invoke `GridRemoved` event [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3i:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z
    def __hash__(self): return hash((self.x, self.y, self.z))

class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z

class Transform:
    def __init__(self): self.position = None

class GameObject:
    def __init__(self): self.transform = Transform()

class VoxelGrid:
    def __init__(self):
        self.data = {}
        self.game_object = GameObject()
        self.on_voxels_changed = None
    def set_voxel(self, index, value): self.data[index] = value

class Scene:
    def add_child(self, obj): pass
    def remove_child(self, obj): pass

class MultiGridVoxelSpace:
    def __init__(self, grid_size: Vector3i, voxel_size: float, scene: Scene):
        self.grid_size = grid_size
        self.voxel_size = voxel_size
        self._grids = {}
        self._indices = {}
        self.scene = scene

    def get_voxel(self, index: Vector3i):
        gx = math.floor(index.x / self.grid_size.x)
        gy = math.floor(index.y / self.grid_size.y)
        gz = math.floor(index.z / self.grid_size.z)
        grids_index = Vector3i(gx, gy, gz)
        local_index = Vector3i(index.x - gx * self.grid_size.x, index.y - gy * self.grid_size.y, index.z - gz * self.grid_size.z)
        grid = self._grids.get(grids_index)
        if grid is None: return None
        return grid.data.get(local_index)

    def set_voxel(self, index: Vector3i, value: float):
        gx = math.floor(index.x / self.grid_size.x)
        gy = math.floor(index.y / self.grid_size.y)
        gz = math.floor(index.z / self.grid_size.z)
        grids_index = Vector3i(gx, gy, gz)
        local_index = Vector3i(index.x - gx * self.grid_size.x, index.y - gy * self.grid_size.y, index.z - gz * self.grid_size.z)
        grid = self._grids.get(grids_index)
        if grid is not None:
            grid.set_voxel(local_index, value)

    def add_grid(self, index: Vector3i):
        grid = VoxelGrid()
        grid.game_object.transform.position = Vector3(index.x * self.grid_size.x * self.voxel_size, index.y * self.grid_size.y * self.voxel_size, index.z * self.grid_size.z * self.voxel_size)
        self.scene.add_child(grid.game_object)
        self._grids[index] = grid
        self._indices[grid] = index
        # Subscribe to grid.VoxelsChanged event if grid is alive [S1, unofficial]
        self.invoke_grid_added_event()

    def remove_grid(self, index: Vector3i):
        if index not in self._grids: return
        grid = self._grids[index]
        del self._grids[index]
        del self._indices[grid]
        grid.on_voxels_changed = None
        self.scene.remove_child(grid.game_object)
        self.invoke_grid_removed_event()

    # Event invocation stub: sources do not specify implementation [G]
    def invoke_grid_added_event(self): pass
    # Event invocation stub: sources do not specify implementation [G]
    def invoke_grid_removed_event(self): pass
```

**Parameters:**
- `GridSize`: Fixed dimensions of each sub-grid. Defined by the engine configuration [S1, unofficial].
- `VoxelSize`: Physical size of a voxel. Defined by the engine configuration [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Negative Coordinates:** Integer division truncates toward zero in many languages, but grid indices must floor toward negative infinity to correctly map negative global coordinates to their respective sub-grids [S1, unofficial]. The implementation explicitly uses `MathF.Floor` on the float division result [S1, unofficial].
- **Null Grids:** Accessing a voxel in a non-existent grid returns null rather than throwing an exception [G].

## Subtopics

### [GPU Accelerated Sparse Grid Construction](9812-gpu-accelerated-sparse-grid-construction.md)
Optimizes the creation of sparse grids on the GPU. Choose when grid population is the bottleneck and data is generated procedurally on the GPU.

### [IndexGrid](9819-indexgrid.md)
An alternative indexing structure. Choose when a different trade-off between memory overhead and lookup speed is required.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to use:** Not given in the sources. [S1, unofficial]
- **When not to use:** Not given in the sources. [S1, unofficial]

## Background
Originated in the Clunker game engine project, specifically within the `Clunker` namespace [S1, unofficial]. It is part of the engine's voxel rendering and world management system [G]. The implementation is documented in the source code of the Wrecker project [S1, unofficial].

## Sources
[S1] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
