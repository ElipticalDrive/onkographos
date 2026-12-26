# Voxel World Data Structure
Also called: Hash Grid for Voxel World, HashSet of IVec3

## Overview
The Voxel World Data Structure is a sparse storage method that maps 3D integer coordinates to voxel existence using a `HashSet` of integer vectors to ensure grid alignment [S1, unofficial]. It sets itself apart from dense grid alternatives by storing only occupied voxel positions rather than allocating memory for empty space [S1, unofficial]. This structure supports dynamic insertion and removal of blocks at runtime by toggling voxel existence at the camera's integer grid position [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A floating-point camera position and a set of voxel coordinates [S1, unofficial].
*   **Output:** Geometric primitives (cubes) submitted to the graphics pipeline for rasterization [S1, unofficial].

**Data Structures:**
The core data structure is a `World` object containing a single field:
*   `voxels`: A `HashSet` storing `IVec3` (integer 3D vector) keys, where each key represents the integer grid coordinates $(i, j, k)$ of an occupied voxel [S1, unofficial].

**Steps:**
1.  **Initialization:** Populate the `World` with initial voxel positions by iterating over a range of $x$ and $z$ coordinates and inserting the corresponding `IVec3` into the set [S1, unofficial].
2.  **Camera Alignment:** Convert the floating-point camera position to an integer-based `IVec3` to align with the voxel grid, ensuring interactions target the correct grid cell [S1, unofficial].
3.  **Dynamic Modification:** Check if the integer camera position exists in the `voxels` set, and remove it if present or insert it if absent to toggle voxel existence at runtime [S1, unofficial].
4.  **Rendering:** Iterate over every `IVec3` in the `voxels` set and draw a cube primitive centered at each stored position [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Minimal IVec3 definition for grid coordinates
class IVec3:
    def __init__(self, x: int, y: int, z: int):
        self.x, self.y, self.z = x, y, z
    def __hash__(self): return hash((self.x, self.y, self.z))
    def __eq__(self, other): return isinstance(other, IVec3) and self.x == other.x and self.y == other.y and self.z == other.z

class World:
    def __init__(self):
        self.voxels: set[IVec3] = set()

    def initialize_platform(self, width: int, depth: int):
        for z in range(depth):
            for x in range(width):
                self.voxels.add(IVec3(x, 0, z))

    def toggle_voxel_at_camera(self, camera_pos: tuple[float, float, float]):
        # Convert float position to integer grid coordinates
        voxel_pos = IVec3(int(camera_pos[0]), int(camera_pos[1]), int(camera_pos[2]))
        if voxel_pos in self.voxels:
            self.voxels.remove(voxel_pos)
        else:
            self.voxels.add(voxel_pos)

    def render(self):
        for voxel_pos in self.voxels:
            # Generate a cube primitive centered at voxel_pos and submit it to the graphics pipeline
            pass
```

**Parameters and Edge Cases:**
*   **Grid Alignment:** Using `IVec3` is critical for consistency, ensuring that float-based positions are snapped to the integer grid [S1, unofficial].
*   **Performance Pitfall:** Naively drawing a cube for every voxel by uploading unique vertices per frame causes severe performance degradation as voxel count increases due to high CPU-GPU data transfer overhead [S1, unofficial].

## Subtopics

### [Multi-type Voxel Storage](1104-multi-type-voxel-storage.md)
Extends the parent by mapping coordinates to discrete material identifiers rather than just existence, supporting heterogeneous blocks.

### [Brick-based Sparse Voxel Lookup with Open-Addressing Hash](2587-brick-based-sparse-voxel-lookup-with-open-addressing-hash.md)
Groups active voxels into 8x8x8 bricks with occupancy bitsets for cache-friendly traversal, differing from the flat HashSet.

### [Hash-Map Voxel Storage](5782-hash-map-voxel-storage.md)
Maps coordinates to packed attribute values (color/density) while managing dynamic AABB bounds, focusing on single attribute types per map instance.

## Operating characteristics
*   **Time Complexity:** Insertion and removal are $O(1)$ on average for the `HashSet`, and rendering is $O(V)$ where $V$ is the number of voxels, as every voxel must be iterated and drawn [G].
*   **Memory Complexity:** $O(V)$, storing only occupied voxel coordinates, which is more memory-efficient than dense grids for sparse worlds [G].
*   **Strengths:** Simple implementation and support for dynamic block addition or removal [S1, unofficial].
*   **Limitations:** Poor rendering performance if not combined with instancing or batching, as each voxel requires a separate draw call or significant vertex upload overhead [S1, unofficial].
*   **When to use:** Prototyping or small-scale voxel worlds [S1, unofficial].
*   **When not to use:** Large-scale worlds requiring high frame rates without instancing [S1, unofficial].

## Background
The Voxel World Data Structure using a `HashSet` of `IVec3` is described in the tutorial "Make yourself a Voxel Engine THIS weekend" [S1, unofficial]. It is presented as a foundational step in building a voxel engine, preceding more complex meshing and chunking techniques [S1, unofficial]. The approach emphasizes the importance of integer grid alignment for voxel positions to ensure consistent behavior in dynamic world modification [S1, unofficial].

## Sources
[S1] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
