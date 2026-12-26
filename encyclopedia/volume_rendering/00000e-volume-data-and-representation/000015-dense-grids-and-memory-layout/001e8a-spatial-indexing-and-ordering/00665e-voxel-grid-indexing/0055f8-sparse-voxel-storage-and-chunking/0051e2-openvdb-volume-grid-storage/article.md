# OpenVDB Volume Grid Storage

## Overview
OpenVDB Volume Grid Storage is a data structure for efficiently storing dense and sparse volume grids as groups of voxels indexed by 3D integer coordinates [S1, unofficial]. It solves the memory inefficiency of storing individual values for every voxel in large grids by employing tiling and active status flags [S1, unofficial]. Unlike sibling methods that may rely on hash maps or flat arrays, OpenVDB uses a multi-level tile hierarchy to represent uniform regions with a single value, making it distinct in its approach to spatial compression for volumetric data [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method processes a volume grid defined by voxel coordinates, tile topology, and a grid transform [S1, unofficial]. It outputs discrete voxel values at queried coordinates [G].

**Data Structures:**
The grid is defined by the following components:
1.  **Voxel Index:** Each voxel is identified by a 3D integer coordinate $(x, y, z)$ [S1, unofficial]. The coordinate $(0, 0, 0)$ represents the center voxel, and $(1, 0, 0)$ represents the voxel to its right [S1, unofficial].
2.  **Grid Transform:** A transformation matrix (location, rotation, and scale) maps index-space coordinates to object-space positions [S1, unofficial]. For example, a scale of $0.1$ means each voxel is $0.1$ units large; voxel $(5, 0, 0)$ corresponds to object-space position $(0.5, 0, 0)$ [S1, unofficial].
3.  **Tile Hierarchy:**
    *   **Small Tile:** A block of $8 \times 8 \times 8$ voxels [S1, unofficial].
    *   **Large Tile:** A block of $16 \times 16 \times 16$ small tiles (less common) [S1, unofficial].
4.  **Active Status:** Each voxel and tile has an active status [S1, unofficial].
    *   **Active:** The voxel/tile stores a specific value [S1, unofficial].
    *   **Inactive:** The voxel/tile uses the grid’s background value [S1, unofficial].

**Numbered Steps for Storage and Retrieval:**
1.  **Coordinate Decomposition:** Decompose global index $(x, y, z)$ into tile coordinates and local offsets using integer division and modulo [G].
2.  **Tile Lookup:** Query the global index structure for the corresponding tile [G]. If an active tile exists, return its stored uniform value [S1, unofficial].
3.  **Voxel Lookup:** If no active tile covers the coordinate, query the leaf level for an active voxel [G]. Return its stored value if active [S1, unofficial].
4.  **Background Fallback:** If neither tile nor voxel is active, return the configured background value [S1, unofficial].
5.  **Transform Application:** Apply the grid transform to convert index-space coordinates to object-space positions [S1, unofficial].

**Formulas:**
*   **Tile Coordinates:** $t_x = \lfloor x / 8 \rfloor, \quad t_y = \lfloor y / 8 \rfloor, \quad t_z = \lfloor z / 8 \rfloor$ [G].
*   **Object Space Position:** $\mathbf{p}_{\text{object}} = \mathbf{T} \cdot \mathbf{p}_{\text{index}}$, where $\mathbf{T}$ is the $4 \times 4$ transform matrix containing location, rotation, and scale [S1, unofficial].
*   **Memory Compression:** A uniform tile stores $1$ value instead of $512$ for an $8 \times 8 \times 8$ block [S1, unofficial].

**Parameters:**
*   **Small Tile Size:** $8 \times 8 \times 8$ voxels [S1, unofficial].
*   **Large Tile Size:** $16 \times 16 \times 16$ small tiles [S1, unofficial].
*   **Background Value:** User-configurable default for inactive regions [S1, unofficial].
*   **Grid Scale:** Physical size per voxel axis, defined in the transform [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Storing individual values for all voxels is impractical for detailed grids [S1, unofficial].
*   **Topology Merging:** Operations combining grids (e.g., addition) generally merge topologies, potentially increasing memory if active regions overlap [S1, unofficial].
*   **Inactive Handling:** Most operations ignore inactive voxels, requiring explicit background value handling during queries [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OpenVDBGrid:
    def __init__(self, background_value, transform_matrix):
        self.background_value = background_value
        self.transform = transform_matrix
        self.tiles = {}  # Maps (tx, ty, tz) to uniform value
        self.voxels = {} # Maps (x, y, z) to value

    def set_tile(self, tx, ty, tz, value):
        """Set a uniform value for an 8x8x8 tile."""
        self.tiles[(tx, ty, tz)] = value

    def set_voxel(self, x, y, z, value):
        """Set a specific voxel value."""
        self.voxels[(x, y, z)] = value

    def get_value(self, x, y, z):
        """Retrieve the value of a voxel. Returns background if inactive."""
        # Check tile level first (8x8x8 blocks)
        tx, ty, tz = x // 8, y // 8, z // 8
        if (tx, ty, tz) in self.tiles:
            return self.tiles[(tx, ty, tz)]
        # Check voxel level
        if (x, y, z) in self.voxels:
            return self.voxels[(x, y, z)]
        # Fallback to background
        return self.background_value

    def index_to_object_space(self, x, y, z):
        """Convert index-space coordinate to object-space using the grid transform."""
        # Apply 4x4 transform matrix to homogeneous coordinate
        p = [x, y, z, 1.0]
        result = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            for j in range(4):
                result[i] += self.transform[i][j] * p[j]
        return (result[0], result[1], result[2])
```

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ for active voxels/tiles with hash-based global indexing, or $O(\log N)$ with tree-based indexing [G].
*   **Memory Complexity:** Scales with active tiles and voxels rather than total volume [G]. Uniform regions compress to single values, significantly reducing memory for sparse data [S1, unofficial].
*   **Strengths:** Efficient storage for sparse and uniform volumes; supports arbitrary sampling via transform; simplifies boolean operations for SDFs [S1, unofficial].
*   **Limitations:** Inefficient for highly detailed, non-uniform shapes compared to meshes; topology merging increases memory overhead [S1, unofficial].
*   **When to Use:** Sparse volumes and uniform regions where tiling provides compression [S1, unofficial].
*   **When Not to Use:** Highly detailed shapes where mesh representation is more efficient, though SDF grids remain useful for smooth boolean transitions [S1, unofficial].

## Background
OpenVDB is an industry-standard library for storing and processing volumetric data [S1, unofficial]. It was developed to address the memory inefficiencies of storing large voxel grids [S1, unofficial]. The structure is widely used in visual effects and animation for storing SDFs and other volumetric data, enabling efficient boolean operations and smooth transitions [S1, unofficial].

## Sources
[S1] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
