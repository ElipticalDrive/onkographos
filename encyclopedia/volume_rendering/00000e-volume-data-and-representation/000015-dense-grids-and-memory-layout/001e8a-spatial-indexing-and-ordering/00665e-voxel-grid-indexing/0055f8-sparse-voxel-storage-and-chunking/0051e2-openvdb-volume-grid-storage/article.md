# OpenVDB Volume Grid Storage

## Overview
OpenVDB Volume Grid Storage is a data structure for efficiently storing dense and sparse volume grids as groups of voxels indexed by 3D integer coordinates [S1, unofficial]. It solves the memory inefficiency of storing individual values for every voxel in large grids by employing tiling and active status flags [S1, unofficial]. Unlike sibling methods that may rely on hash maps or flat arrays, OpenVDB uses a multi-level tile hierarchy to represent uniform regions with a single value, making it distinct in its approach to spatial compression for volumetric data [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method processes a volume grid defined by voxel coordinates, tile topology, and a grid transform [S1, unofficial]. It outputs the grid state, enabling value retrieval at specific coordinates [S1, unofficial].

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
1.  **Coordinate Mapping:** Given a global integer coordinate $(x, y, z)$, determine if it falls within an active tile or voxel [S1, unofficial].
2.  **Tile Identification:** Check if the coordinate belongs to a uniform region represented by a tile [S1, unofficial]. If the entire $8 \times 8 \times 8$ block has the same value, store that single value for the tile instead of 512 individual values [S1, unofficial].
3.  **Active Status Check:**
    *   If the tile/voxel is **active**, retrieve the stored value [S1, unofficial].
    *   If the tile/voxel is **inactive**, return the grid’s background value [S1, unofficial].
4.  **Transform Application:** To convert index-space coordinates to object-space, apply the grid transform [S1, unofficial].

**Formulas:**
*   **Object Space Position:**
    $$ P_{object} = P_{index} \times S $$
    Where $S$ is the scale factor per axis [S1, unofficial].
*   **Memory Efficiency:**
    The structure avoids storing $N$ values for $N$ voxels by storing $1$ value for $K$ uniform voxels (where $K=512$ for a small tile) [S1, unofficial].

**Parameters:**
*   **Tile Size:** $8 \times 8 \times 8$ voxels for small tiles [S1, unofficial].
*   **Background Value:** Configurable via "Set Grid Background" [S1, unofficial].
*   **Scale:** Defined in the grid transform [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Storing a value for every voxel individually is not practically possible for detailed grids due to memory requirements [S1, unofficial].
*   **Topology Merging:** When combining multiple grids (e.g., addition), topologies are generally merged, which may increase memory usage if active regions overlap [S1, unofficial].
*   **Inactive Voxels:** Most operations ignore inactive voxels, so queries must handle the background value correctly [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OpenVDBGrid:
    def __init__(self, background_value, scale):
        self.background_value = background_value
        self.scale = scale
        # Dictionary mapping tile coordinates to values
        # Key: (tile_x, tile_y, tile_z)
        # Value: float (uniform value for the 8x8x8 block)
        self.tiles = {}
        # Dictionary mapping voxel coordinates to values
        # Key: (x, y, z)
        # Value: float
        self.voxels = {}

    def set_voxel(self, x, y, z, value):
        """Set a specific voxel value. Marks the voxel as active."""
        self.voxels[(x, y, z)] = value

    def set_tile(self, tile_x, tile_y, tile_z, value):
        """Set a uniform value for an 8x8x8 tile. Marks the tile as active."""
        self.tiles[(tile_x, tile_y, tile_z)] = value

    def get_voxel(self, x, y, z):
        """Retrieve the value of a voxel. Returns background if inactive."""
        # Check if the voxel is in the explicit voxel list
        if (x, y, z) in self.voxels:
            return self.voxels[(x, y, z)]
        
        # Check if the voxel belongs to an active tile
        # Tile coordinates are integer division of voxel coordinates by 8
        tile_x = x // 8
        tile_y = y // 8
        tile_z = z // 8
        
        if (tile_x, tile_y, tile_z) in self.tiles:
            return self.tiles[(tile_x, tile_y, tile_z)]
        
        # If neither, the voxel is inactive
        return self.background_value

    def index_to_object_space(self, x, y, z):
        """Convert index-space coordinate to object-space using the grid transform."""
        # Apply scale from grid transform; location and rotation are applied via standard matrix multiplication [G]
        return (x * self.scale, y * self.scale, z * self.scale)
```

## Subtopics

### Sparse Voxel Grid
Uses a different indexing scheme for sparse data, often relying on hash maps or linear arrays without the hierarchical tiling structure [G].

### Sparse Voxel Chunk Indexing
Employs chunk-based indexing with different block sizes and occupancy tracking mechanisms [G].

### Sparse Chunk Storage (HashMap + 3D Array)
Combines hash maps for chunk location with 3D arrays for intra-chunk storage, differing from OpenVDB's tile hierarchy [G].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ for active voxels/tiles if using hash maps for tile/voxel storage, or $O(\log N)$ if using tree structures for hierarchy traversal [G].
*   **Memory Complexity:** Scales with the number of active tiles and voxels, not the total volume [G]. Uniform regions are stored as single values, significantly reducing memory usage for sparse or uniform data [S1, unofficial].
*   **Strengths:** Efficient storage for sparse and uniform volumetric data; supports arbitrary sampling via transform; easy boolean operations for SDFs [S1, unofficial].
*   **Limitations:** Not efficient for storing highly detailed, non-uniform shapes compared to meshes; topology merging can increase memory usage [S1, unofficial].
*   **When to Use:** Ideal for sparse volumes and uniform regions where tiling compresses data [S1, unofficial].
*   **When Not to Use:** SDF grids are generally a fairly inefficient way to store detailed shapes compared to a mesh, but they make boolean operations with smooth transitions simple [S1, unofficial].

## Background
OpenVDB is an industry-standard library for storing and processing volumetric data [S1, unofficial]. It was developed to address the memory inefficiencies of storing large voxel grids [S1, unofficial]. The structure is widely used in visual effects and animation for storing SDFs and other volumetric data, enabling efficient boolean operations and smooth transitions [S1, unofficial].

## Sources
[S1] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
