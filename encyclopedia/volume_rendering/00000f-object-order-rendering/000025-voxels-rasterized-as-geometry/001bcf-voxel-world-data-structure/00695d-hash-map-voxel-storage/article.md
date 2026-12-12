# Hash-Map Voxel Storage

Also called: Sparse Dictionary Voxel Storage, Sparse Voxel Storage, Voxel Grid Storage, VoxelData, VoxelGrid (Dictionary Implementation)

## Overview
Hash-Map Voxel Storage is a sparse data structure that maps 3D integer coordinates to voxel attributes (such as color or density) using a hash table, ensuring grid alignment while avoiding the memory overhead of dense grids [S1, S2, unofficial]. It differs from its parent [Voxel World Data Structure](1101-voxel-world-data-structure.md) by explicitly managing dynamic AABB bounds and storing packed attribute values, and from siblings like [Multi-type Voxel Storage](1104-multi-type-voxel-storage.md) by focusing on a single attribute type per map instance [S1, S2, unofficial].

## How it works
**Inputs:** A sequence of voxel updates, each consisting of integer coordinates $(x, y, z)$ and an attribute value (e.g., color) [S2, unofficial].
**Outputs:** A hash map data structure containing the voxel data and dynamic axis-aligned bounding box (AABB) bounds [S1, S2, unofficial].

**Data Structures:**
1.  **Voxel Data Map:** A hash map where keys are 3D integer coordinates and values are packed 32-bit integers [S1, S2, unofficial].
    *   **Key Layout:** The coordinates $(x, y, z)$ are stored as a tuple or packed into a single integer key [S1, S2, unofficial].
    *   **Value Layout:** A 32-bit integer representing the attribute, packed as BGR + Alpha (8 bits per channel) [S1, unofficial].
2.  **Bounds:** Two 3D vectors, `_min_bounds` and `_max_bounds`, tracking the extent of the stored voxels [S2, unofficial].
3.  **Metadata:** `count` (integer, number of voxels), and `width`, `height`, `depth` (integers, derived from bounds to track grid dimensions) [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Create an empty hash map `_voxels` [S1, S2, unofficial]. Initialize `_min_bounds` and `_max_bounds` to `None` [G]. Set `count` to 0 [S1, unofficial].
2.  **Update Voxel:** When setting a voxel at $(x, y, z)$ with value $v$: Form a key $K$ from the coordinates $(x, y, z)$ [S1, S2, unofficial]. Pack the value $v$ into a 32-bit integer $V$ (BGR + Alpha) [S1, unofficial]. Insert or update the entry $(K, V)$ in `_voxels` [S1, S2, unofficial]. Increment `count` if the key was new [S1, unofficial]. Update bounds by calling `_update_bounds(x, y, z)` [S2, unofficial].
3.  **Update Bounds Logic:** If `_voxels` is empty, set `_min_bounds = (x, y, z)` and `_max_bounds = (x+1, y+1, z+1)` [S2, unofficial]. Otherwise, update `_min_bounds` component-wise: $min_i = \min(min_i, x)$ for $i \in \{x, y, z\}$ [S2, unofficial]. Update `_max_bounds` component-wise: $max_i = \max(max_i, x+1)$ for $i \in \{x, y, z\}$ [S2, unofficial].
4.  **Query:** To retrieve a voxel at $(x, y, z)$, compute key $K$ and look it up in `_voxels` [S2, unofficial]. If $K$ is not present, the voxel is empty/transparent [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VoxelGrid:
    def __init__(self):
        self._voxels = {}  # Hash map: coordinate key -> packed 32-bit int [S1, S2, unofficial]
        self._min_bounds = None  # Initialized to None [G]
        self._max_bounds = None  # Initialized to None [G]
        self.count = 0  # Tracks number of voxels [S1, unofficial]

    def set_voxel(self, x: int, y: int, z: int, color: tuple[int, int, int, int]) -> None:
        key = (x, y, z)  # Form key from coordinates [S1, S2, unofficial]
        b, g, r, a = color
        value = (a << 24) | (b << 16) | (g << 8) | r  # BGR + Alpha packing [S1, unofficial]
        if key not in self._voxels:
            self.count += 1  # Increment count for new keys [S1, unofficial]
        self._voxels[key] = value  # Insert or update entry [S1, S2, unofficial]
        self._update_bounds(x, y, z)  # Update bounds [S2, unofficial]

    def _update_bounds(self, x: int, y: int, z: int) -> None:
        if self._min_bounds is None:  # First voxel added [S2, unofficial]
            self._min_bounds = (x, y, z)
            self._max_bounds = (x + 1, y + 1, z + 1)
        else:  # Subsequent voxels [S2, unofficial]
            self._min_bounds = (
                min(self._min_bounds[0], x),
                min(self._min_bounds[1], y),
                min(self._min_bounds[2], z)
            )
            self._max_bounds = (
                max(self._max_bounds[0], x + 1),
                max(self._max_bounds[1], y + 1),
                max(self._max_bounds[2], z + 1)
            )

    def get_voxel(self, x: int, y: int, z: int) -> int | None:
        return self._voxels.get((x, y, z), None)  # Query lookup [S2, unofficial]
```

**Parameters:**
*   **Hash Map Implementation:** Not specified in the sources [G].
*   **Coordinate Packing:** 32-bit integer packing with BGR channels and an alpha channel [S1, unofficial].
*   **Measured Performance:** Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Bounds Accuracy:** The bounds are updated incrementally and do not automatically shrink when voxels are removed, which may lead to inaccurate culling [S2, unofficial].
*   **Missing Keys:** Absence of a key in the hash map implies empty space, which is efficient for sparse data but requires careful handling during traversal [S2, unofficial].

## Subtopics

### [Voxel Table Registry](10960-voxel-table-registry.md)
The Voxel Table Registry is a centralized lookup structure providing $O(1)$ access to voxel definitions by unique identifier and internal name. It manages voxel definitions, supporting loading from a ScriptableObject database or falling back to hardcoded definitions. It differs from sibling hash-grid storage methods by focusing on semantic definition management rather than spatial coordinate mapping [G].

### [Voxel Hash Chunk Map](12207-voxel-hash-chunk-map.md)
The Voxel Hash Chunk Map (voxlvoxl) is a sparse 3D point cloud representation that partitions space into independent, hash-addressed cubic chunks to mitigate memory overhead for large-scale maps. Unlike sibling structures like Rolling Bonxai that enforce a fixed 3x3x3 active window, voxlvoxl uses a hash function for chunk indexing, allowing unlimited degrees of freedom for dynamic summoning and dismissing of regions.

### [Voxel Hash for Gaussian Splat Indexing](12601-voxel-hash-for-gaussian-splat-indexing.md)
Voxel Hash is a sparse data structure that maps each 3D Gaussian Splat to the voxel cell containing its center $\mu$, enabling efficient lookup of splats within specific voxel regions for operations like carving or stacking. It differs from sibling structures by maintaining a direct bidirectional mapping between splat indices and voxel keys, allowing for rapid identification of splats to remove or modify within a target voxel.

### Online Random Access
Online Random Access is a variant of NeuralVDB that supports direct random access to values from in-memory data without full reconstruction, balancing memory footprint and access time for real-time applications [S3]. It uses standard accelerated random access techniques (levels {3, 2, 1}) to determine if a query point maps to a tile or a voxel (level 0) [S3]. If the query maps to a tile, it returns the value explicitly encoded in the standard VDB structure; if it maps to a voxel (level 0), it predicts the value using a regressor [S3]. The configuration is [Hash, 5, 4, NN(3)] [S3]. This variant has the same performance characteristics as a standard VDB tree, except leaf values require additional regression, and its memory footprint is an order of magnitude smaller than [Hash, 5, 4, 3] [S3]. It can be trivially reconstructed from [Hash, 5, NN(4), NN(3)] by leaving the voxel regressor unchanged, acting as a pre-cached representation [S3].

## Operating characteristics
*   **Time Complexity:** Lookup and insertion are $O(1)$ on average for hash map operations [S1, S2, unofficial]. Bounds update is $O(1)$ [S2, unofficial].
*   **Memory Complexity:** Proportional to the number of non-empty voxels, $O(N)$, where $N$ is the count of stored voxels [S1, S2, unofficial].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Efficient memory usage for sparse data; simple implementation; fast random access to individual voxels [S1, S2, unofficial].
*   **Limitations:** Bounds are not automatically shrunk on deletion; hash collisions may impact performance; no inherent spatial coherence for traversal (unlike tree-based structures) [S1, S2, unofficial].
*   **When to Use:** Suitable for sparse voxel data where random access is frequent and memory is constrained [S1, S2, unofficial].
*   **When Not to Use:** Unsuitable for dense volumes or when efficient spatial traversal (e.g., ray marching) is required without additional acceleration structures [S1, S2, unofficial].

## Background
It is implemented in various open-source projects such as `AfterHumanDeclined` and `NaxelEditor` [S1, S2, unofficial]. The concept of using hash maps for sparse voxel storage is well-established in computer graphics for managing large, sparse 3D datasets efficiently [S1, S2, unofficial].

## Sources
[S1] nustxujun/AfterHumanDeclined, https://github.com/nustxujun/AfterHumanDeclined, fetched 2026-10-26 (unofficial)
[S2] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S3] NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks, https://www.emergentmind.com/papers/2208.04448, fetched 2026-10-27
