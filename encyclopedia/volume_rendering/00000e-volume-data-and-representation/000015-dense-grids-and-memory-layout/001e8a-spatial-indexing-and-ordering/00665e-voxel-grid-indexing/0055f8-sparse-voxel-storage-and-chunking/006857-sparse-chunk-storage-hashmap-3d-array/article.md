# Sparse Chunk Storage (HashMap + 3D Array)
Also called: HashMap + 3D Array

## Overview
This method stores voxel data in a two-level hierarchy: a global hash map maps 3D chunk coordinates to local 3D arrays (chunks), enabling sparse, unbounded storage with fast local access [S1, unofficial].

## How it works
**Inputs:** Global 3D integer coordinates $(x, y, z)$ of the voxel to access or modify [S1, unofficial].
**Outputs:** Reference to the voxel data or a null/empty indicator if the chunk does not exist [S1, unofficial].

**Data Structures:**
1.  **Global Storage:** A hash map `chunks` mapping `Vector3int32` (chunk coordinates) to `Chunk` objects [S1, unofficial].
2.  **Chunk:** A contiguous 3D array (called a "box") of size $C_x \times C_y \times C_z$ [S1, unofficial].
    *   **Layout:** Linear memory layout. The offset for local coordinates $(lx, ly, lz)$ within a chunk of size $(C_x, C_y, C_z)$ is calculated as:
        $$ \text{offset} = (lz \cdot C_y + ly) \cdot C_x + lx $$
    *   **Voxel Size:** 2 bytes per voxel [S1, unofficial].
    *   **Mipmaps:** Optional downsampled versions of the chunk (e.g., $16^3, 8^3, 4^3$) stored within the same chunk structure for hierarchical access [S1, unofficial].

**Steps:**
1.  **Chunk Coordinate Calculation:** Given global $(x, y, z)$ and chunk size $(C_x, C_y, C_z)$, compute chunk coordinates:
    $$ cx = \lfloor x / C_x \rfloor, \quad cy = \lfloor y / C_y \rfloor, \quad cz = \lfloor z / C_z \rfloor $$
2.  **Hash Map Lookup:** Query `chunks` with key $(cx, cy, cz)$ [S1, unofficial].
    *   If the key is not present, the voxel is empty (or the chunk is not loaded) [S1, unofficial].
    *   If present, retrieve the `Chunk` object [S1, unofficial].
3.  **Local Offset Calculation:** Compute local coordinates:
    $$ lx = x \bmod C_x, \quad ly = y \bmod C_y, \quad lz = z \bmod C_z $$
    Compute linear offset using the formula above [S1, unofficial].
4.  **Access:** Read or write the data at the computed offset in the chunk's linear array [S1, unofficial].

**Parameters:**
*   **Chunk Size:** Default is $32 \times 32 \times 32$ voxels, occupying 64 KB per chunk (32^3 * 2 bytes) [S1, unofficial].
*   **Variations:** Different engine subsystems use different sizes:
    *   Storage: $32^3$ [S1, unofficial].
    *   Network (initial replication): $16^3$ [S1, unofficial].
    *   Network (updates): $4^3$ [S1, unofficial].
    *   Physics: $8^3$ [S1, unofficial].
    *   Rendering: Initially $32 \times 16 \times 32$, later scaled from $16^3$ to $256^3$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hash Map Performance:** Hash map lookups are $O(1)$ average but depend on hash function quality and collision handling [G].
*   **Memory Fragmentation:** Dynamic allocation of chunks may lead to fragmentation [G].
*   **Precision:** Integer division and modulo operations are exact for integer coordinates [G].
*   **Row Access Optimization:** For inner loops iterating over rows, a helper function `readRow(int y, int z)` can return a pointer to the start of the row, avoiding two integer multiplications per voxel [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Chunk:
    def __init__(self, size_x, size_y, size_z):
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = size_z
        # Linear array of voxels, size = size_x * size_y * size_z
        self.data = [0] * (size_x * size_y * size_z)

    def get_offset(self, lx, ly, lz):
        return (lz * self.size_y + ly) * self.size_x + lx

    def read_row(self, y, z):
        """Returns index to the start of the row at local y, z."""
        return self.get_offset(0, y, z)

class VoxelGrid:
    def __init__(self, chunk_size_x=32, chunk_size_y=32, chunk_size_z=32):
        self.chunk_size_x = chunk_size_x
        self.chunk_size_y = chunk_size_y
        self.chunk_size_z = chunk_size_z
        self.chunks = {}  # HashMap<Vector3int32, Chunk>

    def _get_chunk_key(self, x, y, z):
        return (x // self.chunk_size_x, y // self.chunk_size_y, z // self.chunk_size_z)

    def _get_local_coords(self, x, y, z):
        return (x % self.chunk_size_x, y % self.chunk_size_y, z % self.chunk_size_z)

    def read(self, x, y, z):
        key = self._get_chunk_key(x, y, z)
        if key not in self.chunks:
            return None  # Chunk not loaded or empty
        chunk = self.chunks[key]
        lx, ly, lz = self._get_local_coords(x, y, z)
        offset = chunk.get_offset(lx, ly, lz)
        return chunk.data[offset]

    def write(self, x, y, z, value):
        key = self._get_chunk_key(x, y, z)
        if key not in self.chunks:
            # Create new chunk if not present
            self.chunks[key] = Chunk(self.chunk_size_x, self.chunk_size_y, self.chunk_size_z)
        chunk = self.chunks[key]
        lx, ly, lz = self._get_local_coords(x, y, z)
        offset = chunk.get_offset(lx, ly, lz)
        chunk.data[offset] = value
```

## Subtopics

### Optimized Row Access
A variant optimization where a function `readRow(int y, int z)` is provided to return a pointer to the start of a row in the chunk's linear array [S1, unofficial]. This avoids computing the full 3D offset (requiring two multiplications) for every voxel in a row iteration, significantly speeding up row-wise access patterns [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ average case due to hash map [G]. Local access is $O(1)$ [G].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of active voxels, plus overhead for hash map entries and chunk headers [G]. Each chunk has fixed overhead (e.g., 64 KB for $32^3$) regardless of occupancy [S1, unofficial].
*   **Performance:** Fast for random access within loaded chunks [S1, unofficial]. Memory locality is good within a chunk but poor across chunks [G].
*   **Strengths:** Simple to implement, supports unbounded space, easy to adjust sparseness vs locality via chunk size [S1, unofficial].
*   **Limitations:** Hash map overhead, potential memory fragmentation [G].
*   **When to use:** When random access to sparse, unbounded voxel data is required, and chunk sizes can be tuned per subsystem [S1, unofficial].
*   **When not to use:** When hierarchical traversal is frequent (use [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md)) or when memory overhead of fixed chunks is prohibitive for very sparse data [G].

## Background
The approach was adopted across various engine subsystems (storage, network, physics, rendering) with varying chunk sizes to optimize for specific workloads [S1, unofficial]. It was chosen for its simplicity and ability to trade sparseness for locality [S1, unofficial].

## Sources
[S1] Voxel terrain: storage, https://zeux.io/2017/03/27/voxel-terrain-storage/, fetched 2026-10-29 (unofficial)
