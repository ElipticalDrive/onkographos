# Voxel Chunk Deserialization

Also called: Chunk Deserialization, Chunk Serialization

## Overview
Voxel Chunk Deserialization reconstructs a voxel chunk's internal state from a binary stream or file, validating its integrity and mapping compressed identifiers to concrete block data [S1, S2, unofficial]. It differs from raw memory copying by explicitly handling structural validation (magic number checks) and semantic mapping (root IDs to block patterns) [S1, unofficial].

## How it works
**Inputs:** A binary stream or file containing the serialized chunk data [S1, unofficial].
**Outputs:** A fully reconstructed `VoxChunk` object containing voxel data, position, and root ID [S1, unofficial].

**Data Structures:**
1.  **`VoxChunk`**: The target object.
    *   Fields: `position` (3D vector), `chunk_size` (3D vector), `max_depth` (integer), `root_id` (integer), `block_id` (integer or reference) [S1, unofficial].
    *   Voxel Data: A contiguous array of `char` with size $N = \text{Chunk::chunk\_size.x} \times \text{Chunk::chunk\_size.y} \times \text{Chunk::chunk\_size.z}$ [S2, unofficial].
2.  **`patterns`**: A hash map mapping root IDs to block IDs and other data [S1, unofficial].
3.  **`leaf_patterns`**: A hash map mapping root IDs to block IDs for leaf nodes [S1, unofficial].

**Numbered Steps:**
1.  Read and validate the VTC magic bytes from the stream [S1, unofficial].
2.  Read the chunk's 3D position ($x, y, z$) as Big-Endian `i32` values [S1, unofficial].
3.  Create a new `VoxChunk` instance initialized with the read position, chunk size, and max depth [S1, unofficial].
4.  Decode the `root_id` from the stream [S1, unofficial].
5.  Look up the `root_id` in `patterns` or `leaf_patterns` to retrieve the corresponding `block_id`, then set it on the chunk [S1, unofficial].
6.  Load the contiguous voxel data array from the stream to complete the chunk [S2, unofficial].

**Formulas:**
*   Voxel array size: $N = \text{Chunk::chunk\_size.x} \times \text{Chunk::chunk\_size.y} \times \text{Chunk::chunk\_size.z}$, where each dimension is an integer specifying the chunk's extent along that axis [S2, unofficial].

**Parameters:**
*   `patterns`: Hash map mapping root IDs to block IDs and other data [S1, unofficial].
*   `leaf_patterns`: Hash map mapping root IDs to block IDs for leaf nodes [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Endianness**: The 3D position is explicitly Big-Endian [S1, unofficial]. The endianness of the `root_id` and voxel data is not specified in the sources [S1, S2, unofficial].
*   **Missing Patterns**: If a `root_id` is not found in either `patterns` or `leaf_patterns`, the lookup fails [S1, unofficial].
*   **Data Size**: The voxel data size is strictly determined by the chunk dimensions [S2, unofficial]. Mismatched chunk sizes between serialization and deserialization will cause buffer overflows or underflows.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

class VoxChunk:
    def __init__(self, position, chunk_size, max_depth):
        self.position = position
        self.chunk_size = chunk_size
        self.max_depth = max_depth
        self.root_id = None
        self.block_id = None
        self.voxel_data = None

def deserialize_chunk(stream, patterns, leaf_patterns):
    # Step 1: Validate Magic Number
    magic = stream.read(3)
    if magic != b'VTC':
        raise ValueError("Invalid magic number")

    # Step 2: Read Position (BigEndian i32)
    x = struct.unpack('>i', stream.read(4))[0]
    y = struct.unpack('>i', stream.read(4))[0]
    z = struct.unpack('>i', stream.read(4))[0]
    position = (x, y, z)

    # Step 3: Initialize Chunk
    # chunk_size and max_depth are not given in the sources
    chunk_size = (8, 8, 8) # Not given in the sources.
    max_depth = 0          # Not given in the sources.
    chunk = VoxChunk(position=position, chunk_size=chunk_size, max_depth=max_depth)

    # Step 4: Decode Root ID
    # Endianness not specified in the sources
    root_id = struct.unpack('>i', stream.read(4))[0]

    # Step 5: Map Block ID
    block_id = None
    if root_id in patterns:
        block_id = patterns[root_id]
    elif root_id in leaf_patterns:
        block_id = leaf_patterns[root_id]
    else:
        raise KeyError(f"Root ID {root_id} not found in patterns or leaf_patterns")

    chunk.root_id = root_id
    chunk.block_id = block_id

    # Step 6: Reconstruct Voxel Data
    voxel_count = chunk.chunk_size[0] * chunk.chunk_size[1] * chunk.chunk_size[2]
    chunk.voxel_data = stream.read(voxel_count)

    return chunk
```

## Operating characteristics
*   **Time Complexity**: $O(N)$ for reading the contiguous voxel data array, where $N$ is the number of voxels, plus $O(1)$ average time for the `root_id` hash map lookup [S1, S2, unofficial].
*   **Memory Complexity**: $O(N)$ to store the contiguous `char` array for voxel data [S2, unofficial].
*   **Strengths**: Explicit binary format with magic number validation ensures structural integrity [S1, unofficial].
*   **Limitations**: Relies on external `patterns` and `leaf_patterns` maps for semantic mapping [S1, unofficial].
*   **When to use**: Persistence and loading of chunk data to and from disk [S2, unofficial].
*   **When not**: Not given in the sources.
*   **Measured performance / Scaling**: Not given in the sources.

## Background
This method is derived from implementations in the `voxelis` and `Voxel_Game` repositories [S1, S2, unofficial]. It is used to save and load chunk voxel data to and from binary files for persistence [S2, unofficial]. The file path format follows `../map_data/<x>.<y>.txt` [S2, unofficial].

## Sources
[S1] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S2] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
