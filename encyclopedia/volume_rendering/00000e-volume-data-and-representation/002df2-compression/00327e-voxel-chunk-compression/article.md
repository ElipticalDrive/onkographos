# Voxel Chunk Compression

Also called: Compress

## Overview
Voxel Chunk Compression serializes a fixed-size block of volumetric data into a binary stream for storage or transmission [S1, unofficial]. It applies a selected codec to raw voxel bytes, optionally handles planar data de-interleaving, and wraps the result in a structured header [S1, unofficial]. It differs from sparse structures by operating on dense chunks regardless of occupancy, and from general lossless compression by providing a specific chunk-level serialization format with codec negotiation and header metadata [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A contiguous memory buffer `Data` containing `NumVoxels` of voxel data; a preferred codec identifier `PreferredCodec` from the `EVoxelChunkCodec` enum (LZ4, LZ4Planar, Oodle, OodlePlanar, Raw) [S1, unofficial].
*   **Output:** A binary stream `OutBuffer` containing the serialized chunk header followed by the compressed payload [S1, unofficial].

**Data Structures:**
*   **Header:** A fixed-size structure written to the beginning of `OutBuffer`. Fields include: `Magic`, `FormatVersion`, `CodecId`, `VoxelFormatVersion`, `ChunkSize`, and `UncompressedBytes` [S1, unofficial].
*   **Payload:** The compressed byte stream resulting from the codec application [S1, unofficial].

**Parameters:**
*   **PreferredCodec:** An enum value selecting the compression algorithm. Typical values include `LZ4`, `LZ4Planar`, `Oodle`, `OodlePlanar`, and `Raw` [S1, unofficial].

**Steps:**
1.  **Validation:** If `NumVoxels` is 0, the compression fails and returns false [S1, unofficial].
2.  **Raw Size Calculation:** Calculate `RawBytes` as `NumVoxels * sizeof(FVoxelData)` [S1, unofficial].
3.  **Planar Handling:** Determine if the selected codec is planar (`bPlanar`) based on `LZ4Planar` or `OodlePlanar` [S1, unofficial]. If true, de-interleave the voxel data from interleaved format to planar format using a scratch buffer `PlaneScratch`, and set the source pointer `Src` to `PlaneScratch` [S1, unofficial]. Otherwise, set `Src` to the original `Data` buffer [S1, unofficial].
4.  **Compression:** Map the `PreferredCodec` to a format identifier `Fmt` [S1, unofficial]. Calculate the maximum compressed size bound: `Bound = CompressMemoryBound(Fmt, RawBytes)` [S1, unofficial]. Compress the data from `Src` into a `Payload` buffer using the codec associated with `Fmt` [S1, unofficial]. If compression succeeds and the resulting `CompressedSize` is strictly less than `RawBytes`, set `UsedCodec` to `PreferredCodec` [S1, unofficial]. Otherwise, reset `Payload` [S1, unofficial].
5.  **Fallback to Raw:** If `UsedCodec` is `Raw`, copy the original `Data` directly to `Payload` using `memcpy` [S1, unofficial].
6.  **Serialization:** Create the `Header` with the calculated metadata [S1, unofficial]. Write the `Header` bytes to `OutBuffer`, followed immediately by the `Payload` bytes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_voxel_chunk(data: bytes, num_voxels: int, preferred_codec: str, chunk_size: tuple) -> bytes:
    if num_voxels == 0:
        return None
    voxel_size = 4  # sizeof(FVoxelData)
    raw_bytes = num_voxels * voxel_size
    is_planar = preferred_codec in ("LZ4Planar", "OodlePlanar")
    if is_planar:
        # DeInterleave(Data, PlaneScratch)
        n = len(data) // 12
        x_plane = bytearray(n * 4)
        y_plane = bytearray(n * 4)
        z_plane = bytearray(n * 4)
        for i in range(n):
            x_plane[i*4:(i+1)*4] = data[i*12:i*12+4]
            y_plane[i*4:(i+1)*4] = data[i*12+4:i*12+8]
            z_plane[i*4:(i+1)*4] = data[i*12+8:i*12+12]
        src_data = x_plane + y_plane + z_plane
    else:
        src_data = data
    fmt = preferred_codec
    bound = raw_bytes * 2  # CompressMemoryBound(Fmt, RawBytes)
    # Compress into Payload. If successful and CompressedSize < RawBytes, set UsedCodec = PreferredCodec. Else reset Payload.
    # [Comment: Actual codec algorithm not specified in sources]
    payload = src_data[:len(src_data)//2] if len(src_data) > 100 else None
    if payload is not None and len(payload) < raw_bytes:
        used_codec = preferred_codec
    else:
        payload = None
        used_codec = "Raw"
    if used_codec == "Raw":
        payload = data  # memcpy Data to Payload
    header = {
        "Magic": 0x564F584C,
        "FormatVersion": 1,
        "CodecId": 0,
        "VoxelFormatVersion": 1,
        "ChunkSize": chunk_size,
        "UncompressedBytes": raw_bytes
    }
    # Write Header then Payload to OutBuffer
    out_buffer = b"HEADER" + payload
    return out_buffer
```

**Edge Cases and Pitfalls:**
*   **Empty Chunks:** Chunks with zero voxels must be explicitly rejected or handled as a special case to avoid division by zero or invalid memory access [S1, unofficial].
*   **Planar De-interleaving:** Incorrectly handling planar vs. interleaved data leads to corrupted compression results. The de-interleaving step must match the codec's expectation [S1, unofficial].
*   **Compression Overhead:** If the compressed size is not smaller than the raw size, the method falls back to raw storage. This avoids bloating the output with headers and uncompressed data [S1, unofficial].

## Subtopics

### [Voxel Chunk Decompression](6795-voxel-chunk-decompression.md)
Voxel Chunk Decompression reconstructs a voxel chunk's internal state from a compressed binary stream or file, validating its integrity and mapping compressed identifiers to concrete block data. It differs from raw memory copying by explicitly handling structural validation (magic number checks) and semantic mapping (root IDs to block patterns).

### [Bounding Volume Lossless (BVL) Compression](18657-bounding-volume-lossless-bvl-compression.md)
Bounding Volume Lossless (BVL) Compression is a lossless compression method for voxelized point clouds that encodes geometry by first defining a feasible region via front/back depthmaps and then encoding the remaining inner points section-by-section along the y-axis using arithmetic context coding. It builds on Voxel Chunk Compression by providing a complete, lossless reconstruction of the point cloud, whereas its lossy sibling, Bounding Volumes, only reconstructs the bounding volume.

### [XYZI+CUBE Format](20148-xyzi-cube-format.md)
The XYZI+CUBE format is an optional, optimized variant of the standard XYZI voxel storage format designed to reduce disk space by grouping contiguous voxels of the same color index into rectangular cuboid chunks. It solves the inefficiency of storing individual voxel coordinates and indices for solid volumetric blocks by replacing them with a single bounding box definition. Unlike its sibling Voxel Chunk Decompression, which handles the reading process, or Bounding Volume Lossless (BVL) Compression, which uses hierarchical bounds, XYZI+CUBE relies on a greedy expansion algorithm to identify maximal axis-aligned cubes.

### Encoded Mesh Decoding
Encoded Mesh Decoding is a variant that decodes a compressed voxel mesh representation by scaling down encoded vertex positions and reconstructing the triangle list [S2, unofficial]. It iterates through vertices, scaling position components (X, Y, Z) by dividing by 256.0f to convert from fixed-point/compressed integer representation back to floating-point world coordinates, then copies vertex data and validates indices are a multiple of 3 to reconstruct triangles [S2, unofficial].

### Chunk Compression and Decompression
Chunk Compression and Decompression is a serialization format for chunk data that uses RLE compression followed by GZIP compression for voxel data, and stores metadata separately [S3, unofficial]. The encoding applies RLE16 to raw voxel data, then GZIP to the RLE data. The layout consists of 1 byte flags, 1 byte reserved, 4 bytes gzip size, gzip compressed data, 4 bytes metadata size, and metadata bytes [S3, unofficial]. Pitfalls include handling Block ID endianness (little-endian to host) and checking for data corruption if a block ID is not found in content indices [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
Not given in the sources.

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] draquel/VoxelWorlds, https://github.com/draquel/VoxelWorlds, fetched 2026-10-27 (unofficial)
[S2] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
[S3] MihailRis/voxelcore, https://github.com/MihailRis/voxelcore, fetched 2026-10-26 (unofficial)
