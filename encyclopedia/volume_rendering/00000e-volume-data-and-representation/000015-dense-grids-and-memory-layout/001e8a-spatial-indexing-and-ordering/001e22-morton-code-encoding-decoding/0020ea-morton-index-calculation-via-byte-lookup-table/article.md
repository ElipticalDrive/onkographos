# Morton Index Calculation via Byte-Lookup Table

Also called: Morton Code Encoding (LUT), Morton Code Utility, Morton encoding with LUT

## Overview
This method computes the 3D Morton (Z-order) curve index for voxel coordinates $(x, y, z)$ by using precomputed lookup tables for each byte of the coordinates, avoiding expensive bitwise interleaving operations [S3, unofficial]. It sets itself apart from bitwise manipulation approaches by relying on precomputed static lookup tables to map 8-bit coordinate components directly to their interleaved bit patterns [S1, unofficial].

## How it works
**Inputs:** 3D integer coordinates $(x, y, z)$ [S3, unofficial].
**Outputs:** A Morton code (integer) [S3, unofficial].

**Data Structures:**
*   `morton256_x`, `morton256_y`, `morton256_z`: Precomputed lookup tables [S3, unofficial]. Each table contains exactly 256 entries [S3, unofficial].
*   Entry $i$ in `morton256_x` stores the 3-bit Morton-encoded representation of byte $i$ for the X dimension (interleaved with zeros for Y and Z) [S3, unofficial].
*   Entry $i$ in `morton256_y` stores the 3-bit Morton-encoded representation of byte $i$ for the Y dimension (interleaved with zeros for X and Z) [S3, unofficial].
*   Entry $i$ in `morton256_z` stores the 3-bit Morton-encoded representation of byte $i$ for the Z dimension (interleaved with zeros for X and Y) [S3, unofficial].
*   In the `libmorton` implementation, these are accessed via static inline functions `m3D_e_sLUT` (encoding) and `m3D_d_sLUT` (decoding) [S1, unofficial]. The `morton_type` is `uint16_t` for 16-bit width or `uint32_t` for 32-bit width [S1, unofficial]. The `component_type` is `uint8_t` for 16-bit width or `uint16_t` for 32-bit width [S1, unofficial].

**Parameters:**
*   `AXIS_MAX`: Defines the maximum coordinate value per axis. Value is 32 for 16-bit width, 1024 for 32-bit width [S1, unofficial].

**Steps:**
1.  **General Case (32-bit coordinates, 64-bit Morton code):**
    The input coordinates are processed byte-by-byte from most significant to least significant [S3, unofficial].
    1.  Extract the top 8 bits of each coordinate: `(z >> 16) & 0xFF`, `(y >> 16) & 0xFF`, `(x >> 16) & 0xFF` [S2, S3, unofficial].
    2.  Look up these values in `morton256_z`, `morton256_y`, and `morton256_x` respectively [S3, unofficial].
    3.  Combine the results with bitwise OR to initialize the answer variable [S3, unofficial].
    4.  Shift the answer left by 48 bits [S3, unofficial].
    5.  Extract the middle 8 bits of each coordinate: `(z >> 8) & 0xFF`, `(y >> 8) & 0xFF`, `(x >> 8) & 0xFF` [S3, unofficial].
    6.  Look up these values in the tables and combine with bitwise OR [S3, unofficial].
    7.  Shift the accumulated answer left by 24 bits and bitwise OR with the lookups for the least significant byte to produce the final 64-bit Morton code [S3, unofficial].
    8.  Extract the bottom 8 bits of each coordinate: `(z & 0xFF)`, `(y & 0xFF)`, `(x & 0xFF)` [S3, unofficial].
    9.  Look up these values in the tables and combine with bitwise OR to produce the final 64-bit Morton code [S3, unofficial].

2.  **Optimized Case (Chunked Data, $\le 256^3$ voxels):**
    If the chunk size is limited to $256^3$, the coordinates fit within 8 bits per axis [S3, unofficial]. The calculation is simplified to three lookups [S3, unofficial].
    1.  Look up `morton256_x[uXPos]`, `morton256_y[uYPos]`, and `morton256_z[uZPos]` [S3, unofficial].
    2.  Combine the results with bitwise OR to produce the final index [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed 256-entry tables mapping 8-bit values to interleaved 3-bit patterns for each axis.
morton256_x = [0] * 256  # Precomputed
morton256_y = [0] * 256  # Precomputed
morton256_z = [0] * 256  # Precomputed

def morton_encode_general(x: int, y: int, z: int) -> int:
    """
    Encodes 32-bit coordinates into a 64-bit Morton code using byte-LUT.
    """
    answer = 0
    # Top 8 bits (bits 23-16)
    answer = (morton256_z[(z >> 16) & 0xFF] | 
              morton256_y[(y >> 16) & 0xFF] | 
              morton256_x[(x >> 16) & 0xFF])
    answer = answer << 48 | morton256_z[(z >> 8) & 0xFF] | \
                 morton256_y[(y >> 8) & 0xFF] | \
                 morton256_x[(x >> 8) & 0xFF]
    answer = answer << 24 | morton256_z[z & 0xFF] | \
                 morton256_y[y & 0xFF] | \
                 morton256_x[x & 0xFF]
    return answer

def morton_encode_chunked(uXPos: int, uYPos: int, uZPos: int) -> int:
    """
    Encodes 8-bit coordinates (chunked data <= 256^3) into a Morton index.
    """
    return morton256_x[uXPos] | morton256_y[uYPos] | morton256_z[uZPos]
```

**Edge Cases and Pitfalls:**
*   Creating a lookup table for every possible `unsigned int` value is impractical due to memory size; therefore, the table is limited to 256 entries (one byte) and applied repeatedly [S3, unofficial].

## Subtopics

### [Fast Neighbourhood Access via Delta Lookup Tables](3652-fast-neighbourhood-access-via-delta-lookup-tables.md)
A method to access immediate neighbours of a voxel in Morton-ordered memory without re-encoding coordinates, using precomputed offset tables that map a coordinate component to the memory stride required to reach its neighbour. It solves the performance bottleneck of decoding a Morton index to $(x,y,z)$, modifying coordinates, and re-encoding, by exploiting the property that the Morton index delta $\Delta p$ for a single-axis step depends only on that axis's coordinate value. This distinguishes it from full re-encoding methods, which require decoding and re-encoding coordinates, and from bitwise manipulation approaches by relying on precomputed static lookup tables. See [Fast Neighbourhood Access via Delta Lookup Tables](3652-fast-neighbourhood-access-via-delta-lookup-tables.md).

### Sparse Voxel Octree Morton Code Encoding/Decoding
Encodes/decodes a list of sorted sparse voxel Morton codes into a compact uint8 sparse voxel octree representation, with optional parent-delta attribute encoding [S4, unofficial]. It takes a tensor of sorted Morton codes and a depth parameter, and optionally attributes for delta encoding [S4, unofficial]. This variant is specialized for sparse voxel octrees rather than dense grids [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Compared to linear indexing, computing Morton index via LUT takes ~40% longer [S3, unofficial]. However, for chunk sizes $\le 256^3$, the optimized 3-lookup version is ~1-2% faster than linear indexing [S3, unofficial].
*   **Strengths:** Avoids expensive bitwise operations; slightly faster than linear indexing for small chunks [S3, unofficial].
*   **Limitations:** Slower than linear indexing by ~40% for general cases; requires precomputed tables [S3, unofficial].
*   **When to use:** When bitwise operations are too slow and chunk sizes are small ($\le 256^3$) [S3, unofficial].

## Background
The method was popularized by Jeroen Baert, who conducted extensive tests on the most performant way to determine Morton curve positions from a 3D input position [S3, unofficial]. The conclusion was that using a lookup table is faster than performing a series of bitwise operations, a surprising result given the relative cost of processor cycles vs. memory access on modern hardware [S3, unofficial]. This approach is implemented in libraries such as `libmorton` [S1, unofficial] and used in voxelization pipelines [S2, unofficial].

## Sources
[S1] SeveriSuominen/rapid-svo, https://github.com/SeveriSuominen/rapid-svo, fetched 2026-10-26 (unofficial)
[S2] GitHub - Forceflow/cuda_voxelizer: CUDA Voxelizer to convert polygon ..., https://github.com/Forceflow/cuda_voxelizer, fetched 2026-10-27 (unofficial)
[S3] Implementing Morton ordering for chunked voxel data, http://www.volumesoffun.com/implementing-morton-ordering-for-chunked-voxel-data/index.html, fetched 2026-10-30 (unofficial)
[S4] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
