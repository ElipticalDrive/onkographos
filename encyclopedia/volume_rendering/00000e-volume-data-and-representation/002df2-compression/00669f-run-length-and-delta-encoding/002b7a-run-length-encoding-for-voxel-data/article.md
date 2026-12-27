# Run-Length Encoding for Voxel Data

Also called: Run Length Coding, Run-Length Encoding (RLE), Run-Length Encoding (RLE) for Volumes, 行程编码

## Overview
Run-Length Encoding (RLE) is a lossless compression technique that exploits spatial coherence in voxel data by representing consecutive identical voxels as a single value and a count [S1][S2, unofficial]. It solves the problem of high memory usage and bandwidth consumption for sparse or homogeneous volumes, such as medical datasets or terrain, by enabling rays to skip entire homogeneous regions in a single operation [S1][S2, unofficial]. Builds on [Run-Length and Delta Encoding](19664-run-length-and-delta-encoding.md), it sets itself apart from its siblings by being a 1D sequential compression method, whereas variants like [Chunk Serialization with RLE](5162-chunk-serialization-with-rle.md) add lazy loading, and [Columnar Run-Length Encoding for Voxel Terrain](12648-columnar-run-length-encoding-for-voxel-terrain.md) restricts compression to vertical columns. [G]

## How it works
**Inputs and Outputs:**
- Input: A 1D array or stream of voxel values (e.g., `uint8` or `uint16` material IDs or densities).
- Output: A compressed stream of `(count, value)` pairs.

**Data Structures:**
The compressed data is stored as a sequence of alternating `(count, value)` pairs [S4, unofficial]. The layout depends on the data type and count limits:
- **Standard RLE:** Both elements are stored as separate elements of the same type (e.g., `uint16` count, `uint16` value) [S4, S10, unofficial].
- **Boolean RLE:** A single signed byte per run [S4, unofficial]. The sign indicates the boolean value (negative for `true`, positive for `false`), and the magnitude is the count [S4, unofficial].
- **Material RLE:** For terrain, a header byte may indicate the number of runs, followed by `(material_type, run_length)` pairs [S11, unofficial].

**Parameters:**
- `N`: Total number of voxels in the input stream [S14, unofficial].
- `MAX_COUNT`: Maximum run length supported by the count type (e.g., 32767 for `short`, 127 for `byte`) [S4, unofficial]. For disk storage variants, runs may be capped at 256 voxels, stored as `count-1` in a byte [S20, unofficial].
- `bufsize`: I/O buffer size, typically 65536 bytes [S14, unofficial].

**Steps:**

1. **Encoding:**
   Iterate through the input voxel data. Maintain a `current_value` and a `count` [S10, unofficial].
   - If the current voxel equals `current_value`, increment `count` [S10, unofficial].
   - If `count` reaches `MAX_COUNT` or the next voxel differs:
     - Store the pair `(count, current_value)` in the output buffer [S4, unofficial].
     - Reset `count` to 1.
     - Update `current_value` to the new voxel [S10, unofficial].
   - Handle the final run after the loop ends [S10, unofficial].

2. **Decoding:**
   Iterate through the compressed stream in steps of 2 (for standard RLE) [S10, unofficial].
   - Read `count` and `value`.
   - Write `value` to the output array `count` times [S4, unofficial].
   - Validate `count <= N` to prevent buffer overflow [S14, unofficial].

3. **Ray Traversal (Optional Optimization):**
   During volume rendering, the ray intersects the RLE data [S1].
   - Decode runs intersected by the ray.
   - If a run is transparent/empty, skip it entirely (jump over the run length) [S1].
   - Stop when an opaque run is encountered [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_rle(voxel_data: list[int], max_count: int = 255) -> list[tuple[int, int]]:
    """
    Encodes a list of voxel values using Run-Length Encoding.
    Returns a list of (count, value) tuples.
    """
    if not voxel_data:
        return []

    encoded = []
    current_value = voxel_data[0]
    count = 1

    for i in range(1, len(voxel_data)):
        if voxel_data[i] == current_value:
            if count < max_count:
                count += 1
            else:
                # Max count reached, flush and start new run
                encoded.append((count, current_value))
                count = 1
                current_value = voxel_data[i]
        else:
            # Value changed, flush previous run
            encoded.append((count, current_value))
            count = 1
            current_value = voxel_data[i]

    # Append the final run
    encoded.append((count, current_value))
    return encoded

def decode_rle(encoded: list[tuple[int, int]]) -> list[int]:
    """
    Decodes a list of (count, value) tuples back into voxel data.
    """
    decoded = []
    for count, value in encoded:
        # Extend the list with 'value' repeated 'count' times
        decoded.extend([value] * count)
    return decoded

def traverse_rle_ray(rle_data: list[tuple[int, int]], ray_start: int, ray_end: int) -> list[tuple[int, int]]:
    """
    Simulates ray traversal by skipping transparent runs.
    Assumes rle_data is a 1D representation of the ray's path.
    Returns runs that are opaque or intersect the ray segment.
    """
    intersected_runs = []
    current_pos = 0
    
    for count, value in rle_data:
        run_start = current_pos
        run_end = current_pos + count
        
        # Check if this run intersects with the ray segment [ray_start, ray_end]
        if run_end > ray_start and run_start < ray_end:
            # In a real renderer, 'value' would be checked for opacity
            # Here we assume all runs are relevant for the example
            intersected_runs.append((count, value))
        
        current_pos = run_end
        
        # Optimization: If we passed the ray end, stop
        if run_start >= ray_end:
            break
            
    return intersected_runs
```

**Edge Cases and Pitfalls:**
- **Expansion:** In worst-case scenarios where every voxel differs from its neighbor, RLE doubles the storage size (count + value) [S11, S9, unofficial].
- **Small Chunks:** RLE is ineffective for small chunks (e.g., 8x8x8) because the overhead of count bytes outweighs compression benefits [S11, unofficial].
- **Buffer Overflow/Underflow:** During decoding, if `count > N` (remaining voxels), it indicates corruption; if `N > 0` after EOF, the file is truncated [S14, unofficial].
- **Single-Axis Limitation:** Standard RLE is 1D [S13, unofficial]. Applying it along a single axis (e.g., Y) causes traversal issues for rays at non-optimal angles [S13, unofficial].

## Subtopics

### [Chunk Serialization with RLE](5162-chunk-serialization-with-rle.md)
Memory management strategy for voxel chunks that stores data in RLE when idle and decompresses on write, reverting to null if empty. Sets itself apart by integrating lazy loading and automatic memory reclamation. Choose when memory consumption in large voxel worlds is a concern.

### [Window-Length Encoding](6788-window-length-encoding.md)
Uses fixed-length counters for run lengths based on an expected run length $m$. Sets itself apart by simplifying implementation but wasting efficiency if $m$ is not a power of 2. Choose for intermediate image compression where predictable run lengths exist.

### [Run-length and palette-compressed bricks](7096-run-length-and-palette-compressed-bricks.md)
Combines RLE with local palettes and bit-packed indices for fixed-size sections. Sets itself apart from pure RLE by supporting GPU random access and arbitrary 3D edits. Choose when random access performance is critical.

### [DCx Voxel Configuration Encoding](9332-dcx-voxel-configuration-encoding.md)
Maps 256 binary occupancy patterns of 8 voxels to 17 equivalence classes for isosurface extraction. Sets itself apart by exploiting geometric symmetry and topological constraints rather than compressing sequential data values. Choose for Dual Contouring over Expanded Cubes frameworks.

### [Columnar Run-Length Encoding for Voxel Terrain](12648-columnar-run-length-encoding-for-voxel-terrain.md)
Compresses vertical columns (Y-axis) only, treating terrain as a 2D planar problem. Sets itself apart from full 3D spatial subdivision methods by performing 1D compression along the y-axis. Choose for voxel terrain to reduce geometry overhead.

### [Run-Length Encoding for Volume Compositing](20009-run-length-encoding-for-volume-compositing.md)
Accelerates volume compositing by compressing non-blank pixels in the 2D image plane. Sets itself apart from standard RLE by operating on the image plane during compositing rather than raw voxel data. Choose for parallel surface rendering with transparent volumes.

### Y-axis Voxel Column Compression
Compresses voxel chunk data by storing only the lowest Y coordinate for each contiguous block ID along each X-Z column, reducing bandwidth for transmission [S16, unofficial]. It iterates over X and Z, tracking the `LowestSimilarBlockColor` [S16, unofficial]. If the color changes, it stores the new color and its Y position [S16, unofficial]. An air block (0) is added at the top of the column to mark the end and prevent decompression table overflow [S16, unofficial]. Pitfalls include non-deterministic iteration order in some languages (e.g., Lua's `pairs()`) causing voids, and missing boundary markers causing infinite loops [S16, unofficial]. It reduces a 16x32x16 chunk from 16.25KB to under 2KB [S16, unofficial].

### Run-Length Encoding for Material Indices
A lossless entropy encoding technique applied to numerical material index arrays to exploit repetition of solid and empty indices [S17]. It identifies runs, counts occurrences, and replaces them with `(d, n)` pairs [S17]. Run-lengths are stored as 32-bit unsigned integers [S17]. If a set contains only solid material indices, it outputs one index and one total count; empty sets are discarded [S17].

### Sparse Voxel Grid Packing
Converts a dense density grid tensor into a compressed bitfield by thresholding values [S18, unofficial]. Each bit represents whether a voxel's density exceeds a `density_threshold` [S18, unofficial].

### Run-Length Encoding for Gaussian Data
Organizes unstructured 3D Gaussians by sorting them according to quantized indices and storing them using RLE [S19].

### Voxel Disk Encoding (RLE + Material/Occupancy Optimization)
A byte-oriented encoding scheme for disk storage that uses RLE and optimizes for solid (occupancy=1) and air (occupancy=0) voxels before LZ4 compression [S20, unofficial]. Structure per run: 1 lead byte (6 bits material, 1 bit 'needs occupancy', 1 bit 'run length > 1') [S20, unofficial]. If 'needs occupancy' is set, 1 byte for occupancy [S20, unofficial]. If 'run length > 1' is set, 1 byte for run length (count-1). Max run length is 256 voxels [S20, unofficial]. Compression ratio is 2x to 30x, best case 64KB chunk to 256 bytes [S20, unofficial].

## Operating characteristics
- **Time Complexity:** Encoding and decoding are $O(N)$, where $N$ is the number of voxels. Traversal is $O(R)$, where $R$ is the number of runs intersected by the ray [S1][S10, unofficial].
- **Memory Complexity:** Compressed size is $O(R)$, where $R$ is the number of runs. In the worst case (no runs), size is $2N$ (count + value) [S11, unofficial].
- **Performance:** Effective for homogeneous or sparse data. In simulated fluid dynamics, compression ratios exceed 10:1, and rendering times are reduced by 5-15 times relative to naive traversal [S1]. In medical datasets, file sizes are reduced by factors of 10-100 [S2, unofficial].
- **Strengths:** Fast, simple, lossless, enables ray skipping [S1][S11, unofficial].
- **Limitations:** Ineffective for complex shapes with small uniform regions [S9, unofficial]. Can be ineffective for data with very long sequences of identical values [S12, unofficial]. Single-axis RLE causes traversal issues from non-optimal angles [S13, unofficial]. Not suitable for small chunks (e.g., 8x8x8) [S11, unofficial].
- **When to Use:** Large, homogeneous volumes (medical, terrain, fluid simulations).
- **When Not to Use:** Small chunks (e.g., 8x8x8) [S11, unofficial].

## Background
RLE was widely used in early compressed direct volume rendering (DVR) applications [S6, S7]. It is a foundational technique in compressed GPU-based volume rendering, often combined with entropy encoders like Huffman or arithmetic coding to accelerate decoding [S6, S7]. Hardware implementations, such as the VolumePro ASIC, integrated RLE directly into the ray-casting pipeline for real-time performance on commodity systems [S1]. It remains a standard baseline for voxel compression due to its simplicity and effectiveness in specific data distributions [S11, unofficial].

## Sources
[S1] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] On a hybrid lossless compression technique for three‐dimensional medical images, https://doi.org/10.1002/acm2.12960, fetched 2026-11-08
[S4] rpereira-dev/CubeEngine, https://github.com/rpereira-dev/CubeEngine, fetched 2026-10-27 (unofficial)
[S5] Voxel data format, https://github.com/enkisoftware/OpenVoxelFileFormat/issues/4, fetched 2026-10-27 (unofficial)
[S6] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S7] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S8] kosshi-net/voxplat, https://github.com/kosshi-net/voxplat, fetched 2026-10-27 (unofficial)
[S9] Voxel Compression: A Detailed Overview - flyriver.com, https://www.flyriver.com/g/voxel-compression, fetched 2026-10-27 (unofficial)
[S10] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
[S11] Method to compress chunks for voxel engine?, https://www.reddit.com/r/VoxelGameDev/comments/15bycu3/method_to_compress_chunks_for_voxel_engine/, fetched 2026-10-27 (unofficial)
[S12] Llama version of Voxel Compression, https://www.flyriver.com/l/voxel-compression, fetched 2026-10-27 (unofficial)
[S13] What kind of hardware would be required to render an Earth sized minecraft like map?, https://gamedev.stackexchange.com/questions/21951, fetched 2026-10-28 (unofficial)
[S14] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S15] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
[S16] Voxel Data Compression - Scripting Support, https://devforum.roblox.com/t/voxel-data-compression/1875040, fetched 2026-10-27 (unofficial)
[S17] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S18] kwea123/ngp_pl, https://github.com/kwea123/ngp_pl, fetched 2026-10-26 (unofficial)
[S19] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S20] Voxel terrain: storage, https://zeux.io/2017/03/27/voxel-terrain-storage/, fetched 2026-10-29 (unofficial)
