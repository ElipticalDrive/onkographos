# ASTC
Also called: ASTC 3D Compression, ASTC Adaptive Compression, ASTC Decompression, ASTC Feature Profiles, ASTC Image Quality Performance, Adaptive Scalable Texture Compression

## Overview
ASTC is a flexible, hardware-supported, fixed-rate lossy compression method that compresses arbitrary sequences of floating-point numbers (typically 1–4 channels) into fixed 128-bit blocks [S3]. It solves the problem of providing high-quality texture compression across a wide range of bit rates and data types (LDR, HDR, 3D) by allowing the compressor to trade off bits between color endpoints, partitions, and per-texel weights on a per-block basis [S3]. The format supports compressing images in low dynamic range (LDR), LDR sRGB, or high dynamic range (HDR) color spaces, as well as 3D volumetric textures [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A block of $N$ texels, each with $C$ channels ($1 \le C \le 4$), including correlated (e.g., RGB) or non-correlated (e.g., Alpha) data [S3].
*   **Output:** A 128-bit compressed block [S3].

**Data Structures:**
The 128-bit block contains:
1.  **Block Size Identifier:** Indicates the 2D or 3D footprint dimensions [S3].
2.  **Partition Index:** A 10-bit seed used to procedurally generate texel-to-partition assignments [S3].
3.  **Endpoint Mode:** Selects the quantization and encoding method for color endpoints (e.g., direct, base+offset, base+scale) [S3].
4.  **Color Endpoints:** Two color vectors (start and end of gradient) per partition, quantized according to the endpoint mode [S3].
5.  **Weights:** Per-texel interpolation weights, stored directly for small blocks or via a dual-plane scheme for larger blocks [S3].
6.  **Partition-Specific Modes:** Allows different endpoint modes per partition [S3].

**Numbered Steps (Decompression):**
1.  **Parse Block:** Extract block size, partition index, and endpoint mode from the 128-bit stream [S3].
2.  **Generate Partitions:** Use the 10-bit partition index to procedurally assign each texel in the block to one of up to 4 partitions [S3].
3.  **Decode Endpoints:** For each partition, decode the two color endpoints using the selected endpoint mode, which defines the quantization level and encoding scheme [S3].
4.  **Decode Weights:** Retrieve the interpolation weight for each texel [S3].
5.  **Interpolate:** For each texel, calculate the color value by interpolating between the two endpoints of its assigned partition using the texel's weight [S3].
    $$ C_{texel} = (1 - w) \cdot C_{start} + w \cdot C_{end} $$
    Where $w$ is the weight, $C_{start}$ and $C_{end}$ are the partition endpoints, and $C_{texel}$ is the resulting color [S3].
6.  **Decode Mode Adjustment (Optional):** If using decode mode extensions, convert the intermediate fp16 (or UNORM8 for sRGB) values to the target format (e.g., UNORM8 for LDR, RGB9e5 for HDR) to optimize cache efficiency [S3].

**Parameters:**
*   **Block Sizes (2D):** 4x4 to 12x12 texels [S3].
*   **Block Sizes (3D):** 3x3x3 to 6x6x6 texels [S1, S3].
*   **Channels:** 1 to 4 [S3].
*   **Bit Rate:** 0.89 to 8 bits per texel (bpt) [S3].
*   **Partition Seed Size:** 10 bits [S3].

**Edge Cases and Pitfalls:**
*   **Partition Bias:** The procedural partition hash introduces horizontal bias in 1/3 of partitions, vertical bias in 1/3, and no bias in the rest [S3].
*   **Degenerate Partitions:** Many partitions are duplicates or degenerate (at least one partition has no texels), especially in smaller block sizes [S3].
*   **Precision:** Default decompression uses fp16 intermediates, which may reduce texture cache efficiency for LDR data; extensions allow UNORM8 or RGB9e5 intermediates [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def astc_decompress_128bit(block_data, texel_coords, block_dims):
    # 1. Parse block header
    # Sources do not specify exact bit offsets for the header fields [G].
    partition_seed = block_data & 0x3FF  # 10-bit seed extraction example [G]
    endpoint_mode = (block_data >> 10) & 0xF  # Endpoint mode extraction example [G]

    # 2. Generate partition assignments
    partition_assignments = {}
    for coord in texel_coords:
        # Procedural generation based on texel coordinates and partition index (seed) [S3]
        # The exact hash algorithm is not provided in the sources [G].
        p_id = procedural_partition_hash(coord, partition_seed, block_dims)
        partition_assignments[coord] = p_id

    # 3. Decode endpoints for each partition
    endpoints = {}
    for p_id in range(4):  # Max 4 partitions [S3]
        if p_id in partition_assignments.values():
            # Decode endpoints using the selected endpoint mode [S3]
            # Sources do not provide the exact BISE extraction logic [G].
            endpoints[p_id] = decode_endpoints(block_data, p_id, endpoint_mode)

    # 4. Decode weights and interpolate
    result_texels = {}
    for coord in texel_coords:
        p_id = partition_assignments[coord]
        # Retrieve the interpolation weight for each texel [S3]
        weight = decode_weight(block_data, coord, block_dims)
        start_color = endpoints[p_id][0]
        end_color = endpoints[p_id][1]

        # Interpolate: C_texel = (1 - w) * C_start + w * C_end [S3]
        color = [start_color[i] * (1.0 - weight) + end_color[i] * weight for i in range(len(start_color))]
        result_texels[coord] = color

    return result_texels

def procedural_partition_hash(coord, seed, dims):
    # Deterministic hash to assign texel to one of 4 partitions [G]
    # Sources state the hash introduces horizontal/vertical bias and can be degenerate [S3]
    x, y, z = coord
    w, h, d = dims
    idx = (x + y * w + z * w * h)
    return (idx ^ seed) & 0x3  # Returns 0-3

def decode_endpoints(block_data, partition_id, mode):
    # Extracts two color vectors based on mode and partition_id [G]
    # Actual ASTC uses Bounded Integer Sequence Encoding (BISE) for fractional bits per value [S3]
    # Exact bit extraction depends on block size and endpoint mode; sources do not give the full layout [G].
    return [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]

def decode_weight(block_data, coord, dims):
    # Extracts interpolation weight for the texel [G]
    # For smaller blocks stored directly; for larger blocks uses dual-plane scheme [S3]
    # Exact bit extraction depends on block size; sources do not give the full layout [G].
    return 0.5
```

## Subtopics

### ASTC Decode Mode Extensions
Default ASTC decompresses texels into fp16 intermediate values (except sRGB which uses 8-bit UNORM), which can reduce texture cache efficiency and filtering performance [S3]. Two extensions allow reducing intermediate precision: `OES_texture_compression_astc_decode_mode` allows UNORM8 intermediates (recommended for LDR textures), and `OES_texture_compression_astc_decode_mode_rgb9e5` allows RGB9e5 intermediates (recommended for HDR textures) [S3].

### ASTC Partitioning
ASTC uses gradients to assign color values, storing two end-point colors and an interpolation weight for each texel [S3]. A block can define up to four distinct color gradients (partitions), with each texel assigned to a single partition [S3]. Partition assignment is generated procedurally during decompression using a 10-bit partition seed stored in the block [S3]. A different color endpoint mode can be chosen per partition [S3]. The partition hash introduces horizontal bias in 1/3 of partitions, vertical bias in 1/3, and no bias in the rest; many partitions are duplicates or degenerate, especially in smaller block sizes [S3].

## Operating characteristics
*   **Decompression Cost:** Bounded by the fixed 128-bit block size, enabling random access without decompressing surrounding data [S3].
*   **Memory Complexity:** Fixed 128 bits per block, regardless of block size or channel count [S3].
*   **Measured Performance:** ASTC at 2 bpt outperforms PVRTC at 2 bpt by ~2.0dB [S3]. ASTC at 3.56 bpt outperforms PVRTC and BC1 at 4 bpt by ~1.5dB, and ETC2 by ~0.7dB, despite a 10% bit rate disadvantage [S3]. ASTC at 8 bpt for LDR formats is comparable in quality to BC7 at 8 bpt [S3]. ASTC at 8 bpt for HDR formats is comparable in quality to BC6H at 8 bpt [S3].
*   **Strengths:** High flexibility in bit rates (0.89–8 bpt), support for 3D volumetric textures, and superior image quality compared to legacy formats at equivalent bit rates [S3].
*   **Limitations:** 3D volumetric support is not widely available in hardware (only "Full" profile GPUs support it); procedural partitioning can lead to degenerate partitions in small blocks [S3].
*   **When to use:** When high-quality compression is needed across a wide range of bit rates, or when 3D texture support is required [S3].
*   **When not to use:** When hardware support is limited to the LDR profile and 3D textures are needed, or when extremely low bit rates (<0.89 bpt) are required [S3].

## Background
ASTC is an advanced lossy texture compression technology developed by Arm and AMD, adopted as a Khronos extension for OpenGL, OpenGL ES, and Vulkan [S3]. It generalizes techniques from BTC and S3TC to support fractional bits per value and adaptive block sizes [S2, S3]. The 3D part of the specification has been evaluated for inclusion in OpenGL, with volumetric support available in the "Full" profile [S1, S3].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] astc-encoder/Docs/FormatOverview.md at main · ARM-software ... - GitHub, https://github.com/ARM-software/astc-encoder/blob/main/Docs/FormatOverview.md, fetched 2026-10-30
