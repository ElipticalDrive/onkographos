# 16-bit to 8-bit Data Conversion

Also called: convert16bitTo8bit

## Overview
Converts 16-bit VDB volume data to 8-bit format for efficient GPU consumption by rounding resolution to multiples of 8 and compressing coordinate and density values [S1, unofficial]. It performs direct binary quantization and layout transformation rather than parsing structured metadata [S1, unofficial].

## How it works
**Inputs:** Raw binary volume data containing a header, 32-bit integer coordinates, and 16-bit unsigned integer density values [S1, unofficial].
**Outputs:** A compressed `Uint8Array` containing 8-bit density values and a coordinate structure compatible with GPU tile-based rendering [S1, unofficial].

**Data Structures:**
1. **Header:** 16-bit unsigned integers at offsets 0, 2, and 4 define the resolution dimensions $R_x, R_y, R_z$ [S1, unofficial]. A 32-bit unsigned integer at offset 12 defines `nodeCount` [S1, unofficial].
2. **Coordinates:** Stored as an `Int32Array` starting at byte offset 32 [S1, unofficial]. For storage in the compressed format, these are cast to `Uint16Array` [S1, unofficial].
3. **Node Data:** Stored as a `Uint16Array` immediately following the coordinates [S1, unofficial].
4. **Compressed Data:** A `Uint8Array` allocated with the same length as the `nodeData` array [S1, unofficial].

**Steps:**
1. **Parse Header:** Read resolution dimensions from the header [S1, unofficial]. Round each dimension to the nearest multiple of 8 to align with 8x8x8 voxel tiles:
   $$ R'_x = 8 \cdot \lceil R_x / 8 \rceil, \quad R'_y = 8 \cdot \lceil R_y / 8 \rceil, \quad R'_z = 8 \cdot \lceil R_z / 8 \rceil $$
   Read `nodeCount` from offset 12 [S1, unofficial].
2. **Parse Coordinates:** Read coordinates from offset 32 as `Int32Array` [S1, unofficial]. Cast the buffer view to `Uint16Array` for storage [S1, unofficial].
3. **Parse Node Data:** Read density values from offset $32 + \text{coords.byteLength}$ as `Uint16Array` [S1, unofficial].
4. **Quantize and Compress:** Iterate through each element $i$ of `nodeData` [S1, unofficial]. If `nodeData[i]` is greater than 0, compute the 8-bit value $x$ using the formula:
   $$ x = 255 \cdot \frac{\text{nodeData}[i]}{65535} $$
   Assign $x$ to `compressedData[i]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def convert_16bit_to_8bit(raw_bytes, coords_byte_length):
    # 1. Parse Header
    res_x = int.from_bytes(raw_bytes[0:2], 'little')
    res_y = int.from_bytes(raw_bytes[2:4], 'little')
    res_z = int.from_bytes(raw_bytes[4:6], 'little')
    node_count = int.from_bytes(raw_bytes[12:16], 'little')

    # Round resolution to multiples of 8 for tile alignment
    aligned_x = 8 * math.ceil(res_x / 8)
    aligned_y = 8 * math.ceil(res_y / 8)
    aligned_z = 8 * math.ceil(res_z / 8)

    # 2. Parse Coordinates
    coord_offset = 32
    # Reinterpret Int32 bytes as Uint16 for storage
    coords_bytes = raw_bytes[coord_offset : coord_offset + coords_byte_length]
    coords_uint16 = [int.from_bytes(coords_bytes[i:i+2], 'little') for i in range(0, len(coords_bytes), 2)]

    # 3. Parse Node Data
    node_data_offset = coord_offset + coords_byte_length
    node_data_bytes = raw_bytes[node_data_offset:]
    node_data_uint16 = [int.from_bytes(node_data_bytes[i:i+2], 'little') for i in range(0, len(node_data_bytes), 2)]

    # 4. Quantize and Compress
    compressed_data = [0] * len(node_data_uint16)
    for i in range(len(node_data_uint16)):
        val = node_data_uint16[i]
        if val > 0:
            x = int(255 * (val / 65535.0))
            compressed_data[i] = x
        else:
            compressed_data[i] = 0

    return compressed_data, coords_uint16
```

**Parameters:**
*   **Tile Alignment:** Dimensions are rounded to multiples of 8 to support 8x8x8 voxel tiles [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Coordinate Overflow:** Coordinates are stored as `Int32` in the source but cast to `Uint16` for storage [S1, unofficial]. Values exceeding 65535 will wrap around or clamp, potentially corrupting sparse coordinates [S1, unofficial].
*   **Precision Loss:** The linear quantization $x = 255 \cdot (v / 65535)$ discards low-order bits of the 16-bit value [S1, unofficial].

## Subtopics

### Pseudo 16-bit Scheme
A compromise scheme to enhance reconstruction quality of 8-bit rasterization without losing speed, by separating 16-bit words into high and low 8-bit bytes [S2, unofficial]. It is chosen when higher precision is needed than standard 8-bit allows, but full floating-point is too slow [S2, unofficial]. It differs from standard 16-to-8 conversion by using a two-pass backprojection strategy [S2, unofficial]. The method compresses 32-bit dynamic range into 16-bit integer words, separates each word into higher and lower 8-bit bytes, and performs two backprojection passes to generate two accumulation sheets [S2, unofficial]. During accumulation, the sheet from the higher byte is shifted left and added to the lower byte sheet [S2, unofficial]. It takes twice as long as one-pass 8-bit reconstruction but is 5 times faster than full floating-point reconstruction [S2, unofficial]. Pitfall: It loses information of the lower 8-bit of the higher 8-bit texture during interpolation [S2, unofficial].

## Operating characteristics
**Time Complexity:** Linear with respect to the number of nodes for the conversion step [S1, unofficial]. The pseudo-variant doubles the backprojection time compared to standard 8-bit [S2, unofficial].
**Memory Complexity:** Reduces memory footprint by 50% (16-bit to 8-bit) [S1, unofficial].
**Performance:** The pseudo-16-bit scheme is 5 times faster than full floating-point reconstruction [S2, unofficial].
**Strengths:** Efficient GPU consumption; aligns with tile-based rendering requirements [S1, unofficial].
**Limitations:** Precision loss in quantization; coordinate overflow risk if sparse coordinates exceed 16-bit range [S1, unofficial]. Not sufficient for high-precision volume rendering, suitable mainly for previewing [S2, unofficial].

## Background
The standard 16-to-8 conversion is implemented in the `al-ro/volumetrics` repository [S1, unofficial]. The "Pseudo 16-bit" scheme was proposed in the context of GPU-Accelerated D2VR (Direct Volume Rendering) to balance quality and speed, specifically tested on the Shepp-Logan phantom [S2, unofficial].

## Sources
[S1] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S2] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
