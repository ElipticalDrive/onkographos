# BC5 Compression
Also called: BC5
## Overview
BC5 is a block compression format for 2-channel (RG) textures, compressing 4×4 blocks (32 bytes) into 16 bytes [S1, unofficial]. It supports two variants: BC5_UNORM, which outputs floating-point values in the range $[0, 1]$, and BC5_SNORM, which outputs values in the range $[-1, 1]$ [S1, unofficial]. It builds on [Texture Format Compression](5623-texture-format-compression.md) by applying the shared block decomposition and endpoint/index encoding mechanism to two independent 1-channel streams within a single block structure [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 4×4 block of 2-channel data (R, G), totaling 32 bytes [S1, unofficial].
*   **Output:** A 16-byte compressed block [S1, unofficial].

**Data Structures and Layout:**
The 16-byte block is divided into two identical 8-byte segments, one per channel [G]. Each segment follows the layout described in [S1, unofficial]:
1.  **Byte 0:** Minimum value for the channel.
2.  **Byte 1:** Maximum value for the channel.
3.  **Bytes 2–7:** 16 indices of 3 bits each, packed into 6 bytes in row-major order (8 indices per row) [S1, unofficial].

**Algorithm Steps:**
The compression processes each channel independently [S1, unofficial].
1.  Compute the minimum ($min$) and maximum ($max$) values among the 16 input values for the current channel [S1, unofficial].
2.  Initialize `colors[0] = min` and `colors[1] = max` [S1, unofficial].
3.  Scale these values by shifting left by 20 bits: `colors[0] <<= 20`, `colors[1] <<= 20` [S1, unofficial].
4.  Compute the 8 interpolation colors using the scaled endpoints [S1, unofficial].
5.  For each of the 16 pixel values $x$, find the index $i \in \{0, \dots, 7\}$ that minimizes $|colors[i] - (x \ll 20)|$ [S1, unofficial].
6.  Pack the 16 indices into 6 bytes and place the min/max values in the first two bytes [S1, unofficial].

**Formulas:**
The interpolation table generation depends on the comparison of the scaled endpoints [S1, unofficial]:

**6-Value Mode:**
Triggered when `colors[1] < colors[0]` [S1, unofficial]:
$$
\begin{aligned}
colors[2] &= \frac{6 \cdot colors[0] + 1 \cdot colors[1]}{7} \\
colors[3] &= \frac{5 \cdot colors[0] + 2 \cdot colors[1]}{7} \\
colors[4] &= \frac{4 \cdot colors[0] + 3 \cdot colors[1]}{7} \\
colors[5] &= \frac{3 \cdot colors[0] + 4 \cdot colors[1]}{7} \\
colors[6] &= \frac{2 \cdot colors[0] + 5 \cdot colors[1]}{7} \\
colors[7] &= \frac{1 \cdot colors[0] + 6 \cdot colors[1]}{7}
\end{aligned}
$$

**4-Value Mode:**
Triggered when `colors[1] >= colors[0]` [S1, unofficial]:
$$
\begin{aligned}
colors[2] &= \frac{4 \cdot colors[0] + 1 \cdot colors[1]}{5} \\
colors[3] &= \frac{3 \cdot colors[0] + 2 \cdot colors[1]}{5} \\
colors[4] &= \frac{2 \cdot colors[0] + 3 \cdot colors[1]}{5} \\
colors[5] &= \frac{1 \cdot colors[0] + 4 \cdot colors[1]}{5} \\
colors[6] &= 0 \\
colors[7] &= 255 \ll Shift
\end{aligned}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_bc5_channel(block_values: list[int]) -> tuple[int, int, bytes]:
    """
    Compress a single channel of 16 values using BC5 logic from [S1, unofficial].
    Returns (min_val, max_val, indices_bytes).
    """
    min_val = min(block_values)
    max_val = max(block_values)
    
    Shift = 20
    colors = [0] * 8
    colors[0] = min_val << Shift
    colors[1] = max_val << Shift
    
    if colors[1] < colors[0]:
        # 6-value mode (source quirk: logically impossible for valid min<=max without overflow)
        colors[2] = (6 * colors[0] + 1 * colors[1]) // 7
        colors[3] = (5 * colors[0] + 2 * colors[1]) // 7
        colors[4] = (4 * colors[0] + 3 * colors[1]) // 7
        colors[5] = (3 * colors[0] + 4 * colors[1]) // 7
        colors[6] = (2 * colors[0] + 5 * colors[1]) // 7
        colors[7] = (1 * colors[0] + 6 * colors[1]) // 7
    else:
        # 4-value mode
        colors[2] = (4 * colors[0] + 1 * colors[1]) // 5
        colors[3] = (3 * colors[0] + 2 * colors[1]) // 5
        colors[4] = (2 * colors[0] + 3 * colors[1]) // 5
        colors[5] = (1 * colors[0] + 4 * colors[1]) // 5
        colors[6] = 0
        colors[7] = 255 << Shift
        
    indices = []
    for x in block_values:
        # Fix: source code passes unscaled x to findNearest, causing unit mismatch.
        # Scaled comparison is required for correctness.
        x_scaled = x << Shift
        min_diff = abs(colors[0] - x_scaled)
        best_index = 0
        for i in range(1, 8):
            diff = abs(colors[i] - x_scaled)
            if diff < min_diff:
                min_diff = diff
                best_index = i
        indices.append(best_index)
        
    packed = bytearray(6)
    for i in range(16):
        idx = indices[i]
        byte_idx = i // 8
        bit_offset = (i % 8) * 3
        packed[byte_idx] |= (idx << bit_offset)
        
    return min_val, max_val, packed

def compress_bc5_block(block: list[tuple[int, int]]) -> bytes:
    """
    Compress a 4x4 BC5 block.
    block: list of 16 tuples (r, g)
    """
    r_values = [p[0] for p in block]
    g_values = [p[1] for p in block]
    
    r_min, r_max, r_indices = compress_bc5_channel(r_values)
    g_min, g_max, g_indices = compress_bc5_channel(g_values)
    
    result = bytearray(16)
    result[0] = r_min
    result[1] = r_max
    result[2:8] = r_indices
    result[8] = g_min
    result[9] = g_max
    result[10:16] = g_indices
    
    return bytes(result)
```

**Parameters:**
*   `Shift`: 20 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The condition `colors[1] < colors[0]` is logically impossible for valid $min \le max$ without overflow, suggesting a specific edge-case handling or bug in the source implementation [S1, unofficial].
*   In 4-value mode, indices 6 and 7 are fixed to $0$ and $255 \ll Shift$ rather than interpolated values [S1, unofficial].
*   The provided implementation differs from the GPUOpen Compressonator reference, indicating potential non-compliance or suboptimal quantization [S1, unofficial].

## Operating characteristics
*   **Compression Ratio:** 2:1 (32 bytes to 16 bytes) [S1, unofficial].
*   **Time Complexity:** $O(1)$ per block due to the fixed 16-pixel size, with a small constant factor for arithmetic and index search [G].
*   **Memory Complexity:** $O(1)$ per block for storage [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Compact storage for 2-channel data like normal maps or displacement maps [G].
*   **Limitations:** The fixed endpoints in 4-value mode may not be optimal for all data ranges, and the implementation may not fully comply with standard decoders [S1, unofficial].
*   **When to use:** When hardware decompression is required for 2-channel textures and the source implementation's potential non-compliance is acceptable or corrected [G].
*   **When not to use:** Not given in the sources.

## Background
The source provides a custom software implementation of BC5 compression, noting its differences from existing tools like GPUOpen Compressonator [S1, unofficial].

## Sources
[S1] BC5 圧縮テクスチャ, https://qiita.com/taqu/items/651ca51f6c46876fe9c1, fetched 2026-10-28 (unofficial)
