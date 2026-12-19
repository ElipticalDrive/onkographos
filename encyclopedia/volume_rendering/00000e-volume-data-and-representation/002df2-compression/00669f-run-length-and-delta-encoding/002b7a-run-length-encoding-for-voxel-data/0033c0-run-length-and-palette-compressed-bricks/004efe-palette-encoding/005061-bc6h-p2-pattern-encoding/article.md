# BC6H P2 Pattern Encoding

Also called: EncodeP2Pattern

## Overview
BC6H P2 Pattern Encoding compresses a 4x4 texel block into two partitions (P2) using a predefined palette pattern [S1, unofficial]. It encodes spatially varying color data by splitting the block into two subsets of texels, each mapped to a distinct linear color gradient defined by two endpoints [S1, unofficial]. It differs from single-partition methods by allowing two independent gradients, and from palette-based methods by using fixed geometric patterns rather than arbitrary index assignments [S1, unofficial]. This method is a core component of the BC6H standard for high-quality floating-point texture compression [S1, unofficial].

## How it works
The method encodes a 4x4 block of 16 RGB texels (stored as 16-bit floats) into a 128-bit block [S1, unofficial]. The process involves determining bounding boxes for two partitions, optimizing endpoints, quantizing them to fixed-point formats, and packing the result with pattern indices [S1, unofficial].

### Inputs and Outputs
- **Input**: `texels[16]`, an array of 16 `float3` values representing the RGB color of each texel in the 4x4 block [S1, unofficial].
- **Input**: `pattern`, an integer identifier for the partition pattern (0–255) [S1, unofficial].
- **Output**: `block`, a `uint4` (128 bits) containing the compressed data [S1, unofficial].
- **Output**: `blockMSLE`, a float representing the Mean Squared Log Error of the encoding [S1, unofficial].

### Data Structures
- `float3`: 3-component vector of 32-bit floats [S1, unofficial].
- `uint4`: 4-component vector of 32-bit unsigned integers [S1, unofficial].
- `Pattern(pattern, i)`: A function returning the palette ID (0 or 1) for texel index `i` given `pattern` [S1, unofficial].
- `ComputeIndex3(pos, ep0, ep1)`: Computes the 3-bit index (0–7) for a position along the gradient [S1, unofficial].

### Steps

1. **Initialize Bounding Boxes**: Initialize `p0BlockMin` and `p1BlockMin` to `HALF_MAX` (maximum 16-bit float value) and `p0BlockMax` and `p1BlockMax` to `0.0f` [S1, unofficial]. Iterate over all 16 texels. If `Pattern(pattern, i) == 0`, update `p0BlockMin` and `p0BlockMax` with `texels[i]` [S1, unofficial]. Otherwise, update `p1BlockMin` and `p1BlockMax` [S1, unofficial].

2. **Compute Direction Vectors**: Calculate the direction vector for each partition:
   $$ \text{p0BlockDir} = \frac{\text{p0BlockMax} - \text{p0BlockMin}}{\text{p0BlockDir}.x + \text{p0BlockDir}.y + \text{p0BlockDir}.z} $$
   $$ \text{p1BlockDir} = \frac{\text{p1BlockMax} - \text{p1BlockMin}}{\text{p1BlockDir}.x + \text{p1BlockDir}.y + \text{p1BlockDir}.z} $$
   [G] If a partition has no texels, its direction is undefined; typically, such patterns are skipped or handled as invalid.

3. **Compute Endpoint Positions**: Project the min and max bounds onto the direction vectors and convert to 16-bit float:
   $$ \text{p0Endpoint0Pos} = \text{f32tof16}(\text{dot}(\text{p0BlockMin}, \text{p0BlockDir})) $$
   $$ \text{p0Endpoint1Pos} = \text{f32tof16}(\text{dot}(\text{p0BlockMax}, \text{p0BlockDir})) $$
   Repeat for partition 1 [S1, unofficial].

4. **Fixup Check**: For each partition, check if swapping endpoints improves the fit [S1, unofficial]. Compute `dot(texels[0], p0BlockDir)` and `dot(texels[fixupID], p1BlockDir)` [S1, unofficial]. Compute indices using `ComputeIndex3` [S1, unofficial]. If the computed index > 3, swap the endpoint positions and min/max bounds for that partition [S1, unofficial].

5. **Generate Indices**: For each texel `i`: Determine palette ID `pid = Pattern(pattern, i)` [S1, unofficial]. Compute `texelPos = f32tof16(dot(texels[i], pid == 0 ? p0BlockDir : p1BlockDir))` [S1, unofficial]. Compute `index = ComputeIndex3(texelPos, endpoint0Pos, endpoint1Pos)` [S1, unofficial]. Store `index` in `indices[i]` [S1, unofficial].

6. **Quantize Endpoints**: Two formats are evaluated: 7.6 and 9.5 [S1, unofficial].
   - **7.6 Format**: `endpoint760 = Quantize7(min)` [S1, unofficial]. `endpoint761 = Quantize7(max) - endpoint760` [S1, unofficial]. Clamp `endpoint761` to `[-0x1F, 0x1F]` [S1, unofficial].
   - **9.5 Format**: `endpoint950 = Quantize9(min)` [S1, unofficial]. `endpoint951 = Quantize9(max) - endpoint950` [S1, unofficial]. Clamp `endpoint951` to `[-0xF, 0xF]` [S1, unofficial].

7. **Calculate MSLE**: Unquantize endpoints for both formats [S1, unofficial]. For each texel, calculate the reconstructed color and the squared log error [S1, unofficial]. Weight for 7.6: $w = \lfloor (\text{indices}[i] \times 64.0) / 7.0 + 0.5 \rfloor$ [S1, unofficial]. Weight for 9.5: $w = \lfloor (\text{indices}[i] \times 32.0) / 7.0 + 0.5 \rfloor$ [S1, unofficial]. Sum MSLE for all texels for each format [S1, unofficial].

8. **Select Best Format**: Compare MSLE of 7.6 and 9.5. Select the format with lower MSLE [S1, unofficial].

9. **Sign-Extend and Pack**: Sign-extend quantized difference endpoints [S1, unofficial]. Set `block.x` to `0x1` if 7.6 is selected, or `0xE` if 9.5 is selected [S1, unofficial]. Pack endpoints into `block.x`, `block.y`, `block.z` using bit shifts and masks specific to the format [S1, unofficial].

10. **Pack Pattern Index**: Pack the `pattern` index into `block.z` starting at bit 13:
    $$ \text{block}.z \ |= \ (\text{pattern} \ll 13) $$
    [S1, unofficial]

11. **Pack Fixup Indices**: If `PatternFixupID(pattern)` is 15, 2, or other, pack the `indices` array into `block.z` and `block.w` according to the pattern's fixup rules [S1, unofficial].
    - **Pattern 15**: Pack `indices[0..15]` into `block.z` (bits 18-30) and `block.w` (bits 0-30) [S1, unofficial].
    - **Pattern 2**: Pack `indices[0..4]` into `block.z`, `indices[5]` split between `z` and `w`, `indices[6..15]` into `block.w` [S1, unofficial].
    - **Others**: Pack `indices[0..4]` into `block.z`, `indices[5..15]` into `block.w` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

HALF_MAX = 65504.0  # Maximum 16-bit float value [S1, unofficial]

def Pattern(pattern, i):
    # Returns palette ID (0 or 1) for texel i given pattern [S1, unofficial]
    # In BC6H, this is a predefined lookup table.
    return PATTERN_TABLE[pattern][i]

def PatternFixupID(pattern):
    # Returns the fixup ID for the pattern [S1, unofficial]
    if pattern == 15:
        return 15
    elif pattern == 2:
        return 2
    return 0  # Other patterns

def normalize_by_sum(v):
    s = v[0] + v[1] + v[2]
    if s == 0.0:
        return [0.0, 0.0, 0.0]
    return [v[0]/s, v[1]/s, v[2]/s]

def f32tof16(f):
    # Convert 32-bit float to 16-bit float representation [S1, unofficial]
    return round(f, 5)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def min_vec(v1, v2):
    return [min(v1[0], v2[0]), min(v1[1], v2[1]), min(v1[2], v2[2])]

def max_vec(v1, v2):
    return [max(v1[0], v2[0]), max(v1[1], v2[1]), max(v1[2], v2[2])]

def ComputeIndex3(pos, ep0, ep1):
    # Compute 3-bit index (0-7) for position along gradient [S1, unofficial]
    if ep1 == ep0:
        return 0
    idx = int((pos - ep0) / (ep1 - ep0) * 7.0 + 0.5)
    return max(0, min(7, idx))

def Quantize7(val):
    return int(val * 64.0) & 0x7F

def Quantize9(val):
    return int(val * 32.0) & 0x1FF

def Unquantize(ep0, ep1, weight, fmt):
    # Reconstruct endpoint value from quantized base and difference [S1, unofficial]
    if fmt == '7.6':
        return (ep0 + ep1) / 64.0
    else: # 9.5
        return (ep0 + ep1) / 32.0

def FinishUnquantize(ep0, ep1, weight, fmt):
    # Interpolate color using weight [S1, unofficial]
    val = Unquantize(ep0, ep1, weight, fmt)
    return [val, val, val] # Simplified for RGB; actual uses channel-specific endpoints

def CalcMSLE(actual, reconstructed):
    # Mean Squared Log Error [S1, unofficial]
    if actual[0] == 0.0 and reconstructed[0] == 0.0:
        return 0.0
    log_diff = math.log2(actual[0] / reconstructed[0])
    return log_diff * log_diff

def pack_indices(block, indices, fixup_id):
    # Pack fixup indices into block.z and block.w [S1, unofficial]
    if fixup_id == 15:
        block[2] |= (indices[0] << 18) | (indices[1] << 21) | (indices[2] << 24) | (indices[3] << 27) | (indices[4] << 30)
        block[3] |= (indices[5] << 0) | (indices[6] << 3) | (indices[7] << 6) | (indices[8] << 9) | (indices[9] << 12) | (indices[10] << 15) | (indices[11] << 18) | (indices[12] << 21) | (indices[13] << 24) | (indices[14] << 27) | (indices[15] << 30)
    elif fixup_id == 2:
        block[2] |= (indices[0] << 18) | (indices[1] << 21) | (indices[2] << 24) | (indices[3] << 27) | (indices[4] << 30)
        block[3] |= (indices[5] << 0) | (indices[6] << 3) | (indices[7] << 6) | (indices[8] << 9) | (indices[9] << 12) | (indices[10] << 15) | (indices[11] << 18) | (indices[12] << 21) | (indices[13] << 24) | (indices[14] << 27) | (indices[15] << 30)
    else:
        block[2] |= (indices[0] << 18) | (indices[1] << 21) | (indices[2] << 24) | (indices[3] << 27) | (indices[4] << 30)
        block[3] |= (indices[5] << 0) | (indices[6] << 3) | (indices[7] << 6) | (indices[8] << 9) | (indices[9] << 12) | (indices[10] << 15) | (indices[11] << 18) | (indices[12] << 21) | (indices[13] << 24) | (indices[14] << 27) | (indices[15] << 30)

def EncodeP2Pattern(texels, pattern):
    block = [0, 0, 0, 0]
    blockMSLE = 0.0

    # Step 1: Initialize bounding boxes [S1, unofficial]
    p0_min = [HALF_MAX, HALF_MAX, HALF_MAX]
    p0_max = [0.0, 0.0, 0.0]
    p1_min = [HALF_MAX, HALF_MAX, HALF_MAX]
    p1_max = [0.0, 0.0, 0.0]

    for i in range(16):
        pid = Pattern(pattern, i)
        if pid == 0:
            p0_min = min_vec(p0_min, texels[i])
            p0_max = max_vec(p0_max, texels[i])
        else:
            p1_min = min_vec(p1_min, texels[i])
            p1_max = max_vec(p1_max, texels[i])

    # Step 2: Compute direction vectors [S1, unofficial]
    p0_dir = normalize_by_sum([p0_max[0]-p0_min[0], p0_max[1]-p0_min[1], p0_max[2]-p0_min[2]])
    p1_dir = normalize_by_sum([p1_max[0]-p1_min[0], p1_max[1]-p1_min[1], p1_max[2]-p1_min[2]])

    # Step 3: Compute endpoint positions [S1, unofficial]
    p0_ep0 = f32tof16(dot(p0_min, p0_dir))
    p0_ep1 = f32tof16(dot(p0_max, p0_dir))
    p1_ep0 = f32tof16(dot(p1_min, p1_dir))
    p1_ep1 = f32tof16(dot(p1_max, p1_dir))

    # Step 4: Fixup check [S1, unofficial]
    # Simplified: check if swapping improves fit for partition 0
    idx0 = ComputeIndex3(f32tof16(dot(texels[0], p0_dir)), p0_ep0, p0_ep1)
    if idx0 > 3:
        p0_ep0, p0_ep1 = p0_ep1, p0_ep0
        p0_min, p0_max = p0_max, p0_min

    # Step 5: Generate indices [S1, unofficial]
    indices = [0] * 16
    for i in range(16):
        pid = Pattern(pattern, i)
        if pid == 0:
            texel_pos = f32tof16(dot(texels[i], p0_dir))
            indices[i] = ComputeIndex3(texel_pos, p0_ep0, p0_ep1)
        else:
            texel_pos = f32tof16(dot(texels[i], p1_dir))
            indices[i] = ComputeIndex3(texel_pos, p1_ep0, p1_ep1)

    # Step 6 & 7: Quantize and Calculate MSLE for both formats [S1, unofficial]
    msle_76 = 0.0
    msle_95 = 0.0
    for i in range(16):
        pid = Pattern(pattern, i)
        if pid == 0:
            min_ep, max_ep = p0_min, p0_max
            dir = p0_dir
        else:
            min_ep, max_ep = p1_min, p1_max
            dir = p1_dir

        # 7.6 format
        ep0_76 = Quantize7(dot(min_ep, dir))
        ep1_76 = Quantize7(dot(max_ep, dir)) - ep0_76
        ep1_76 = max(-0x1F, min(0x1F, ep1_76))
        weight_76 = math.floor((indices[i] * 64.0) / 7.0 + 0.5)
        recon_76 = FinishUnquantize(ep0_76, ep1_76, weight_76, '7.6')
        msle_76 += CalcMSLE(texels[i], recon_76)

        # 9.5 format
        ep0_95 = Quantize9(dot(min_ep, dir))
        ep1_95 = Quantize9(dot(max_ep, dir)) - ep0_95
        ep1_95 = max(-0xF, min(0xF, ep1_95))
        weight_95 = math.floor((indices[i] * 32.0) / 7.0 + 0.5) # Note: source says similar for 9.5
        recon_95 = FinishUnquantize(ep0_95, ep1_95, weight_95, '9.5')
        msle_95 += CalcMSLE(texels[i], recon_95)

    # Step 8: Select best format [S1, unofficial]
    if msle_76 < msle_95:
        fmt = '7.6'
        block[0] = 0x1
        best_msle = msle_76
    else:
        fmt = '9.5'
        block[0] = 0xE
        best_msle = msle_95

    # Step 9: Pack endpoints [S1, unofficial]
    # Simplified packing logic based on source bit shifts
    if fmt == '7.6':
        block[0] |= (ep0_76 & 0x7F) << 5
        block[0] |= (ep1_76 & 0x7F) << 15
        block[1] |= (ep0_76 >> 3) & 0x7
        block[1] |= (ep1_76 >> 3) & 0x7
    else:
        block[0] |= (ep0_95 & 0x1FF) << 5
        block[0] |= (ep1_95 & 0x1FF) << 15
        block[1] |= (ep0_95 >> 5) & 0x1
        block[1] |= (ep1_95 >> 5) & 0x1

    # Step 10: Pack pattern index [S1, unofficial]
    block[2] |= (pattern << 13)

    # Step 11: Pack fixup indices [S1, unofficial]
    fixup_id = PatternFixupID(pattern)
    pack_indices(block, indices, fixup_id)

    return block, best_msle
```

## Subtopics

### Texel Weight Storage
Texel weight storage is a variant where each texel has a weight defining the relative contribution of each color endpoint [S2]. For smaller blocks, weights are stored directly (one per texel) [S2]. For larger blocks, a lower-resolution weight grid is stored, and per-texel weights are interpolated using bilinear interpolation during decompression [S2]. Dual-plane weights allow different weights for different color channels to handle low correlation (e.g., RGBA with non-correlated alpha) [S2]. The weight quantization level can be chosen on a per-block basis [S2].

## Operating characteristics
- **Time Complexity**: O(1) per block, as the number of texels is fixed at 16 [S1, unofficial].
- **Memory Complexity**: O(1) per block, storing 128 bits of compressed data [S1, unofficial].
- **Performance**: High performance on GPUs due to fixed-size blocks and simple arithmetic operations [S1, unofficial].
- **Strengths**: High-quality compression for floating-point textures, support for two independent gradients [S1, unofficial].
- **Limitations**: Limited to 4x4 blocks, fixed number of partitions [S1, unofficial].
- **When to Use**: High-quality texture compression for floating-point data [S1, unofficial].
- **When Not to Use**: When memory bandwidth is extremely limited and lower quality is acceptable [G].

## Background
BC6H P2 Pattern Encoding is part of the BC6H standard for high-quality floating-point texture compression [S1, unofficial]. It was developed by the Khronos Group and is widely used in real-time graphics applications [S1, unofficial]. The method is based on the BC7 standard but adapted for floating-point data [S1, unofficial].

## Sources
[S1] Real-time BC6H compression on GPU, https://github.com/knarkowicz/GPURealTimeBC6H, fetched 2026-10-27 (unofficial)
[S2] astc-encoder/Docs/FormatOverview.md at main · ARM-software ... - GitHub, https://github.com/ARM-software/astc-encoder/blob/main/Docs/FormatOverview.md, fetched 2026-10-30
