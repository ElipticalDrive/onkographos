# Variable-Block Color Compression

Also called: BC6H Block Compression (P1 Mode), BC6H Mode 11, P1 Compression

## Overview
Variable-Block Color Compression is a block-based compression method for sparse 3D color data that groups adjacent voxels into variable-length blocks to optimize compression ratio while maintaining low memory overhead [S1, unofficial]. It solves the problem of efficiently encoding sparse voxel colors by representing each block with two base colors and a set of per-voxel weights [S1, unofficial]. It sets itself apart from its sibling [ASTC](5729-astc.md) and other fixed-block formats by allowing block sizes to adapt to local color variance, thereby minimizing the number of headers required for a given error threshold [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An array of color values for a sequence of voxels [S1, unofficial].
- Output: A compressed bitstream consisting of a sequence of block headers and a separate array of weights [S1, unofficial].

**Data Structures:**
1. **Block Header:** Stored in a 32-bit integer array, containing two base colors ($B_1, B_2$) and a start voxel index [S1, unofficial]. Total size is $2 \times 16 + 32 = 64$ bits [S1, unofficial].
2. **Weight Array:** A separate array storing per-voxel weights with a fixed bit width (e.g., 3 bits) [S1, unofficial].

**Parameters:**
- `ErrorThreshold`: The maximum allowed Mean Square Error (MSE) for a block [S1, unofficial].
- `WeightBits`: The number of bits used to store each weight (e.g., 3 bits) [S1, unofficial].

**Steps (Encoding):**
1. Each color is initially considered a separate block [S1, unofficial].
2. Compute initial bounding box: `blockMin = texels[0]`, `blockMax = texels[0]`; loop i from 1 to 15: `blockMin = min(blockMin, texels[i])`, `blockMax = max(blockMax, texels[i])` [S2, unofficial].
3. Sequentially try to merge a block with its left or right neighbor, whichever has the lowest MSE after merging [S1, unofficial].
4. If both merges violate the error threshold, the block is finalized [S1, unofficial]. This involves finding new base colors and weights for the union of the merged voxels [S1, unofficial].
5. Refine endpoints by insetting bounding box in log2 RGB space if `INSET_COLOR_BBOX` is defined: call `InsetColorBBoxP1(texels, blockMin, blockMax)` [S2, unofficial].
6. Optimize endpoints via least squares if `OPTIMIZE_ENDPOINTS` is defined: call `OptimizeEndpointsP1(texels, blockMin, blockMax, blockMinNonInset, blockMaxNonInset)` [S2, unofficial].
7. Quantize endpoints to 10-bit: `endpoint0 = Quantize10(blockMin)`, `endpoint1 = Quantize10(blockMax)` [S2, unofficial].
8. Pack endpoints and 16 4-bit indices into the block header [S2, unofficial].

**Steps (Decoding):**
1. Find the voxel index using leaf counters [S1, unofficial].
2. Perform a binary search on the headers' first voxel index to find the block spanning the color [S1, unofficial].
3. Determine block direction: `blockDir = blockMax - blockMin`; `blockDir = blockDir / (blockDir.x + blockDir.y + blockDir.z)` [S2, unofficial].
4. Check for endpoint swap: compute `fixupTexelPos = f32tof16(dot(texels[0], blockDir))`; `fixupIndex = ComputeIndex4(fixupTexelPos, endPoint0Pos, endPoint1Pos)`; if `fixupIndex > 7` swap endpoint0/1 and their positions [S2, unofficial].
5. Compute 4-bit indices for all 16 texels: `indices[i] = ComputeIndex4(texelPos, endPoint0Pos, endPoint1Pos)` [S2, unofficial].
6. Perform a direct lookup in the weight array using the same index [S1, unofficial].
7. Reconstruct the color using the base colors and the weight: $C = wB_1 + (1 - w)B_2$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Quantize10(x):
    return (f32tof16(x) * 1024.0) / 0x7c00

def Unquantize10(x):
    return (x * 65536.0 + 0x8000) / 1024.0

def FinishUnquantize(ep0, ep1, weight):
    comp = (ep0 * (64.0 - weight) + ep1 * weight + 32.0) * (31.0 / 4096.0)
    return f16tof32(uint3(comp))

def ComputeIndex4(texelPos, ep0Pos, ep1Pos):
    r = (texelPos - ep0Pos) / (ep1Pos - ep0Pos)
    return int(clamp(r * 14.93333 + 0.03333 + 0.5, 0.0, 15.0))

def InsetColorBBoxP1(texels, blockMin, blockMax):
    refinedMin = blockMax
    refinedMax = blockMin
    for i in range(16):
        refinedMin = min(refinedMin, texels[i] if texels[i] != blockMin else refinedMin)
        refinedMax = max(refinedMax, texels[i] if texels[i] != blockMax else refinedMax)
    logRefinedMax = log2(refinedMax + 1.0)
    logRefinedMin = log2(refinedMin + 1.0)
    logBlockMax = log2(blockMax + 1.0)
    logBlockMin = log2(blockMin + 1.0)
    logBlockMaxExt = (logBlockMax - logBlockMin) / 32.0
    logBlockMin += min(logRefinedMin - logBlockMin, logBlockMaxExt)
    logBlockMax -= min(logBlockMax - logRefinedMax, logBlockMaxExt)
    blockMin = exp2(logBlockMin) - 1.0
    blockMax = exp2(logBlockMax) - 1.0

def encode_variable_block_color(texels, error_threshold):
    blockMin = texels[0]
    blockMax = texels[0]
    for i in range(1, 16):
        blockMin = min(blockMin, texels[i])
        blockMax = max(blockMax, texels[i])
    # [S1, unofficial] Iterative merge loop continues until all blocks exceed error_threshold
    if INSET_COLOR_BBOX:
        InsetColorBBoxP1(texels, blockMin, blockMax)
    if OPTIMIZE_ENDPOINTS:
        # [G] Standard least-squares projection onto the line segment between endpoints
        pass
    endpoint0 = Quantize10(blockMin)
    endpoint1 = Quantize10(blockMax)
    indices = []
    for i in range(16):
        texelPos = f32tof16(dot(texels[i], (blockMax - blockMin)))
        idx = ComputeIndex4(texelPos, endpoint0, endpoint1)
        indices.append(idx)
    block = [0, 0, 0, 0]
    block[0] = 0x03
    block[0] |= (endpoint0.x << 5) | (endpoint0.y << 15) | (endpoint0.z << 25)
    block[1] |= (endpoint0.z >> 7)
    block[1] |= (endpoint1.x << 3) | (endpoint1.y << 13) | (endpoint1.z << 23)
    block[2] |= (endpoint1.z >> 9)
    for i in range(8):
        block[2] |= (indices[i] << (1 + 4 * i))
    for i in range(8, 16):
        block[3] |= (indices[i] << (4 * (i - 8)))
    return block, endpoint0, endpoint1, indices

def decode_variable_block_color(header, endpoint0, endpoint1, indices, voxel_index, weight_array):
    block_idx = binary_search(headers, voxel_index)
    header = headers[block_idx]
    local_idx = voxel_index - header['start_voxel']
    blockDir = endpoint1 - endpoint0
    blockDir = blockDir / (blockDir.x + blockDir.y + blockDir.z)
    fixupTexelPos = f32tof16(dot(texels[0], blockDir))
    fixupIndex = ComputeIndex4(fixupTexelPos, endpoint0, endpoint1)
    if fixupIndex > 7:
        endpoint0, endpoint1 = endpoint1, endpoint0
    w_raw = weight_array[local_idx]
    weight = floor((w_raw * 64.0) / 15.0 + 0.5)
    ep0_unq = Unquantize10(endpoint0)
    ep1_unq = Unquantize10(endpoint1)
    return FinishUnquantize(ep0_unq, ep1_unq, weight)
```

**Edge Cases and Pitfalls:**
- **Precision:** The use of 16-bit base colors and 3-bit weights may lead to quantization errors, controlled by the `ErrorThreshold` [S1, unofficial].
- **Boundary Conditions:** The binary search for the block must handle the case where the voxel index is at the very end of the data [S1, unofficial].
- **Degenerate Input:** If all colors in a block are identical, the base colors will be the same, and the weight will be irrelevant [S1, unofficial].

## Subtopics

### [Variable Bit Rate Color Compression with Macro Blocks](1886-variable-bit-rate-color-compression-with-macro-blocks.md)
Variable Bit Rate Color Compression with Macro Blocks is a compression format for sparse 3D color data that uses variable bits per weight (bpw) to optimize compression ratio, addressing the limitation of fixed bpw methods where theoretical optimal compression is constrained by header overhead. It sets itself apart from its sibling [Variable-Block Color Compression](1878-variable-block-color-compression.md) by introducing macro blocks to localize header offsets, thereby reducing the bit-width required for pointers and enabling efficient variable bit-rate encoding without prohibitive header sizes.

### [GPURealTimeBC6H](13886-gpurealtimebc6h.md)
GPURealTimeBC6H is a GPU-based real-time compressor for the BC6H texture format. It solves the problem of high-quality HDR texture compression by pruning the BC6H block mode search space to specific modes tailored for speed or quality presets. It sets itself apart from offline compressors by performing all arithmetic in log2 space to optimize for perceptual error after tone mapping, and by restricting the search to modes 11 (fast) or 2 and 6 (quality).

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** The source [S1, unofficial] claims that the method "outperforms previous attempts in both compression/quality" [S1, unofficial].
- **Strengths:** Low memory overhead, adaptive block sizes, simple decoding [S1, unofficial].
- **Limitations:** Encoding can be slow due to the iterative merging process. The quality depends heavily on the error threshold [S1, unofficial].
- **When to use:** When memory is a critical constraint and the data is sparse [S1, unofficial].
- **When not to use:** When real-time encoding is required and the data is dense [S1, unofficial].

## Background
The method was introduced in the context of sparse voxel DAGs and memory efficient compression of surface data [S1, unofficial]. It was developed as an alternative to mapping attributes to a DAG, offering a novel compression format for sparse 3D data [S1, unofficial].

## Sources
[S1] PDF On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
[S2] Real-time BC6H compression on GPU, https://github.com/knarkowicz/GPURealTimeBC6H, fetched 2026-10-27 (unofficial)
