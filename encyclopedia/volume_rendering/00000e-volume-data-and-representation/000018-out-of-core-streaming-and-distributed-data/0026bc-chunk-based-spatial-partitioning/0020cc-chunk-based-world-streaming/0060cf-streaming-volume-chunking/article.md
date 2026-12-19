# Streaming Volume Chunking

Also called: ITK streaming, Z-axis chunking

## Overview
Streaming Volume Chunking processes large 3D volumes by splitting them into smaller chunks along the Z-axis to fit within GPU texture size limits, processing them sequentially, and combining them for rendering [S1, unofficial]. It addresses the problem of GPU memory constraints when handling datasets larger than the maximum supported 3D texture dimensions [G]. Unlike [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md) which may load chunks on-demand during rendering, this method iterates through chunks in a fixed order, and differs from [Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md) by strictly partitioning along a single axis (Z) rather than arbitrary spatial extents [G].

## How it works
**Inputs:** A 3D volume dataset defined by dimensions `width`, `height`, and `depth`, stored in a linear array `data` [G].
**Outputs:** A sequence of chunk objects, each containing voxel data, metadata, and dimensions, ordered for rendering [G].

**Data Structures:**
*   `Chunk`: An object containing:
    *   `originalImageMetadata`: Metadata from the source volume [S1, unofficial].
    *   `size`: An array `[width, height, chunkDepth]` [S1, unofficial].
    *   `chunkData`: A typed array (e.g., `Int16Array`) of size `width * height * chunkDepth` [S1, unofficial].

**Parameters:**
*   `chunkSize`: The maximum depth allowed per chunk, typically derived from `max3DTextureSize` or a user-defined limit [S1, unofficial].

**Steps:**
1.  Calculate the maximum number of chunks along the depth axis:
    $$ \text{maxChunks} = \lceil \text{depth} / \text{chunkSize} \rceil $$ [S1, unofficial]
2.  Initialize an empty list `chunks`.
3.  Iterate through each chunk index $i$ from $0$ to $\text{maxChunks} - 1$:
    a.  Calculate the start and end Z coordinates for the current chunk:
        $$ z_{\text{start}} = i \times \text{chunkSize} $$
        $$ z_{\text{end}} = \min((i + 1) \times \text{chunkSize}, \text{depth}) $$ [S1, unofficial]
    b.  Calculate the depth of the current chunk:
        $$ \text{chunkDepth} = z_{\text{end}} - z_{\text{start}} $$ [S1, unofficial]
    c.  Allocate a new array `chunkData` of size `width * height * chunkDepth` [S1, unofficial].
    d.  Copy voxel data from the original `data` array to `chunkData`:
        For each $z$ from $z_{\text{start}}$ to $z_{\text{end}} - 1$:
        For each $y$ from $0$ to `height` - 1:
        For each $x$ from $0$ to `width` - 1:
        $$ \text{originalIndex} = z \times \text{width} \times \text{height} + y \times \text{width} + x $$
        $$ \text{chunkIndex} = (z - z_{\text{start}}) \times \text{width} \times \text{height} + y \times \text{width} + x $$
        $$ \text{chunkData}[\text{chunkIndex}] = \text{data}[\text{originalIndex}] $$ [S1, unofficial]
    e.  Create a `Chunk` object with `originalImageMetadata`, `size` = [`width`, `height`, `chunkDepth`], and `chunkData` [S1, unofficial].
    f.  Append the `Chunk` to `chunks`.
4.  Reverse the order of the `chunks` list to ensure they are combined from bottom to top during rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stream_volume_chunks(data, width, height, depth, chunk_size, metadata=None):
    """
    Splits a 3D volume into Z-axis chunks.
    
    Args:
        data: Linear array of voxel values.
        width: Volume width.
        height: Volume height.
        depth: Volume depth.
        chunk_size: Maximum depth per chunk.
        metadata: Original image metadata.
        
    Returns:
        List of Chunk dicts, reversed order (bottom to top).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
        
    max_chunks = (depth + chunk_size - 1) // chunk_size
    chunks = []
    
    for i in range(max_chunks):
        z_start = i * chunk_size
        z_end = min((i + 1) * chunk_size, depth)
        chunk_depth = z_end - z_start
        
        chunk_data = [0] * (width * height * chunk_depth)
        
        for z in range(z_start, z_end):
            for y in range(height):
                for x in range(width):
                    original_index = z * width * height + y * width + x
                    chunk_index = (z - z_start) * width * height + y * width + x
                    chunk_data[chunk_index] = data[original_index]
        
        chunk = {
            "originalImageMetadata": metadata,
            "size": [width, height, chunk_depth],
            "chunkData": chunk_data
        }
        chunks.append(chunk)
        
    chunks.reverse()
    return chunks
```

**Edge Cases and Pitfalls:**
*   **Precision:** Integer arithmetic is used for indices. Ensure `width * height * depth` does not exceed the maximum integer size for the chosen array type if the original data is not chunked first [G].
*   **Boundaries:** The last chunk may have a `chunkDepth` smaller than `chunk_size`. The `min` function handles this [S1, unofficial].
*   **Degenerate Input:** If `depth` is 0, `maxChunks` is 0, and an empty list is returned [S1, unofficial]. If `chunk_size` is 0, division by zero occurs; the pseudocode guards against this [G].

## Subtopics

### [Video Chunk Transmission Model](24569-video-chunk-transmission-model.md)
A semantic communication framework for transmitting 3D human face content over bandwidth-constrained links. It treats video chunks as the basic transmission unit and uses NeRF as a shared semantic knowledge base to send essential feature bit-streams rather than raw image data. It is chosen when optimizing reconstruction quality under strict latency and rate constraints for dynamic 3D facial geometry.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the total number of voxels, as each voxel is copied exactly once [G].
*   **Memory Complexity:** $O(N)$ for the original data plus $O(\text{chunk\_size} \times \text{width} \times \text{height})$ for the current chunk being processed. The total memory footprint is dominated by the original dataset if all chunks are stored, but can be $O(\text{chunk\_size} \times \text{width} \times \text{height})$ if chunks are processed and discarded sequentially [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with volume size. Performance is limited by memory bandwidth during the copy phase [G].
*   **Strengths:** Simple to implement; fits within strict GPU texture size limits; predictable memory usage [G].
*   **Limitations:** Only partitions along Z-axis; may not be optimal for all viewing angles or data access patterns; requires reversing chunks for correct rendering order [S1, unofficial].
*   **When to use:** When GPU texture size limits are the primary constraint and the volume is static [G].
*   **When not to use:** When dynamic loading based on view frustum is required ([Synchronous Chunk Loading](3904-synchronous-chunk-loading.md)) or when arbitrary spatial partitioning is needed ([Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md)) [G].

## Background
Streaming Volume Chunking, also known as ITK streaming or Z-axis chunking, is a technique used in 3D volume rendering to handle datasets that exceed GPU memory or texture size limits [S1, unofficial]. The method is particularly useful in web-based medical imaging or scientific visualization where large 3D datasets must be rendered in a browser environment with limited GPU resources [G].

## Sources
[S1] mohammed-abo-arab/3D_WebGL_VolumeRendering, https://github.com/mohammed-abo-arab/3D_WebGL_VolumeRendering, fetched 2026-10-27 (unofficial)
