# Streaming Volume Chunking

Also called: ITK streaming, Z-axis chunking

## Overview
Streaming Volume Chunking is a technique to process large 3D volumes by splitting them into smaller chunks along the Z-axis to fit within GPU texture size limits, processing them sequentially, and combining them for rendering [S1, unofficial].

## How it works
**Inputs:** A 3D volume dataset with dimensions `width`, `height`, and `depth`; a target `chunkSize` for the depth dimension; and original image metadata [S1, unofficial].
**Outputs:** A sequence of chunk objects ready for rendering, combined to form the final image [S1, unofficial].

**Data Structures:**
* **Chunk Object:** Contains `metadata` (original image metadata), `size` (array `[width, height, chunkDepth]`), and `data` (typed array of size `width * height * chunkDepth`) [S1, unofficial].

**Steps:**
1. Calculate the maximum number of chunks along the depth: `maxChunks = ceil(depth / chunkSize)` [S1, unofficial].
2. Initialize an empty list `chunks`.
3. Iterate through each chunk index $i$ from $0$ to `maxChunks` - $1$:
   a. Calculate the start and end Z coordinates: $z_{\text{start}} = i \times \text{chunkSize}$, $z_{\text{end}} = \min((i + 1) \times \text{chunkSize}, \text{depth})$ [S1, unofficial].
   b. Calculate the depth of the current chunk: $\text{chunkDepth} = z_{\text{end}} - z_{\text{start}}$ [S1, unofficial].
   c. Allocate a new array `chunkData` of size `width * height * chunkDepth` [S1, unofficial].
   d. Copy voxel data from the original image to the chunk: For each $z$ from $z_{\text{start}}$ to $z_{\text{end}} - 1$, $y$ from $0$ to `height` - $1$, and $x$ from $0$ to `width` - $1$: calculate `originalIndex` = $z \times \text{width} \times \text{height} + y \times \text{width} + x$, and `chunkIndex` = $(z - z_{\text{start}}) \times \text{width} \times \text{height} + y \times \text{width} + x$, then assign `chunkData[chunkIndex] = data[originalIndex]` [S1, unofficial].
   e. Create a chunk object containing the original image metadata, the new size `[width, height, chunkDepth]`, and the new `chunkData` [S1, unofficial].
   f. Append the chunk to `chunks`.
4. Reverse the order of the collected `chunks` to ensure they are combined from bottom to top [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def stream_volume_chunks(data, width, height, depth, chunk_size, metadata):
    """
    Splits a 3D volume into Z-axis chunks for streaming.
    
    Args:
        data: 1D array of voxel values, size width*height*depth.
        width: Volume width.
        height: Volume height.
        depth: Volume depth.
        chunk_size: Maximum depth for each chunk.
        metadata: Original image metadata object or dict.
        
    Returns:
        List of chunk objects, reversed (bottom to top).
    """
    max_chunks = math.ceil(depth / chunk_size)
    chunks = []
    
    for i in range(max_chunks):
        z_start = i * chunk_size
        z_end = min((i + 1) * chunk_size, depth)
        chunk_depth = z_end - z_start
        
        # Allocate chunk data
        chunk_data = [0] * (width * height * chunk_depth)
        
        # Copy voxel data
        for z in range(z_start, z_end):
            for y in range(height):
                for x in range(width):
                    original_index = z * width * height + y * width + x
                    chunk_index = (z - z_start) * width * height + y * width + x
                    chunk_data[chunk_index] = data[original_index]
        
        # Create chunk object
        chunk = {
            "metadata": metadata,
            "size": [width, height, chunk_depth],
            "data": chunk_data
        }
        chunks.append(chunk)
        
    # Reverse to ensure bottom-to-top combination
    chunks.reverse()
    return chunks
```

**Parameters:**
* `chunkSize`: Maximum depth for each chunk [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Boundary Conditions:** The last chunk may have a smaller depth than `chunkSize` [S1, unofficial].

## Subtopics

### [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md)
Loads chunks one by one, blocking until each is ready. Choose when simplicity is prioritized over performance.

### [Chunk Lifecycle Management](3987-chunk-lifecycle-management.md)
Manages the creation and destruction of chunks. Choose when memory usage needs to be strictly controlled.

### [Chunk-Based World Management & Asynchronous Loading](6440-chunk-based-world-management-asynchronous-loading.md)
Loads chunks in the background. Choose for smoother rendering in interactive applications.

### [Dynamic Channel & Timepoint Switching](8814-dynamic-channel-timepoint-switching.md)
Switches between different data channels or time points. Choose for multi-dimensional datasets.

### [Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md)
Streams based on view frustum extents. Choose for large scenes where only parts are visible.

## Operating characteristics

## Background

## Sources
[S1] mohammed-abo-arab/3D_WebGL_VolumeRendering, https://github.com/mohammed-abo-arab/3D_WebGL_VolumeRendering, fetched 2026-10-27 (unofficial)
