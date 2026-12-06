# LOD Error Calculation for Chunk Streaming

Also called: Chunk Streaming LOD Error

## Overview
This method selects the Level of Detail (LOD) for volumetric chunks in a streaming pipeline by comparing a geometric error metric against a distance-based threshold [S1]. It balances visual fidelity with VRAM constraints by deciding whether to subdivide a chunk or load it at its current resolution [S1]. It differs from statistical methods like [Histogram Spectra for LOD Selection](11687-histogram-spectra-for-lod-selection.md) by using a simple geometric distance formula rather than precomputed data histograms to estimate error [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `ChunkSize` (scalar, side length in world units), `StreamingFactor` (scalar multiplier), `ChunkCenterPos` (3D vector), `CameraPos` (3D vector) [S1].
*   **Output:** `LODError` (scalar) [S1]. The sign of this value dictates the streaming action [S1].

**Data Structures:**
No complex data structures are required for the calculation itself; the calculation is performed per chunk [G].

**Steps:**
1.  Calculate the Euclidean distance between the camera and the chunk center:
    $$ d = ||\text{ChunkCenterPos} - \text{CameraPos}|| $$
2.  Calculate the LOD Error using the formula:
    $$ \text{LODError} = (\text{ChunkSize} \times \text{StreamingFactor}) - d $$
3.  Evaluate `LODError`:
    *   If `LODError > 0`: The chunk is too large for the current distance, so further subdivision is necessary to reduce the effective `ChunkSize` for the next level [S1].
    *   If `LODError < 0`: The chunk is sufficiently small, so it is marked as needing to be loaded at its current LOD [S1].

**Parameters:**
*   **StreamingFactor:** A scalar multiplier for chunk size that controls the granularity of detail at distance [S1]. A larger value results in finer details at greater distances but requires more VRAM [S1]. Typical value: $2.0$ [S1].

**Edge Cases and Pitfalls:**
*   **VRAM Management:** When VRAM space is sufficient, chunks closer to the player should be prioritized for loading to ensure high fidelity near the camera [S1].
*   **Subdivision Priority:** When determining loading order, prioritize loading chunks with higher LOD levels (coarser granularity) first to allow direct removal of all associated child blocks from memory, freeing up VRAM [S1].
*   **Zero Distance:** If the camera is inside a chunk, $d=0$, resulting in a positive error that triggers subdivision, which is expected behavior for hierarchical structures [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

SUBDIVIDE = "subdivide"
LOAD = "load"

def calculate_lod_error(chunk_size: float, streaming_factor: float, chunk_center_pos: tuple, camera_pos: tuple) -> float:
    """
    Calculates the LOD error for a volumetric chunk.
    
    Args:
        chunk_size: The side length of the chunk in world units.
        streaming_factor: Scalar multiplier for chunk size (typically 2.0).
        chunk_center_pos: 3D position of the chunk center.
        camera_pos: 3D position of the camera.
        
    Returns:
        LODError: Positive value indicates need for subdivision; negative indicates ready for loading.
    """
    distance = math.sqrt(sum((c - p) ** 2 for c, p in zip(chunk_center_pos, camera_pos)))
    return (chunk_size * streaming_factor) - distance

def process_chunk_streaming(chunk_size: float, streaming_factor: float, chunk_center_pos: tuple, camera_pos: tuple) -> str:
    """
    Determines the action to take for a chunk based on LOD error.
    """
    lod_error = calculate_lod_error(chunk_size, streaming_factor, chunk_center_pos, camera_pos)
    if lod_error > 0:
        return SUBDIVIDE
    else:
        return LOAD
```

## Subtopics

### Root Geometric Error Resolution
This variant calculates the geometric error for the root node of a tile hierarchy, often used in 3D Gaussian Splatting or tile-based streaming contexts [S2, unofficial]. It determines the base error before refinement [G].
*   **Step 1:** If `params.minGeometricError` is finite and $> 0.0$, return `rootGeometricErrorFromMinLevel(params.minGeometricError, lodMaxDepth, params.samplingRatePerLevel)` with source 'configured_min_geometric_error' [S2, unofficial].
*   **Step 2:** If `rootNode.ownError` is finite and $> 0.0$, calculate diagonal `diag = sqrt(ex[0]^2 + ex[1]^2 + ex[2]^2)`, return `Math.max(rootNode.ownError, diag * 1e-6, 1e-6)` with source 'estimated_root_simplify' [S2, unofficial].
*   **Step 3 (Fallback):** If `splatCount <= 1`, return `Math.max(diag * 1e-6, 1e-6)`. Else, return `Math.max(diag * 0.125, diag * 1e-6, 1e-6)` with source 'estimated_root_fallback' [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per chunk, as the calculation involves basic arithmetic and a vector norm [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Performance:** The method is extremely lightweight and suitable for GPU-driven pipelines where many chunks are evaluated per frame [G]. In tests on large-scale voxel scenes (up to 10 billion voxels at 64^3 resolution), this approach contributed to real-time rendering times of approximately 6 milliseconds per frame [S1].
*   **Strengths:** Simple to implement with low computational overhead; effective for uniform voxel grids where chunk size is constant [G].
*   **Limitations:** Does not account for data complexity or content variation within the chunk, assuming uniform importance across the chunk [G]. The `StreamingFactor` must be tuned manually for different scenes [G].
*   **When to use:** Uniform voxel datasets (e.g., Minecraft-like worlds) where geometric distance is the primary driver of visual quality [G].
*   **When not to use:** Heterogeneous data where some regions contain high-frequency detail regardless of distance, or when VRAM constraints require content-aware LOD selection [G].

## Background
This method is implemented in the **Aokana** framework, a GPU-driven voxel rendering system for open-world games [S1]. The framework references the GPU-Driven rendering pipelines shared by Ubisoft [Haar and Aaltonen 2015] but adapts them for voxel data [S1]. The framework was evaluated on the Greenfield scene, where one cube corresponds to one voxel, though dataset construction was limited to 8K resolution [S1]. The method allows for efficient VRAM management by prioritizing the loading of coarser LODs to free up memory from child blocks [S1].

## Sources
[S1] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S2] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
