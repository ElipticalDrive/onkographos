# LOD Error Calculation for Chunk Streaming

Also called: Chunk Streaming LOD Error

## Overview
This method calculates a scalar error metric to determine the appropriate Level of Detail (LOD) for volumetric chunks during on-demand streaming [S1]. It solves the problem of balancing visual fidelity against VRAM constraints by comparing a size-weighted threshold against the camera-to-chunk distance [S1]. It differs from sibling methods like [Level-of-Detail Selection](6114-level-of-detail-selection.md) by using a simple linear distance-based heuristic rather than complex statistical error estimation, making it suitable for real-time GPU-driven voxel pipelines [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `ChunkSize` (scalar, e.g., voxel dimensions or world units), `StreamingFactor` (scalar multiplier), `ChunkCenterPos` (3D vector), `CameraPos` (3D vector) [S1].
*   **Output:** `LODError` (scalar) [S1].

**Data Structures:**
Chunks are organized in a scene graph structure, specifically multiple shallow Sparse Voxel DAGs (SVDAGs) to reduce indirect jumps [S1]. No complex data structures are required for the calculation itself [G].

**Parameters:**
*   `StreamingFactor`: A predefined scalar multiplier. A larger value increases the threshold for subdivision, resulting in finer details at greater distances but requiring more VRAM [S1].
    *   Typical value: $2.0$ [S1].

**Formula:**
The LOD error is calculated as:
$$
\text{LODError} = (\text{ChunkSize} \times \text{StreamingFactor}) - ||\text{ChunkCenterPos} - \text{CameraPos}||
$$
Where $||\cdot||$ denotes the Euclidean distance [S1].

**Steps:**
1.  Calculate the Euclidean distance $D$ between the camera position and the chunk center:
    $$ D = ||\text{ChunkCenterPos} - \text{CameraPos}|| $$
2.  Compute the threshold $T$ by multiplying the chunk size by the streaming factor:
    $$ T = \text{ChunkSize} \times \text{StreamingFactor} $$
3.  Calculate the error:
    $$ \text{LODError} = T - D $$
4.  Evaluate the result:
    *   If $\text{LODError} > 0$: Further subdivision of the chunk is necessary [S1].
    *   If $\text{LODError} < 0$: The chunk is marked as needing to be loaded [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_lod_error_and_action(chunk_size: float, streaming_factor: float, chunk_center: list, camera_pos: list) -> tuple:
    """
    Calculate LOD error for a volumetric chunk and determine the loading action.
    
    Args:
        chunk_size: Scalar size of the chunk (e.g., side length in world units).
        streaming_factor: Multiplier for chunk size (typical value 2.0).
        chunk_center: List of 3 floats [x, y, z] representing chunk center.
        camera_pos: List of 3 floats [x, y, z] representing camera position.
        
    Returns:
        tuple: (lod_error: float, action: str). 'SUBDIVIDE' if error > 0, 'LOAD' if error < 0.
    """
    # Step 1: Calculate Euclidean distance
    dx = chunk_center[0] - camera_pos[0]
    dy = chunk_center[1] - camera_pos[1]
    dz = chunk_center[2] - camera_pos[2]
    distance = math.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Step 2: Calculate threshold
    threshold = chunk_size * streaming_factor
    
    # Step 3: Calculate error
    lod_error = threshold - distance
    
    # Step 4: Evaluate result
    if lod_error > 0:
        action = 'SUBDIVIDE'
    elif lod_error < 0:
        action = 'LOAD'
    else:
        # Edge case: error is exactly 0.
        # Sources do not specify behavior for exactly 0.
        # [G] Default to LOAD to avoid infinite subdivision loops.
        action = 'LOAD'
        
    return lod_error, action
```

**Edge Cases and Pitfalls:**
*   **Zero Distance:** If the camera is exactly at the chunk center, distance is 0. The error equals the threshold. This is valid and triggers subdivision if the threshold is positive [G].
*   **Exact Zero Error:** The sources do not specify behavior for $\text{LODError} = 0$. [G] In practice, this should be treated as 'LOAD' consistently to avoid oscillation.
*   **VRAM Management:** When VRAM is constrained, prioritize loading chunks with higher LOD levels to allow direct removal of all associated child blocks, freeing VRAM [S1]. When VRAM is sufficient, prioritize loading chunks closer to the player [S1].

## Subtopics

### Root Geometric Error Resolution
This variant calculates the geometric error for the root node of a splat-based hierarchy (e.g., 3D Gaussian Splatting converted to tiles) rather than a voxel chunk [S2, unofficial]. It is used when the root node's error needs to be estimated based on minimum geometric error constraints or diagonal dimensions [S2, unofficial].
*   **Steps:**
    1.  If `params.minGeometricError` is finite and $> 0.0$, return `rootGeometricErrorFromMinLevel(params.minGeometricError, lodMaxDepth, params.samplingRatePerLevel)` with source 'configured_min_geometric_error' [S2, unofficial].
    2.  If `rootNode.ownError` is finite and $> 0.0$, calculate diagonal `diag = sqrt(ex[0]^2 + ex[1]^2 + ex[2]^2)`, return `Math.max(rootNode.ownError, diag * 1e-6, 1e-6)` with source 'estimated_root_simplify' [S2, unofficial].
    3.  Fallback: if `splatCount <= 1`, return `Math.max(diag * 1e-6, 1e-6)`. Else, return `Math.max(diag * 0.125, diag * 1e-6, 1e-6)` with source 'estimated_root_fallback' [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(1)$ per chunk. The calculation involves a fixed number of arithmetic operations and one square root [G].
*   **Memory:** $O(1)$ auxiliary memory. No additional data structures are needed for the calculation [G].

**Measured Performance:**
At a voxel resolution of $64^3$, with ten billion voxels, the method completed rendering in an average of 6 milliseconds per frame [S1]. The increase in rendering time was smooth as voxel scale increased [S1].

**Strengths and Limitations:**
*   **Strengths:** Suitable for GPU-driven pipelines that use shallow SVDAGs to reduce indirect jumps [S1]. Simple to implement and debug [G].
*   **Limitations:** The linear distance heuristic may not accurately reflect perceptual error for all scene types [G]. It relies heavily on the tuning of `StreamingFactor` [S1]. It does not account for occlusion or content complexity within the chunk, only its size and distance [G].

**When to Use:**
Use this method for open-world voxel games or large-scale volumetric scenes where performance is critical and a simple distance-based LOD heuristic is sufficient to manage VRAM and streaming [S1].

**When Not to Use:**
Not given in the sources.

## Background
Proposed in the Aokana framework for GPU-driven voxel rendering in open-world games [S1]. It references Ubisoft's GPU-Driven rendering pipelines to organize scenes with shallow SVDAGs [S1]. The `StreamingFactor` was set to $2.0$ for the Greenfield scene evaluation [S1]. One cube in Minecraft corresponds to one voxel in the implementation [S1].

## Sources
[S1] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S2] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
