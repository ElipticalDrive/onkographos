# Spatial Hashing for Voxel Storage

Also called: Perfect Spatial Hashing for Voxels

## Overview
Spatial hashing for voxel storage replaces Run-Length Encoding (RLE) to enable $O(1)$ voxel lookup and support dynamic scenes and streaming [S1, unofficial]. It stores voxels as bitmasks for occupancy and a hash table for attributes, setting it apart from the linear lookup time of RLE approaches [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: 3D voxel position $(x, y, z)$ and voxel attributes (normal, color, reflectivity, etc.) [S1, unofficial].
*   Output: Attribute data retrieved in constant time [S1, unofficial].

**Data Structures:**
1.  **Bitmask:** A binary indicator (0/1) representing empty or full voxel status [S1, unofficial].
2.  **Hash Table $T$:** A contiguous array storing actual voxel attributes [S1, unofficial].
3.  **Hash Function $h(x,y,z)$:** A function mapping a 3D voxel position to a unique index in $T$ [S1, unofficial].

**Method:**
1.  **Hash Calculation:** Compute the hash index for a given voxel position $(x, y, z)$ using a 3D hash function $h$ [S1, unofficial].
    $$ i = h(x, y, z) $$
    The function $h$ must map the position to a unique location within table $T$ [S1, unofficial].
2.  **Lookup:** Access the attribute data at index $i$ in table $T$ [S1, unofficial].
    $$ \text{data} = T[i] $$
    This provides $O(1)$ constant time lookup [S1, unofficial].
3.  **Dynamic Recalculation (Hybrid GPU/CPU):** For dynamic scenes, transform individual voxels of objects on the GPU [S1, unofficial]. Recalculate the spatial hash table for the transformed positions using a hybrid CUDA (GPU) and SSE2 (CPU) approach to achieve real-time recalculation within milliseconds [S1, unofficial].

**Parameters:**
*   Memory overhead: Approximately 2 times the total number of voxels in the scene [S1, unofficial].

**Pitfalls:**
*   Historical literature notes spatial hashing as generally unsuitable for dynamic scenes due to fragmentation, but this implementation overcomes the issue via a hybrid GPU/CUDA + SSE2 approach for real-time recalculation [S1, unofficial].

## Subtopics

### [GPU-based Dynamic Voxel Transformation & Hash Recalculation](22444-gpu-based-dynamic-voxel-transformation-hash-recalculation.md)
Enables real-time transformation of dynamic voxel scenes by storing original positions in GPU memory, applying per-object transformation matrices on the GPU, and recalculating the spatial hash table for transformed positions in real-time.

## Operating characteristics
*   **Time Complexity:** $O(1)$ constant time lookup, compared to linear lookup time in RLE approaches [S1, unofficial].
*   **Memory Complexity:** Approximately 2 times the total number of voxels in the scene [S1, unofficial].
*   **Performance:** Real-time recalculation of spatial hash tables for scene blocks can be achieved within a few milliseconds using the hybrid GPU/CUDA + SSE2 approach [S1, unofficial].
*   **Strengths:** Extremely cheap constant time lookup; supports dynamic scenes and streaming new blocks of voxel data at world boundaries [S1, unofficial].
*   **Limitations:** Historical literature notes spatial hashing as generally unsuitable for dynamic scenes due to fragmentation, but this implementation overcomes the issue via a hybrid GPU/CUDA + SSE2 approach for real-time recalculation [S1, unofficial].

## Background
This method was implemented by a developer working on real-time voxel raytracing to replace Ken Silverman's original RLE approach [S1, unofficial]. It was developed to address the limitations of linear lookup in RLE approaches, enabling faster real-time recalculation for dynamic scenes and streaming [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
