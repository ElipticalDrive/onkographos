# GPU-based Dynamic Voxel Transformation with Spatial Hashing

Also called: CUDA + SSE2 Spatial Hash Recalculation, Hybrid GPU/CPU Voxel Transformation

## Overview
This method enables real-time transformation of dynamic voxel scenes by storing original voxel meshes independently in GPU memory, applying per-object transformation matrices on the GPU, and recalculating a perfect spatial hash table for the transformed positions in real-time [S1, unofficial]. It distinguishes itself from static spatial hashing by avoiding precision loss from transforming already-transformed integer positions, and from octrees and uniform grids by offering $O(1)$ lookup times with significantly lower memory overhead for sparse data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Original voxel mesh data stored in GPU memory, per-object transformation matrices, and the current spatial hash table structure [S1, unofficial].
*   **Output:** Updated spatial hash table mapping transformed 3D voxel positions to unique data locations, and the transformed voxel positions themselves [S1, unofficial].

**Data Structures:**
1.  **Original Voxel Mesh:** Stored in GPU global memory, containing the imported state of each voxel and associated attributes (normal, color, reflectivity) [S1, unofficial].
2.  **Perfect Spatial Hash Table ($T$):** A structured buffer where each entry corresponds to a unique 3D voxel position, containing actual voxel data such as normal, color, and reflectivity [S1, unofficial]. Its size is approximately 2 times the total number of voxels in the scene [S1, unofficial].
3.  **Hash Function ($h(x,y,z)$):** A 3D hash function that maps integer voxel coordinates $(x,y,z)$ to a unique index in $T$ [S1, unofficial].

**Steps:**
1.  **Store Originals:** Keep all voxel meshes in their original, untransformed imported state in GPU memory [S1, unofficial].
2.  **GPU Transformation:** Launch a CUDA kernel to process each voxel of every object in parallel [S1, unofficial]. For each voxel, read the original integer position $(x_0, y_0, z_0)$ and the object's transformation matrix $M$, then compute the new transformed position $(x', y', z') = M \cdot [x_0, y_0, z_0, 1]^T$ [S1, unofficial].
3.  **Hash Recalculation:** Use a hybrid CPU/GPU approach where the GPU performs the parallel transformation and the CPU accelerates the hash table recalculation using SSE2 instructions [S1, unofficial]. The CPU iterates through the newly transformed voxel positions and inserts them into $T$ using $h(x', y', z')$ [S1, unofficial]. This recalculation completes within a few milliseconds [S1, unofficial].
4.  **Scene Update:** The scene reflects the transformed positions, and creating or removing sets of new voxels is supported by the pipeline [S1, unofficial].

**Formulas:**
*   Transformed Position: $\mathbf{p}' = M \mathbf{p}$, where $\mathbf{p} = [x, y, z, 1]^T$ is the homogeneous original position and $M$ is the $4 \times 4$ transformation matrix [S1, unofficial].
*   Hash Index: $idx = h(x', y', z')$, where $h$ maps to a unique location in $T$ [S1, unofficial].

**Parameters:**
*   **Hash Table Size:** $\approx 2 \times N_{\text{voxels}}$, where $N_{\text{voxels}}$ is the total number of active voxels [S1, unofficial].
*   **Voxel Surface Width:** To mitigate artifacts from integer rounding errors during rotation, each voxel surface should be at least 3 or 4 voxels wide [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** Transforming voxels already in GPU memory (i.e., transforming already-transformed integer positions) causes severe rounding errors and holes because integer absolute positions multiplied by floating-point transformation matrices lose precision [S1, unofficial]. **Solution:** Always transform from the stored original integer state [S1, unofficial].
*   **Artifacts:** Bresenham's approximation algorithm and rotation rounding can cause surface holes [S1, unofficial]. Mitigated by ensuring voxel surfaces are sufficiently thick (3-4 voxels) [S1, unofficial].
*   **Performance:** Hash recalculation must be fast enough for real-time interaction [S1, unofficial]. The hybrid CUDA/SSE2 approach is critical for achieving millisecond-level recalculation times [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Lookup is $O(1)$ due to perfect spatial hashing [S1, unofficial]. Transformation and hash recalculation are parallelized on the GPU (CUDA) and accelerated on the CPU (SSE2), completing in a few milliseconds for typical scenes [S1, unofficial].
*   **Memory Complexity:** The spatial hash table requires approximately 2 times the memory of the total number of voxels in the scene [S1, unofficial]. Original voxel meshes are stored independently in GPU memory [S1, unofficial].
*   **Strengths:** Constant time lookup, efficient storage for sparse data compared to uniform grids, avoids costly tree traversal of octrees, real-time dynamic transformation capability [S1, unofficial].
*   **Limitations:** Requires recalculation of the hash table for any dynamic changes, potential for precision artifacts if not handled correctly (mitigated by the specific approach), hybrid CPU/GPU coordination complexity [S1, unofficial].
*   **When to Use:** Real-time voxel raytracing with dynamic objects where constant lookup time and sparse storage are prioritized [S1, unofficial].

## Background
This technique was developed by IJs (IJsbrand van der Woude) in 2008 as part of the development of a real-time voxel raytracer [S1, unofficial]. It was discussed in the context of Ken Silverman's voxel raytracing development forum [S1, unofficial]. The author noted that while various papers on spatial hashing deemed it unsuitable for dynamic scenes, this hybrid approach demonstrated its viability for real-time applications [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
