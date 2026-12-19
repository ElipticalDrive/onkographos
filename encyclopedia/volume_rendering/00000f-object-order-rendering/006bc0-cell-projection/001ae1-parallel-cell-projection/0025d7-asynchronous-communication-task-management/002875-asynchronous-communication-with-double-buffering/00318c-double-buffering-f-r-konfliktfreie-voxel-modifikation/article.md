# Double-Buffering für konfliktfreie Voxel-Modifikation

Also called: Ping-Pong Buffering, Puffer-Alternierung, Shared Memory Double-Buffered Volume Buffer, Volumeold/Volumenew Swap, Vortex Double Buffer

## Overview
Double-buffering for conflict-free voxel modification prevents visual artifacts such as flickering and data corruption caused by concurrent read and write accesses to the same voxel data during simulation or rendering updates [S1, unofficial]. By maintaining two separate volume buffers and swapping them between computation phases, it ensures that every thread operates on a consistent, untainted state from the previous time step, thereby eliminating race conditions inherent in single-buffered parallel voxel movement [S2, unofficial]. This approach trades increased memory consumption for simplified parallel execution, though it still requires atomic operations to handle concurrent writes to the same destination voxel [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid representing the current state of the volume, a set of voxel movement vectors defined by position $\vec{p}_i$ and direction $\vec{h}_i$, and a double-buffered memory structure [S1, unofficial].
*   **Output:** A voxel grid representing the updated state for the next time step, stored in the destination buffer [S1, unofficial].

**Data Structures:**
The core data structure is a double-buffered volume container [S3, unofficial]. Based on the shared memory implementation, the layout is defined as:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
struct voxel_double_buffer_t {
    pixel_t volume[2][VOXELS_COUNT]; // Two pages of voxel data
    uint8_t page;                    // Index of the active buffer (0 or 1)
    uint8_t bits_per_channel;        // Color depth configuration
    uint16_t debug_flags;            // Debugging state
    uint16_t revolutions_per_minute; // Metadata (context-specific)
    uint16_t microseconds_per_frame; // Timing metadata
};
```
The essential fields for the method are `volume[2]` and `page` [S3, unofficial].

**Numbered Steps:**
1.  **Initialization:** Initialize two volume buffers, `Volumeold` and `Volumenew` [S1, unofficial].
2.  **Read and Delete:** For each voxel $i$ at position $\vec{p}_i$ with movement vector $\vec{h}_i$, read the voxel data from `Volumeold` and delete the voxel at $\vec{p}_i$ from `Volumeold` [S1, unofficial].
3.  **Write:** Write the voxel to the new position $\vec{p}_i + \vec{h}_i$ in `Volumenew` [S1, unofficial].
4.  **Swap:** Swap the buffers (`Volumeold` $\rightleftharpoons$ `Volumenew`) before each modification phase to prevent race conditions [S1, unofficial]. In shared memory implementations, this is achieved by toggling the page index: `page = !page` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_voxel_step(volume, active_page, voxels):
    src_idx = active_page
    dst_idx = 1 - active_page
    Volumeold = volume[src_idx]
    Volumenew = volume[dst_idx]
    # Clear destination buffer for the new time step
    for i in range(len(Volumenew)):
        Volumenew[i] = None
    for voxel in voxels:
        p_i = voxel.position
        h_i = voxel.direction
        if Volumeold[p_i] is not None:
            # Read and delete from source
            Volumeold[p_i] = None
            new_pos = p_i + h_i
            # Write to destination; concurrent writes to the same new_pos require atomic compare-and-swap [S2, unofficial]
            # atomic_compare_and_swap(Volumenew, new_pos, None, voxel)
    return dst_idx
```

**Parameters and Typical Values:**
*   **Buffer Count:** Always 2 [S1, unofficial][S2, unofficial].
*   **Memory Allocation:** Requires $2 \times N \times C$ bytes, where $N$ is the number of voxels and $C$ is the size of a voxel [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** The method doubles the required graphics memory compared to single-buffering [S1, unofficial].
*   **Write-Write Conflicts:** Double-buffering prevents read-write conflicts between time steps but does not inherently prevent two threads from writing to the same voxel in the same destination buffer simultaneously [S2, unofficial].
*   **Synchronization:** In shared memory contexts, the swap operation is performed by toggling the `page` index [S3, unofficial].

## Subtopics

### Ping-Pong Buffering
A general term for the technique of using two buffers and alternating between them as source and destination [G]. It is the fundamental mechanism enabling the conflict-free updates described here [G]. Choose this when you need to decouple reading from writing in iterative algorithms [G].

### Shared Memory Double-Buffered Volume Buffer
An implementation variant using POSIX shared memory (`shm_open`, `mmap`) to allow multiple processes to access the double-buffered volume [S3, unofficial]. It enables cross-process consistency for rendering and display decoupling [S3, unofficial]. Choose this when rendering and display are decoupled into separate processes [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The method processes each voxel once per time step, resulting in $O(N)$ time complexity where $N$ is the number of voxels [G].
*   **Memory Complexity:** The approach requires $O(2N)$ memory, doubling the footprint compared to a single buffer [S1, unofficial].
*   **Performance:** The technique requires atomic operations to handle concurrent writes to the same destination voxel, avoiding complex per-voxel locks but adding synchronization overhead [S2, unofficial].
*   **Strengths:** The method provides a simple implementation and guarantees a consistent state per thread [S2, unofficial].
*   **Limitations:** The primary limitations are the high memory cost and the need for additional synchronization for intra-buffer write conflicts [S1, unofficial][S2, unofficial].
*   **When to Use:** The method should be used when concurrent voxel modification is required and sufficient memory is available [G].
*   **When Not to Use:** The method should not be used when memory is extremely constrained [S1, unofficial].

## Background
The technique was applied in academic work on raycasting-based voxel rendering to resolve flickering artifacts from simultaneous read/write operations [S1, unofficial]. It was formalized in GPU-based voxel simulations to ensure algorithmic correctness without sacrificing parallelism [S2, unofficial]. The specific shared memory implementation was developed for embedded volumetric display systems to synchronize rendering and display controllers [S3, unofficial].

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S3] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
