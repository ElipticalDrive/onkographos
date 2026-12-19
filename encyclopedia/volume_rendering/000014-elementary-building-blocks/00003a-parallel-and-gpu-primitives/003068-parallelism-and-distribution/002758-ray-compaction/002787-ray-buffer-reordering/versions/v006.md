# Ray Buffer Reordering
## Overview
Ray Buffer Reordering rearranges the list of alive rays after compaction to improve spatial coherence and memory access patterns for subsequent traversal stages [S1, unofficial][S2, S3]. While [Ray Compaction](4039-ray-compaction.md) removes terminated rays, it leaves the remaining rays in arbitrary order [S1, unofficial]. Reordering groups rays that are spatially close or share traversal characteristics, reducing redundant memory loads and improving cache utilization [S2, S3]. It differs from [In-Kernel Stream Compaction (InK-Compact)](6991-in-kernel-stream-compaction-ink-compact.md) by focusing on data layout optimization rather than just list reduction [G].
## How it works
**Inputs and Outputs**: Input is a list of alive ray indices or ray packets, typically stored in a Structure of Arrays (SoA) layout [S1, unofficial]. Output is a reordered list of ray indices/packets where spatially or logically related rays are contiguous [S1, unofficial][S2, S3].

**Data Structures**:
*   **Alive Indices Buffer**: A 1D array storing ray IDs, using a double-buffering scheme with `current_index` and `next_index` to allow concurrent read/write operations without locks [S1, unofficial].
*   **Counter Buffer**: A single integer (or atomic counter) tracking the number of compacted rays [S1, unofficial].
*   **Ray Packet Reordering Buffer (RP-ROB)**: A buffer storing Candidate Ray Packets (CRP) before classification [S2].

**Numbered Steps**:
The method involves two distinct phases: a basic atomic-based reordering for general ray buffers and specialized reordering for ray packets in hardware-accelerated traversal [S1, unofficial][S2, S3].

1.  **Basic Atomic Reordering (General GPU)**: This approach uses atomic operations to assign new contiguous indices to alive rays, effectively compacting and reordering them in a single pass [S1, unofficial].
    ```python
    def re_order(alive_indices, B, current_index):
        counter = 0
        c_index = current_index
        n_index = (c_index + 1) % 2
        current_index = n_index
        for i in range(B):
            if alive_indices[i * 2 + c_index] >= 0:
                index = atomic_add(counter, 1)
                alive_temp = alive_indices[i * 2 + c_index]
                alive_indices[index * 2 + n_index] = alive_temp
        return current_index
    ```
2.  **Ray Packet Reordering based on Coarse Voxel Tags (Hardware Scheduler)**: Used in specialized coprocessors to reduce redundant loading of Coarse Voxel (CV) data [S2].
    *   Candidate Storage: Ray Packets (RPs) from the Coarse Traversal Unit (CTU) are stored as Candidate RPs (CRP) in the RP Reordering Buffer (RP-ROB) [S2].
    *   Classification: CRPs are classified based on their associated Coarse Voxel (CV) tag [S2].
    *   Clustering: CRPs with the same CV tag are grouped into Clustered CRPs (CCRP) [S2].
    *   Forwarding: The CCRPs are forwarded to the Fine Traversal Unit (FTU) [S2].
3.  **Shadow Ray Load Balancing Reordering**: Used to handle variable numbers of shadow rays per tile by splitting and reordering them into logical tiles [S3].
    *   Sorting: Sort the array of (primary ray, light tile number) pairs by tile number as the key [S3].
    *   Boundary Detection: Mark "hard boundaries" where the tile ID changes [S3].
    *   Segmented Scan: Perform a segmented scan on the boundary markers to count rays per tile [S3].
    *   Chunking: Mark "soft boundaries" to split large tiles into chunks that fit within the maximum rays per block ($r$) [S3].
    *   Compaction: Stream compact the valid rays to shrink the voxel list to the total number of required blocks ($C_{total}$) [S3].

**Formulas**:
*   **Total Thread Blocks for Shadow Rays**: $C_{total} = \sum_{j=1}^{N} \lceil R_j / r \rceil$, where $R_j$ is the number of rays in tile $j$, and $r$ is the maximum number of rays a thread block can handle efficiently [S3].

**Parameters**:
*   **$r$**: Maximum rays per thread block for shadow rays. Typical value: 3 (as per example in [S3]).
*   **Double Buffering**: 2 buffers are used to prevent read-write conflicts [S1, unofficial].

**Edge Cases and Pitfalls**:
*   **Atomic Contention**: In basic reordering, high contention on the atomic counter can become a bottleneck [G].
*   **Tile Imbalance**: Shadow rays may have highly variable counts per tile. Failing to split large tiles leads to thread block underutilization [S3].
*   **CV Tag Switches**: Without reordering, frequent switches between Coarse Voxel tags cause redundant memory loads and evictions [S2].
## Subtopics

### [Structure of Arrays (SoA) Ray Buffer](5453-structure-of-arrays-soa-ray-buffer.md)
The Structure of Arrays (SoA) Ray Buffer is a memory layout strategy for ray data optimized for GPU coalesced access, storing ray properties in separate contiguous arrays per attribute. It is chosen when memory bandwidth is the bottleneck and rays are processed in parallel threads [G]. It sets itself apart from Array of Structures (AoS) by ensuring that adjacent threads access adjacent memory locations for the same attribute [G].

### Ray Packet Reordering based on Coarse Voxel Tags
A scheduler stage that arranges Ray Packets (RPs) based on their coarse voxel (CV) tags to reduce redundant loading and eviction of identical CV data at CV boundaries [S2]. It is chosen in hardware-accelerated neural rendering pipelines [G]. It sets itself apart by operating on packet-level granularity and integrating with a Coarse Traversal Unit [S2]. It increases the average number of RPs processed per CV tag switch by a factor of 24.24x [S2].

### Shadow Ray Load Balancing
A strategy to handle varying numbers of shadow rays per tile by splitting heavily populated tiles into multiple logical tiles assigned to multiple CUDA blocks [S3]. It is chosen when shadow ray distribution is highly non-uniform [G]. It sets itself apart by using a sort-and-scan approach to dynamically partition work [S3]. It ensures that no thread block exceeds the maximum efficient ray count $r$ [S3].

## Operating characteristics
*   **Time Complexity**: Basic Atomic Reordering is $O(N)$ where $N$ is the number of rays, dominated by atomic operations [G]. Shadow Ray Reordering is $O(N \log N)$ due to sorting, followed by $O(N)$ for scan and compact [S3].
*   **Memory Complexity**: $O(N)$ for storing the reordered indices/buffers [S1, unofficial][S3].
*   **Measured Performance**: Ray Packet Reordering increases the average number of RPs processed per CV tag switch by 24.24x [S2]. It attains an average of 3.89 and 3.48 simultaneous rays per RP during coarse and fine traversal, respectively [S2].
*   **Scaling**: Not given in the sources.
*   **Strengths**: Reduces redundant memory loads, improves cache hit rates, balances workload for shadow rays [S1, unofficial][S2, S3].
*   **Limitations**: Adds overhead of sorting or atomic operations; requires additional buffer space for double-buffering or temporary storage [S1, unofficial][S2, S3].
*   **When to use**: Use basic atomic reordering for general GPU ray buffers [S1, unofficial]. Use Ray Packet Reordering in hardware-accelerated neural rendering pipelines [S2]. Use Shadow Ray Load Balancing when shadow ray distribution is highly non-uniform [S3].
## Background
The basic atomic reordering is implemented in unofficial renderers like the Taichi NGP Renderer [S1, unofficial]. The Ray Packet Reordering based on Coarse Voxel Tags was introduced in an energy-efficient edge coprocessor for neural rendering [S2]. Shadow Ray Load Balancing was proposed in the context of raytracing dynamic scenes on the GPU using grids [S3].
## Sources
[S1] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S2] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
[S3] Raytracing dynamic scenes on the GPU using grids, https://ieeexplore.ieee.org/abstract/document/5728799/, fetched 2026-10-25
