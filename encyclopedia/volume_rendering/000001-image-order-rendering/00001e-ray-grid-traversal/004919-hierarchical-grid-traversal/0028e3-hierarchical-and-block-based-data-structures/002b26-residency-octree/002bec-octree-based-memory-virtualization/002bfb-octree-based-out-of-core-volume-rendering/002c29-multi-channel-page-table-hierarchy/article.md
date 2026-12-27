# Multi-Channel Page-Table Hierarchy

Also called: GPU-driven page-table hierarchy, Multi-Resolution Page Directory, Multi-channel multi-resolution page table hierarchy, Page-table approach, Sarton et al. approach

## Overview
The Multi-Channel Page-Table Hierarchy is a GPU-driven data structure that virtualizes a bricked multi-resolution, multi-channel volume via a paged 3D address space [S1, unofficial][S2]. It solves the problem of managing brick residency and performing address translation for out-of-core volume rendering without traversing a tree structure [S1, unofficial]. Unlike the [Residency Octree](5269-residency-octree.md), which uses an octree for hierarchical culling, the page-table hierarchy treats each brick as an independent chunk, allowing direct access to any brick in the dataset [S1, unofficial]. It extends the single-channel page-table approach by maintaining one page-table hierarchy per channel, all sharing a single brick cache [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Virtual multi-resolution, multi-channel address $(l, c, p)$, where $l$ is the resolution level, $c$ is the channel index, and $p \in [0, 1)^3$ are normalized floating-point coordinates [S1, unofficial][S2].
*   **Output:** Physical voxel address within the brick cache, or a cache miss signal if the brick is not resident [S1, unofficial][S2].

**Data Structures:**
1.  **Page-Table Hierarchy:** Stored as a single 3D texture in `rgba32uint` format [S1, unofficial].
    *   Each pixel represents a page (brick) for a specific channel and resolution level [S1, unofficial].
    *   **RGB Channels:** Store a 3D offset ($o_b$) into the brick cache if the brick is resident [S1, unofficial].
    *   **Alpha Channel:** Stores a state flag indicating whether the brick is `MAPPED` (resident), `UNMAPPED` (not resident), or `EMPTY` (contains only zero values) [S1, unofficial].
2.  **Page-Table Metadata Buffer:** A GPU buffer storing an array of metadata for each page table, including its 3D offset ($o_{l,c}$) within the main 3D texture [S1, unofficial].
3.  **Brick Cache:** A single-channel 3D texture (e.g., `r8unorm`) storing the actual brick data [S1, unofficial]. All bricks have the same size in voxels ($b$) [S1, unofficial][S2].
4.  **Request Buffer:** A 3D texture in `r32uint` format with the same resolution as the page-table hierarchy [S1, unofficial]. It stores the timestamp (frame number) when each page was last requested [S1, unofficial].
5.  **Brick ID:** An unsigned 32-bit integer used to communicate cache misses to the CPU [S1, unofficial].
    *   **Bits 0-7 (8 bits):** Page-table index (index into the metadata buffer) [S1, unofficial].
    *   **Bits 8-31 (24 bits):** Spatial offset (8 bits each for x, y, z coordinates) of the brick relative to the origin within its channel and resolution [S1, unofficial].

**Algorithm Steps:**

1.  **Compute Page Address:**
    Calculate the address of the page in the page table for resolution level $l$ and channel $c$ [S1, unofficial].
    $$ p_{vptl,c} = o_{l,c} + \lfloor p \circ v_{ptl} \rfloor $$
    Where:
    *   $o_{l,c}$ is the page table offset in $\mathbb{Z}^3$ [S1, unofficial].
    *   $v_{ptl}$ is the page table extent in $\mathbb{N}^3$ [S1, unofficial].
    *   $\circ$ is element-wise product [S1, unofficial].
    *   $\lfloor \cdot \rfloor$ is element-wise flooring [S1, unofficial].

2.  **Retrieve Brick Offset:**
    Sample the page at $p_{vptl,c}$ from the page-table hierarchy texture [S1, unofficial].
    *   If the state flag indicates `EMPTY` or `UNMAPPED`, trigger a cache miss [S1, unofficial].
    *   If `MAPPED`, extract the brick offset $o_b$ from the RGB channels [S1, unofficial].

3.  **Compute Voxel Address in Brick:**
    Calculate the local address within the brick [S1, unofficial].
    $$ p_b = o_b + \lfloor p \circ v_l \rfloor \mod b $$
    Where:
    *   $v_l$ is the volume extent at resolution level $l$ [S1, unofficial].
    *   $b$ is the brick size in voxels [S1, unofficial].
    *   $\mod$ is element-wise modulo [S1, unofficial].

4.  **Handle Cache Misses (Asynchronous):**
    *   Write the current frame timestamp to the Request Buffer at the page address [S1, unofficial].
    *   Generate a Brick ID encoding the channel, resolution, and spatial position [S1, unofficial][S2].
    *   The CPU reads the Request Buffer asynchronously (with at least a one-frame delay) to identify bricks to load [S1, unofficial].
    *   If the mapping between GPU-resident channels and dataset channels changes, a list of mappings with timestamps is used to correctly translate local brick IDs to global brick IDs [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained texture simulation for implementation
class Texture3D:
    def __init__(self, shape, default=0):
        self.shape = shape
        self.data = {}
        self.default = default
    def sample(self, coord):
        return self.data.get(tuple(coord), self.default)
    def write(self, coord, value):
        self.data[tuple(coord)] = value

# Constants and globals defined for implementation
EMPTY = 0
UNMAPPED = 1
MAPPED = 2

# Page table extents per resolution level (list of vec3)
v_ptl_extents = [...] 
# Volume extents per resolution level (list of vec3)
v_l_extents = [...] 
# Constant brick voxel dimension
brick_size = 64 
# 3D offsets of each page table within the main texture (dict keyed by (l, c))
page_table_offsets = {} 
# Main texture storing page states and brick offsets
page_table_texture = Texture3D(shape=(...), default=(0,0,0,0))
# Texture storing actual brick data
brick_cache = Texture3D(shape=(...), default=0.0)
# Texture storing request timestamps
request_buffer = Texture3D(shape=(...), default=0)
# Current frame number
current_frame = 0

def get_voxel(p, l, c):
    # 1. Compute page address in the 3D texture
    # p in [0,1)^3, v_ptl_extents[l] is the page table extent for level l
    offset = page_table_offsets[(l, c)]
    page_address = offset + floor(p * v_ptl_extents[l])

    # 2. Sample page state and brick offset
    page = page_table_texture.sample(page_address)
    state = page[3]
    brick_offset = page[:3]

    if state == EMPTY or state == UNMAPPED:
        # 3. Record cache miss with timestamp
        request_buffer.write(page_address, current_frame)

        # 4. Generate 32-bit brick ID for CPU communication
        # 8 bits for page-table index, 24 bits for spatial offset
        page_table_index = c * len(v_ptl_extents) + l
        spatial_offset = page_address - offset
        brick_id = (spatial_offset[0] | (spatial_offset[1] << 8) | (spatial_offset[2] << 16)) | (page_table_index << 24)

        return brick_id # Signal cache miss to CPU

    # 5. Compute voxel address within the brick
    # p in [0,1)^3, v_l_extents[l] is volume extent, brick_size is constant
    local_voxel = floor(p * v_l_extents[l]) % brick_size
    physical_address = brick_offset + local_voxel

    # 6. Fetch from brick cache
    voxel_data = brick_cache.sample(physical_address)
    return voxel_data
```

**Parameters:**
*   **Brick Size ($b$):** Constant for all bricks [S1, unofficial]. Simplifies cache management as each entry in the brick cache has the same size [S1, unofficial][S2].
*   **Brick Cache Size:** Determines the maximum number of bricks in the working set [S1, unofficial][S2].
*   **Number of Channels ($m$):** Number of channels referenced simultaneously [S2].
*   **Brick ID Data Type:** 32-bit unsigned integer [S1, unofficial]. Constrains the maximum number of bricks and channels [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
*   **Bit-width Constraint:** The 32-bit brick ID limits the total number of page tables ($m \times k$) to 256 [S1, unofficial].
*   **Mapping Changes:** If the channel mapping changes, previously generated local brick IDs may be translated incorrectly due to the one-frame delay in reading the request buffer [S1, unofficial]. This is mitigated by storing a list of mappings with timestamps [S1, unofficial].
*   **Empty Space Skipping:** Bricks are only marked `EMPTY` if *all* voxels are zero [S1, unofficial]. This is not transfer-function aware, so empty space skipping occurs only in rare cases [S1, unofficial].
*   **Missing Bricks:** If a brick is missing, all samples falling into it are skipped for that channel; the method does not substitute missing bricks with lower-resolution versions [S1, unofficial].
*   **Memory Utilization:** Bricks with at least one non-zero value must be kept in memory even if transparent under the current viewing conditions, leading to worse GPU memory utilization compared to transfer-function-aware methods [S1, unofficial].

## Subtopics

### [Parallel cache management with LRU](5268-parallel-cache-management-with-lru.md)
A method by Sarton et al. [SCRL20] that generalizes page-table hierarchies for non-rendering purposes and processes cache misses on the GPU itself using CUDA shared memory to minimize memory transfers between CPU and GPU. It decouples cache residency management from the spatial subdivision, using a global usage buffer and an LRU buffer to keep frequently used bricks in the cache.

## Operating characteristics
*   **Time Complexity:** Direct access to bricks avoids tree traversal overhead, making it efficient for dense volumes [S1, unofficial].
*   **Memory Complexity:** Requires storing the page-table hierarchy (one 3D texture per channel/level combination, though often packed) and the brick cache [S1, unofficial][S2].
*   **Performance:** Benchmark results for the page-table hierarchy approach [S1, unofficial] show: CyCIF Small (16 channels): 34.0 ms/frame; CyCIF Medium (15 channels): 40.4 ms/frame; CyCIF Large (4 channels): 24.4 ms/frame; Kingsnake (1 channel): 15.0 ms/frame; Aneurism (4 channels): 15.0 ms/frame [S1, unofficial].
*   **Strengths:** More efficient data-access patterns than octrees for dense volumes; no tree traversal overhead [S1, unofficial].
*   **Limitations:** Performs significantly worse than the residency octree for datasets with large transparent regions (e.g., Aneurism, Bonsai, Kingsnake) because empty space skipping is limited to zero-valued bricks [S1, unofficial]. The negative effects in the single-channel case are amplified with multiple channels [S1, unofficial].

## Background
The multi-channel page-table hierarchy is modeled after the fully GPU-driven approach presented by Sarton et al. [SCRL20] [S1, unofficial]. It forms the base of the residency octree [S1, unofficial]. The approach virtualizes a bricked multi-volume hierarchy by implementing a paged 3D address space, extending earlier single-channel methods [S1, unofficial][S2].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
[S3] Residency Octree: A Hybrid Approach for Scalable Web ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC10840607/, fetched 2026-10-29
