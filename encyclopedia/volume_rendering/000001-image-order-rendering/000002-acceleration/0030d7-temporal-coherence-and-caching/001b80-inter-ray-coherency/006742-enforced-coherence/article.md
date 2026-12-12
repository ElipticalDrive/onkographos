# Enforced Coherence
Also called: EC method

## Overview
The Enforced Coherence (EC) method is a ray traversal technique that brings coherence to secondary rays by rearranging the ray-to-voxel mapping using sorting, enabling simultaneous intersection checks within a cell [S1]. It solves the problem of incoherent secondary rays by reordering rays to process all rays passing through a specific voxel together, allocating a CUDA block to each voxel or multiple blocks for load balancing, and loading triangle data into shared memory [S1]. It sets itself apart from its sibling [Marching Caches](10066-marching-caches.md) by explicitly enforcing coherence through global sorting and shared-memory batch processing, whereas Marching Caches relies on spatial locality without explicit reordering [S1]. It is distinct from the [Independent Voxel Walk](1030-inter-ray-coherency.md) method, which traces rays independently and relies on hardware caches rather than explicit data reordering [S1].

## How it works
**Inputs:**
- Total number of rays ($N_{rays}$) [S1].
- Ray origins and directions [S1].
- Scene geometry organized in a grid of voxels [S1].
- Grid resolution, typically $128 \times 128 \times 128$ [S1].

**Outputs:**
- For each ray, the closest intersection distance or hit status [S1].

**Data Structures:**
- `rayIDArr`: Parallel array storing ray identifiers for each ray-voxel pair [S1].
- `tileIDArr`: Parallel array storing the voxel ID traversed by each ray [S1].
- `pseudoArr`: Array of size $N_{voxels}$ initialized to $0$ [S1].
- `scratchArr`: Array of size $N_{voxels}$ initialized to $1$ [S1].
- `oArr`: Array used for compaction output [S1].
- `validArr`: Array used for compaction validity flags [S1].
- Shared memory: Buffer for triangle data loaded from global memory [S1].

**Parameters:**
- Sorting library: Radixsort from CUDPP is used to sort the ray-voxel pairs [S1].
- CUDA block allocation: One block per voxel, or multiple blocks for voxels with high ray counts to balance load [S1].
- Typical scene size: A conference room scene generates approximately $10$ million ray-voxel pairs, assuming an average of $10$ voxels per ray [S1].

**Steps:**
1. **Voxel Enumeration:** For each ray in parallel, determine the voxels it passes through and store $(rayID, voxelID)$ pairs in `rayIDArr` and `tileIDArr` [S1].
2. **Sorting:** Sort `tileIDArr` and `rayIDArr` using `tileIDArr` as the key to bring all rays passing through the same voxel together [S1].
3. **Boundary Detection:** Compute boundaries for segmented processing by initializing `pseudoArr` to $0$ and `scratchArr` to $1$ for all voxels [S1].
4. **Segmented Scan:** Perform a segmented scan on `pseudoArr` using `scratchArr` to determine chunks for each voxel's ray group [S1].
5. **Chunk Determination:** Use `scratchArr` and `validArr` to determine the number of blocks required, allowing voxels with many rays to spawn multiple blocks [S1].
6. **Compaction:** Compact the data to determine the exact number of blocks and valid ray ranges [S1].
7. **Intersection Processing:** For all blocks, while rays in the block are not processed, load triangles to shared memory and check for intersections [S1]. Threads in the CUDA block bring data of one triangle from global memory, and if a voxel has more triangles than threads, triangles are brought in batches where each batch is completely used before loading the next batch [S1].
8. **Minimum Finding:** For all rays in parallel, compute the minimum of all intersections found across all voxels processed for that ray [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Algorithm 3. Enforced Coherence Method
# N_rays: total number of rays
# N_voxels: total number of voxels in the grid

# Step 1: Determine voxels for each ray
countArr = [0] * N_rays
for ray in range(N_rays):  # Parallel execution
    countArr[ray] = countVoxels(ray)

# Allocate arrays for (rayID, voxelID) pairs
N_pairs = sum(countArr)
rayIDArr = [0] * N_pairs
tileIDArr = [0] * N_pairs

# Step 2: Dump voxels into arrays
offset = 0
for ray in range(N_rays):  # Parallel execution
    voxels = getVoxelsForRay(ray)
    for v in voxels:
        rayIDArr[offset] = ray
        tileIDArr[offset] = v
        offset += 1

# Step 3: Initialize auxiliary arrays for sorting/segmentation
pseudoArr = [0] * N_voxels
scratchArr = [1] * N_voxels
oArr = [0] * N_voxels

# Step 4: Sort
# Sort tileIDArr and rayIDArr based on tileIDArr (voxel ID) using radix sort [S1]
sort(tileIDArr, rayIDArr)

# Step 5: Get Boundaries and Segmented Scan
getBoundaries(tileIDArr, pseudoArr)
segScan(pseudoArr, scratchArr)

# Step 6: Get Chunks and Compact
getChunks(scratchArr, validArr)
numBlocks = compact(validArr, oArr)

# Step 7: Process Blocks
for block_id in range(numBlocks):
    # Load triangles to shared memory
    # Threads bring one triangle from global memory per iteration
    # Batches are used if triangles exceed thread count
    while not all_rays_processed(block_id):
        loadTrianglesToSharedMemory()
        checkIntersection()

# Step 8: Find Minimum Intersection
minIntersections = [float('inf')] * N_rays
for ray in range(N_rays):  # Parallel execution
    minIntersections[ray] = getMinimumIntersection(ray)
```

**Edge Cases and Pitfalls:**
- **Loss of Order:** Because rays are reordered by voxel, the start-to-finish ordering of each ray is lost, preventing early termination upon finding the first intersection [S1]. All intersections must be found to determine the closest one [S1].
- **Memory Intensity:** Reordering is computationally and memory intensive, requiring storage for large arrays of ray-voxel pairs [S1].
- **Empty Spaces:** The method performs poorly on models with large empty spaces because the number of ray-voxel pairs is large, requiring more data movement for sorting [S1].

## Operating characteristics
- **Time Complexity:** Dominated by sorting $O(N \log N)$ or $O(N)$ for radix sort, where $N$ is the number of ray-voxel pairs, and the intersection checks [S1]. The overhead of reordering must be offset by the coherence obtained [S1].
- **Memory Complexity:** Requires storage for `rayIDArr`, `tileIDArr`, and auxiliary arrays proportional to the number of rays and voxels [S1]. The number of pairs can reach approximately $10$ million for typical scenes [S1].
- **Measured Performance:** Achieves $8$ fps on the Conference model with one light source and one reflection bounce on an Nvidia GTX480, rebuilding data structures for each stage [S1]. On GTX280 (cache-less), EC is much faster than IVW on Fairy and Happy Buddha models [S1]. On GTX480 (cached), EC is slower than IVW [S1]. On the Conference model, they perform similarly due to moderate coherence [S1].
- **Strengths:** Works best on older generation GPUs with no caches, while the IVW method is slow on them [S1]. Provides high performance on GPUs with user-managed caches by exploiting shared memory [S1].
- **Limitations:** Poor performance on models with large empty spaces due to high sorting overhead [S1]. Slower than IVW on modern GPUs with rich cache architectures like the GTX480 [S1].
- **When to use:** When targeting older GPUs without hardware caches or when reflection and refraction rays exhibit high coherence and the overhead of sorting is justified by the reduction in redundant intersection checks [S1].
- **When not to use:** On modern GPUs with large L1 and L2 caches where IVW performs better, or on scenes with large empty spaces where the number of ray-voxel pairs is excessively large [S1].

## Background
The Enforced Coherence method was proposed in the paper "Raytracing dynamic scenes on the GPU using grids" [S1]. It is part of a broader study comparing grid-based raytracing techniques on GPUs, specifically focusing on reflection and refraction rays which typically have little coherence [S1]. The method was implemented and tested on NVIDIA 280 GTX and 480 GTX cards [S1]. The authors note that ideas presented are likely to give high performance on future GPUs and other manycore architectures [S1].

## Sources
[S1] Raytracing dynamic scenes on the GPU using grids, https://ieeexplore.ieee.org/abstract/document/5728799/, fetched 2026-10-25
