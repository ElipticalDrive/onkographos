# GPU BVH Construction via Cluster Merging

Also called: Cluster Merging BVH, GPU-based BVH Construction via Cluster Merging, VoxelFragmentML BVH Build

## Overview
This method constructs a Binary Volume Hierarchy (BVH) on the GPU by iteratively merging clusters of triangles [S1, unofficial]. It solves the problem of building hierarchical acceleration structures for ray tracing without CPU-GPU synchronization bottlenecks by using a fully parallel, double-buffered approach involving neighbor finding, prefix scans, and reallocation [S1, unofficial]. It differs from CPU-based top-down or bottom-up builders by keeping all data on the GPU and using a "merge-compact" loop that reduces the number of active clusters by half (approximately) each iteration until a single root remains [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A set of static triangles. The number of input triangles is $N$ (referred to as `arraySize` or `staticData._numTriangles` in the source) [S1, unofficial].
*   **Output:** A BVH stored in a GPU buffer (`_clusterSSBO`) containing $2N - 1$ nodes (clusters) [S1, unofficial]. The final readback size is explicitly `staticData._numTriangles * 2 - 1` [S1, unofficial].

### Data Structures
*   **BVHCluster**: The data structure representing a cluster. On the CPU, it is defined as `Model3D::BVHCluster` [S1, unofficial]. On the GPU, it resides in a Shader Storage Buffer Object (SSBO) [S1, unofficial]. The exact internal fields are not specified in the source, but it represents a cluster of triangles with a bounding volume [S1, unofficial].
*   **Current Position Buffers**: Two CPU-side arrays of type `GLuint*`, `currentPosBuffer` and `currentPosBufferOut`, each of size `arraySize` (initially $N$) [S1, unofficial]. `currentPosBufferOut` is initialized with sequential integers: `currentPosBufferOut[i] = i` for $0 \le i < \text{arraySize}$ [S1, unofficial]. These buffers track the compacted position of valid clusters during the merge process [S1, unofficial].
*   **GPU Buffers (SSBOs)**:
    *   `cinBuffer`: Read cluster data for the current iteration [S1, unofficial].
    *   `coutBuffer`: Write cluster data for the next iteration (double-buffered with `cinBuffer`) [S1, unofficial].
    *   `inCurrentPosition`: Read position data for the current iteration [S1, unofficial].
    *   `outCurrentPosition`: Write position data for the next iteration (double-buffered with `inCurrentPosition`) [S1, unofficial].
    *   `neighborIndex`: Stores the index of the nearest neighbor for each cluster [S1, unofficial].
    *   `prefixScan`: Temporary buffer for the parallel prefix scan [S1, unofficial].
    *   `validCluster`: Flag indicating if a cluster remains valid [S1, unofficial].
    *   `mergedCluster`: Buffer storing details of merged clusters [S1, unofficial].
    *   `numNodesCount`: Buffer to store the count of remaining nodes [S1, unofficial].
    *   `arraySizeCount`: Buffer to store the updated `arraySize` [S1, unofficial].
    *   `_clusterSSBO`: Final BVH storage, sized for $N \times 2 - 1$ clusters [S1, unofficial].
    *   `_tempClusterSSBO`: Temporary cluster storage, sized for `arraySize` [S1, unofficial].
    *   `sortedFaces`: Sorted triangle indices (output of Morton sort) [S1, unofficial].
    *   `gpuData->_tempClusterSSBO`: Temporary cluster data [S1, unofficial].

### Algorithm Steps
The construction consists of three main phases: Morton Code Sorting, Cluster Building, and Iterative Merging [S1, unofficial].

#### Phase 1: Morton Code Sort (Radix Sort)
Triangles are sorted by Morton code to improve spatial locality before clustering [S1, unofficial].
1. **Parameters:** `numBits = 30` (10 bits per coordinate for 3D Morton codes) [S1, unofficial].
2. **Loop:** Iterate `currentBits` from 0 to `numBits - 1` [S1, unofficial].
3. **Bit Mask:** Execute `bitMaskShader` on `mortonCodes` and `indicesBufferID_1` to split into `pBitsBufferID` (bit=1) and `nBitsBufferID` (bit=0) [S1, unofficial].
4. **Reduce:** Perform a prefix scan on `nBitsBufferID` to count zeros [S1, unofficial].
5. **Reset:** Execute `resetPositionShader` on `nBitsBufferID` with 1 group to set the last position to zero [S1, unofficial].
6. **Down Sweep:** Execute `downSweepShader` to compute final positions for the zeros [S1, unofficial].
7. **Reallocate:** Execute `reallocatePositionShader` to reorder `indicesBufferID_1` into `indicesBufferID_2` based on positions [S1, unofficial].

#### Phase 2: Build Initial Clusters
1. **Execution:** Execute `buildClusterShader` with buffers `{ staticData._groupTopologySSBO, sortedFaces, staticData->_clusterSSBO, gpuData->_tempClusterSSBO }` [S1, unofficial].
2. **Uniforms:** Set `arraySize` to the number of triangles [S1, unofficial].
3. **Groups:** Execute with `numGroups` groups [S1, unofficial].
4. **Result:** Initial leaf clusters are created in `_tempClusterSSBO` [S1, unofficial]. The source notes that `buildClusterBuffer` creates `clusterData` of size $N \times 2 - 1$ and sets up `_clusterSSBO` (write) and `_tempClusterSSBO` (write) [S1, unofficial].

#### Phase 3: Iterative Cluster Merging
The core loop reduces the number of clusters until one root remains [S1, unofficial].

**Initialization:**
1. Calculate `arraySize` = number of triangles $N$ [S1, unofficial].
2. Create input buffer `outCluster` (CPU side) [S1, unofficial].
3. Initialize `currentPosBufferOut` with `std::iota(..., 0)` [S1, unofficial].
4. Set up SSBOs: `cinBuffer`, `coutBuffer`, `inCurrentPosition`, `outCurrentPosition`, `neighborIndex`, `prefixScan`, `validCluster`, `mergedCluster`, `numNodesCount`, `arraySizeCount` [S1, unofficial].

**Main Loop:**
While `arraySize > 1`:
1. **Buffer Swapping:** Swap `coutBuffer` and `cinBuffer`, and swap `outCurrentPosition` and `inCurrentPosition` to double-buffer the cluster and position data [S1, unofficial].
2. **Group Size Calculation:** `numGroups = ComputeShader::getNumGroups(arraySize)`, `startThreads = std::ceil(arraySize / 2.0f)`, `numExec = std::ceil(std::log2(arraySize))`, `numGroups2Log = ComputeShader::getNumGroups(startThreads)` [S1, unofficial].
3. **Neighbor Finding:** Execute `findNeighborShader` with buffers `{ cinBuffer, neighborIndex }`. Set uniforms `arraySize` and `radius`. Execute with `numGroups` groups [S1, unofficial].
4. **Cluster Merging:** Execute `clusterMergingShader` with buffers `{ cinBuffer, staticData._clusterSSBO, neighborIndex, validCluster, mergedCluster, prefixScan, inCurrentPosition, numNodesCount }`. Set uniform `arraySize`. Execute with `numGroups` groups. This step merges clusters based on neighbors and writes valid/merged status and prefix scan data [S1, unofficial].
5. **Prefix Scan - Reduce Phase (First Step):** Build a binary tree summatory on `prefixScan`. Initialize `iteration = 0`. Loop `while (iteration < numExec)`: get `numThreads = threadCount[threadCount.size() - 1]`, set uniforms `iteration` and `numThreads`, execute `reduceShader` with `numGroups2Log` groups, then push `std::ceil(numThreads / 2.0f)` to `threadCount` [S1, unofficial].
6. **Prefix Scan - Reset Last Position (Second Step):** Execute `resetPositionShader` on `prefixScan` with 1 group to set the last position to zero. This is noted as faster than CPU modification [S1, unofficial].
7. **Prefix Scan - Down Sweep Phase (Third Step):** Build tree back to first level and compute final summatory on `prefixScan`. Initialize `iteration = threadCount.size() - 2`. Loop `while (iteration >= 0 && iteration < numExec)`: set uniforms `iteration` and `numThreads = threadCount[iteration]`, execute `downSweepShader` with `numGroups2Log` groups, decrement `iteration` [S1, unofficial].
8. **Reallocation:** Execute `reallocClustersShader` with buffers `{ cinBuffer, coutBuffer, validCluster, prefixScan, inCurrentPosition, outCurrentPosition }`. Set uniform `arraySize`. Execute with `numGroups` groups. This compacts the valid clusters into the output buffer [S1, unofficial].
9. **Update Cluster Size:** Execute `endLoopCompShader` with buffers `{ arraySizeCount, prefixScan, validCluster }`. Set uniform `arraySize`. Execute with 1 group. Read back the new `arraySize` from `arraySizeCount` [S1, unofficial].

**Final Readback:**
1. After the loop, read the final BVH cluster data from `staticData._clusterSSBO` into a CPU vector [S1, unofficial].
2. The size is `staticData._numTriangles * 2 - 1` [S1, unofficial].

**Cleanup:**
1. Delete GPU buffers (`coutBuffer`, `cinBuffer`, `inCurrentPosition`, `outCurrentPosition`, `neighborIndex`, `prefixScan`, `validCluster`, `mergedCluster`, `numNodesCount`, `arraySizeCount`) and CPU memory (`outCluster`, `currentPosBuffer`, `currentPosBufferOut`, `volatileGPUData`) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_bvh_cluster_merging(triangles):
    N = len(triangles)
    array_size = N
    # Phase 1: Morton Code Sort (Radix Sort)
    morton_codes = [compute_morton(t) for t in triangles] # [G] Standard 3D Morton encoding
    indices = list(range(N))
    num_bits = 30
    for current_bits in range(num_bits):
        p_bits = [i for i in indices if (morton_codes[i] >> current_bits) & 1]
        n_bits = [i for i in indices if not ((morton_codes[i] >> current_bits) & 1)]
        n_count = len(n_bits)
        new_indices = [None] * N
        n_idx, p_idx = 0, 0
        for idx in indices:
            if (morton_codes[idx] >> current_bits) & 1:
                new_indices[n_count + p_idx] = idx
                p_idx += 1
            else:
                new_indices[n_idx] = idx
                n_idx += 1
        indices = new_indices

    # Phase 2: Build Initial Clusters
    clusters = build_initial_clusters(indices) # [G] Groups sorted triangles into leaf clusters
    array_size = len(clusters)

    # Phase 3: Iterative Merging
    cin_buffer = clusters
    cout_buffer = [None] * (2 * N)
    in_pos = list(range(array_size))
    out_pos = list(range(array_size))
    neighbor_index = [0] * array_size
    prefix_scan = [0] * (2 * N)
    valid_cluster = [True] * array_size
    merged_cluster = [None] * (2 * N)
    thread_count = []

    while array_size > 1:
        cin_buffer, cout_buffer = cout_buffer, cin_buffer
        in_pos, out_pos = out_pos, in_pos

        num_groups = (array_size + 255) // 256 # [G] Standard compute shader group size
        start_threads = (array_size + 1) // 2
        num_exec = (array_size - 1).bit_length() if array_size > 1 else 0 # ceil(log2)
        num_groups2_log = (start_threads + 255) // 256

        # GPU shader call: findNeighborShader (not given in the sources)
        find_neighbor(cin_buffer, neighbor_index, array_size)

        # GPU shader call: clusterMergingShader (not given in the sources)
        cluster_merging(cin_buffer, neighbor_index, valid_cluster, merged_cluster, prefix_scan, in_pos)

        iteration = 0
        while iteration < num_exec:
            num_threads = thread_count[-1] if thread_count else array_size
            # GPU shader call: reduceShader (not given in the sources)
            reduce_shader(prefix_scan, iteration, num_threads, num_groups2_log)
            thread_count.append((num_threads + 1) // 2)
            iteration += 1

        # GPU shader call: resetPositionShader (not given in the sources)
        prefix_scan[-1] = 0

        iteration = len(thread_count) - 2
        while iteration >= 0 and iteration < num_exec:
            num_threads = thread_count[iteration]
            # GPU shader call: downSweepShader (not given in the sources)
            down_sweep_shader(prefix_scan, iteration, num_threads, num_groups2_log)
            iteration -= 1

        # GPU shader call: reallocClustersShader (not given in the sources)
        realloc_clusters(cin_buffer, cout_buffer, valid_cluster, prefix_scan, in_pos, out_pos, array_size)

        # GPU shader call: endLoopCompShader (not given in the sources)
        array_size = end_loop_comp(prefix_scan, valid_cluster, array_size)

    return cin_buffer[:array_size] # [G] Not given in the sources.

def compute_morton(t): pass
def build_initial_clusters(indices): pass
def find_neighbor(cin, neighbor_idx, size): pass
def cluster_merging(cin, neighbor_idx, valid, merged, prefix, pos): pass
def reduce_shader(prefix, iter, threads, groups): pass
def down_sweep_shader(prefix, iter, threads, groups): pass
def realloc_clusters(cin, cout, valid, prefix, in_pos, out_pos, size): pass
def end_loop_comp(prefix, valid, size): pass
```

### Parameters
*   `radius`: The search radius for finding nearest neighbor clusters during the merging phase. Passed as a uniform to `findNeighborShader` [S1, unofficial].
*   `numBits`: The number of bits for the radix sort, set to 30 (10 bits per coordinate for 3D Morton codes) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** The use of `double` for AABB calculations (`dAABBCC`, `dvec3`) suggests high precision is required for bounding volume operations [S1, unofficial].
*   **Boundary Conditions:** The loop condition `arraySize > 1` ensures the process stops at a single root [S1, unofficial]. The prefix scan reset step is critical for correctness in the down-sweep phase [S1, unofficial].
*   **Degenerate Input:** If `arraySize` is 0 or 1, the loop does not execute, and the final readback handles the base case [S1, unofficial]. The source does not specify behavior for empty inputs beyond the loop condition [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method is designed for GPU parallelism, using compute shaders and SSBOs [S1, unofficial].
*   **Strengths:** Fully GPU-based, no CPU-GPU synchronization during construction, parallel neighbor finding and merging [S1, unofficial].
*   **Limitations:** Requires significant GPU memory for double-buffering and temporary buffers [S1, unofficial].
*   **When to Use:** When building BVHs for static triangle meshes on the GPU is required [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The method is described in the VoxelFragmentML project by AlfonsoLRz [S1, unofficial].
*   **History:** The specific implementation details are from the VoxelFragmentML repository, which appears to be an unofficial or experimental project [S1, unofficial].
*   **Usage:** Used in the VoxelFragmentML project for GPU-based BVH construction [S1, unofficial].

## Sources

[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
