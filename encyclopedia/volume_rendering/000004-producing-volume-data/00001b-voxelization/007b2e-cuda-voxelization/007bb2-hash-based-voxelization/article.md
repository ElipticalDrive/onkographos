# Hash-Based Voxelization

Also called: CUDA Hash-Based Voxelization, GPU Voxelization with Hash Table, buildHashKernel, featureExtractionKernel, voxelizationKernel, voxelize-cuda

## Overview
Hash-Based Voxelization is a CUDA-accelerated algorithm that converts sparse 3D point clouds into a compact voxel grid by mapping 3D coordinates to 1D voxel IDs via a hash table, followed by parallel feature aggregation [S1, unofficial]. It differs from direct grid indexing by avoiding full 3D array allocation, making it suitable for sparse scenes in 3D object detection pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A flat array of point features `points` of size `points_size * feature_num` (floats) [S1, unofficial]. Parameters include grid bounds (`min_x_range` to `max_z_range`), voxel sizes (`voxel_x_size` to `voxel_z_size`), grid dimensions (`grid_x_size`, `grid_y_size`), `feature_num`, `max_voxels`, and `max_points_per_voxel` [S1, unofficial].
*   **Outputs:** `d_voxel_features` (half-precision array of size `valid_voxels * feature_num`), `d_voxel_indices` (unsigned int array of size `valid_voxels * 4`), and `sparse_shape` (vector `[Z+1, Y, X]`) [S1, unofficial].

**Data Structures:**
1.  **Hash Table (`hash_table_`):** A 1D `unsigned int` array of size `hash_size` [S1, unofficial]. It is split into two halves: indices `0` to `hash_size/2 - 1` store hash keys, and indices `hash_size/2` to `hash_size - 1` store values (voxel IDs) [S1, unofficial]. The total size is `MAX_POINTS_NUM * 2 * 2 * sizeof(unsigned int)` [S1, unofficial].
2.  **Temporary Voxel Features (`voxels_temp_`):** A `float` array of size `max_voxels * max_points_per_voxel * feature_num * sizeof(float)` used to accumulate point features before averaging [S1, unofficial].
3.  **Voxel Indices (`d_voxel_indices_`):** An `unsigned int` array of size `max_voxels * 4 * sizeof(unsigned int)` storing `{0, voxel_id_z, voxel_id_y, voxel_id_x}` for each valid voxel [S1, unofficial].
4.  **Point Counters (`d_voxel_num_`):** An `unsigned int` array of size `max_voxels * sizeof(unsigned int)` storing the number of points currently stored in each voxel bucket [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Allocate `hash_table_`, `voxels_temp_`, `d_voxel_num_`, `d_voxel_indices_`, and `d_voxel_features_` on the GPU [S1, unofficial].
    *   Clear `hash_table_` and `voxels_temp_` using `cudaMemsetAsync(..., 0xff, ...)` to mark empty slots and invalid data [S1, unofficial].
    *   Initialize `d_voxel_num_` to zero [G].

2.  **Build Hash Kernel (`buildHashKernel`):**
    *   Each thread processes one point [S1, unofficial].
    *   Calculate voxel indices:
        $$x_{idx} = \lfloor (x - min_x) / voxel_x \rfloor$$
        $$y_{idx} = \lfloor (y - min_y) / voxel_y \rfloor$$
        $$z_{idx} = \lfloor (z - min_z) / voxel_z \rfloor$$
    *   Calculate linear offset:
        $$offset = z_{idx} \times grid_y \times grid_x + y_{idx} \times grid_x + x_{idx}$$
    *   Insert `offset` into the hash table using the hash function and linear probing, assigning a new voxel ID from a global counter [S1, unofficial].

3.  **Voxelization Kernel (`voxelizationKernel`):**
    *   Each thread processes one point [S1, unofficial].
    *   Lookup the `voxel_id` for the point's `offset` in the hash table [S1, unofficial].
    *   If `voxel_id == UINT32_MAX` or `voxel_id >= max_voxels`, skip the point [S1, unofficial].
    *   Atomically increment the point count for this voxel:
        $$current\_num = atomicAdd(&num\_points\_per\_voxel[voxel\_id], 1)$$
    *   If `current_num < max_points_per_voxel`:
        *   Calculate destination offset in `voxels_temp_`:
            $$dst\_offset = voxel\_id \times (feature\_num \times max\_points\_per\_voxel) + current\_num \times feature\_num$$
        *   Calculate source offset in `points`:
            $$src\_offset = point\_idx \times feature\_num$$
        *   Copy `feature_num` floats from `points[src_offset]` to `voxels_temp_[dst_offset]` [S1, unofficial].
    *   Write voxel index to `d_voxel_indices_`:
        $$d\_voxel\_indices[voxel\_id] = \{0, z_{idx}, y_{idx}, x_{idx}\}$$ [S1, unofficial].

4.  **Feature Extraction Kernel (`featureExtractionKernel`):**
    *   Each thread processes one voxel [S1, unofficial].
    *   Read `valid_points_num = num_points_per_voxel[voxel_idx]` and clip to `max_points_per_voxel` [S1, unofficial].
    *   For each feature channel `f` from `0` to `feature_num - 1`:
        *   Initialize `sum = 0.0`.
        *   For `p` from `0` to `valid_points_num - 1`:
            $$offset = voxel\_idx \times (feature\_num \times max\_points\_per\_voxel) + p \times feature\_num + f$$
            $$sum += voxels\_temp[offset]$$
        *   $$avg = sum / valid\_points\_num$$
        *   Convert to half-precision using `__float2half()` and write to `d_voxel_features` [S1, unofficial].

5.  **Finalization:**
    *   Synchronize the stream [S1, unofficial].
    *   Retrieve `real_voxel_num` from device memory [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Hash function from [S1, unofficial]
def hash_key(k):
    k = k ^ (k >> 16)
    k = k * 0x85ebca6b
    k = k ^ ((k * 0x85ebca6b) >> 13)
    k = k * 0xc2b2ae35
    return k

# GPU atomic helpers (simulated for Python pseudocode)
def atomic_cas(array, index, old, new):
    current = array[index]
    if current == old:
        array[index] = new
        return old
    return current

def atomic_add(array, index, val):
    array[index] += val
    return array[index] - val

# Standard half-precision conversion placeholder for valid Python
def float2half(f):
    return f

def insert_hash_table(hash_table, hash_size, key, real_voxel_num):
    slot = hash_key(key) % (hash_size // 2)
    half_size = hash_size // 2
    for _ in range(100):
        current_key = hash_table[slot]
        if current_key == key:
            return
        if current_key == 0xFFFFFFFF:
            if atomic_cas(hash_table, slot, 0xFFFFFFFF, key) == 0xFFFFFFFF:
                voxel_id = atomic_add(real_voxel_num, 1)
                hash_table[slot + half_size] = voxel_id
                return
        slot = (slot + 1) % (hash_size // 2)

def lookup_hash_table(hash_table, hash_size, key):
    slot = hash_key(key) % (hash_size // 2)
    half_size = hash_size // 2
    for _ in range(100):
        current_key = hash_table[slot]
        if current_key == key:
            return hash_table[slot + half_size]
        if current_key == 0xFFFFFFFF:
            return 0xFFFFFFFF
        slot = (slot + 1) % (hash_size // 2)
    return 0xFFFFFFFF

def build_hash_kernel(points, points_size, min_x, max_x, min_y, max_y, min_z, max_z,
                      voxel_x, voxel_y, voxel_z, grid_y, grid_x, feature_num,
                      hash_table, hash_size, real_voxel_num):
    for point_idx in range(points_size):
        src_offset = point_idx * feature_num
        x = points[src_offset]
        y = points[src_offset + 1]
        z = points[src_offset + 2]
        x_idx = math.floor((x - min_x) / voxel_x)
        y_idx = math.floor((y - min_y) / voxel_y)
        z_idx = math.floor((z - min_z) / voxel_z)
        offset = z_idx * grid_y * grid_x + y_idx * grid_x + x_idx
        insert_hash_table(hash_table, hash_size, offset, real_voxel_num)

def voxelization_kernel(points, points_size, min_x, max_x, min_y, max_y, min_z, max_z,
                        voxel_x, voxel_y, voxel_z, grid_y, grid_x, feature_num,
                        max_voxels, max_points_per_voxel, hash_table, hash_size,
                        num_points_per_voxel, voxels_temp, voxel_indices, real_voxel_num):
    for point_idx in range(points_size):
        src_offset = point_idx * feature_num
        x = points[src_offset]
        y = points[src_offset + 1]
        z = points[src_offset + 2]
        x_idx = math.floor((x - min_x) / voxel_x)
        y_idx = math.floor((y - min_y) / voxel_y)
        z_idx = math.floor((z - min_z) / voxel_z)
        offset = z_idx * grid_y * grid_x + y_idx * grid_x + x_idx
        voxel_id = lookup_hash_table(hash_table, hash_size, offset)
        if voxel_id == 0xFFFFFFFF or voxel_id >= max_voxels:
            continue
        current_num = atomic_add(num_points_per_voxel, voxel_id, 1)
        if current_num < max_points_per_voxel:
            dst_offset = voxel_id * (feature_num * max_points_per_voxel) + current_num * feature_num
            for f in range(feature_num):
                voxels_temp[dst_offset + f] = points[src_offset + f]
        voxel_indices[voxel_id * 4 + 0] = 0
        voxel_indices[voxel_id * 4 + 1] = z_idx
        voxel_indices[voxel_id * 4 + 2] = y_idx
        voxel_indices[voxel_id * 4 + 3] = x_idx

def feature_extraction_kernel(voxels_temp, num_points_per_voxel, real_voxel_num,
                              max_points_per_voxel, feature_num, voxel_features):
    for voxel_idx in range(real_voxel_num):
        valid_points_num = num_points_per_voxel[voxel_idx]
        if valid_points_num == 0:
            continue
        base_offset = voxel_idx * (feature_num * max_points_per_voxel)
        out_offset = voxel_idx * feature_num
        for f in range(feature_num):
            sum_val = 0.0
            for p in range(valid_points_num):
                sum_val += voxels_temp[base_offset + p * feature_num + f]
            avg_val = sum_val / valid_points_num
            voxel_features[out_offset + f] = float2half(avg_val)
```

**Parameters:**
*   `hash_size`: Total size of the hash table array. Must be even. Used as `hash_size / 2` for key/value slot calculation [S1, unofficial].
*   `feature_num`: Number of features per point (e.g., 5 for x, y, z, intensity, time) [S1, unofficial].
*   `max_points_per_voxel`: Maximum number of points stored per voxel in `voxels_temp`. Points exceeding this limit are discarded [S1, unofficial].
*   `max_voxels`: Maximum number of valid voxels allowed. If a computed voxel ID exceeds this, the point is ignored [S1, unofficial].
*   `MAX_POINTS_NUM`: Maximum supported point count. Determines hash table size: `hash_table_size_ = MAX_POINTS_NUM * 2 * 2 * sizeof(unsigned int)` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Linear probing is used with a maximum of 100 iterations. If the hash table is full or highly colliding, points may be dropped [S1, unofficial].
*   **Stale Data:** Hash table and temporary buffers must be cleared (`0xff`) before each run to avoid stale data from previous frames [S1, unofficial].
*   **Precision:** Final features are converted to half-precision (`__float2half`) to save memory and bandwidth [S1, unofficial].

## Subtopics

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ points, assuming constant-time hash table operations, with linear probing adding overhead in case of collisions [S1, unofficial].
*   **Memory Complexity:** $O(M)$ where $M$ is the hash table size (proportional to max points) plus $O(V \times P \times F)$ for voxel features ($V$ voxels, $P$ max points per voxel, $F$ features) [S1, unofficial].
*   **Performance:** Accelerates 3D object detection preprocessing (e.g., CenterPoint, PointPillars) by offloading voxelization to the GPU [S1, unofficial].
*   **Strengths:** Handles sparse point clouds efficiently without allocating a full 3D grid and is highly parallelizable [S1, unofficial].
*   **Limitations:** Hash table size must be pre-allocated based on max points, collisions can degrade performance, and temporary buffers require careful management [S1, unofficial].

## Background
Hash-Based Voxelization is used in 3D object detection pipelines for preprocessing point clouds into voxel grids for neural network input [S1, unofficial]. It was developed to efficiently handle sparse data for architectures like CenterPoint and SECOND, which require voxelized inputs [S1, unofficial]. The implementation is available in the `voxelize-cuda` repository [S1, unofficial].

## Sources
[S1] sanket-pixel/voxelize-cuda, https://github.com/sanket-pixel/voxelize-cuda, fetched 2026-11-06 (unofficial)
