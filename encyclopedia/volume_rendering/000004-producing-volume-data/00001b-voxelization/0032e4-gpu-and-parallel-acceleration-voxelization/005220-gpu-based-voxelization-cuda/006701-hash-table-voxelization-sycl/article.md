# Hash-Table Voxelization (SYCL)

Also called: BEVFusion Voxelization (SYCL Port), SYCL BEVFusion Voxelization, lidar-voxelization.cu port

## Overview
This method implements the NVIDIA BEVFusion PointPillars lidar voxelization operator using the SYCL programming model [S1, unofficial]. It solves the memory overflow issues of dense voxelization in high-resolution BEVFusion parameter settings by using a hash table for open addressing to map sparse 3D points to voxels, scatter for point feature storage, and reduce_mean for voxel aggregation [S1, unofficial]. It is distinguished from its sibling [CUDA Voxelizer GPU Voxelization](6757-cuda-voxelizer-gpu-voxelization.md) by its explicit use of a hash table to handle sparse data efficiently on hardware where dense grids may exceed available VRAM, and by its SYCL porting of the original CUDA implementation [S1, unofficial].

## How it works
The method operates in three kernel stages: building the hash table, scattering point features into voxels, and computing the mean feature per voxel [S1, unofficial]. It uses half-precision (`sycl::half`) for output features and supports two coordinate ordering templates: `XYZ` and `ZYX` [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `points`: Array of shape `[N, 5]` or `[N, num_feature]` containing point coordinates and features [S1, unofficial].
    *   `min_range`, `max_range`: 3D vectors defining the voxelization bounding box [S1, unofficial].
    *   `voxel_size`: 3D vector defining the size of each voxel [S1, unofficial].
    *   `max_voxels`: Maximum number of voxels to output [S1, unofficial].
    *   `max_points_per_voxel`: Maximum number of points to aggregate per voxel [S1, unofficial].
    *   `num_feature`: Number of feature channels per point [S1, unofficial].
*   **Outputs**:
    *   `voxel_features`: Array of shape `[max_voxels, max_points_per_voxel, num_feature]` containing the mean features [S1, unofficial].
    *   `voxel_indices`: Array of shape `[max_voxels, 4]` storing voxel coordinates (packed as `sycl::uint4`) [S1, unofficial].
    *   `num_voxels`: The actual number of non-empty voxels created [S1, unofficial].

### Data Structures
1.  **Hash Table**: A flat array of size `hash_size` [S1, unofficial]. It stores keys and values in two contiguous halves [S1, unofficial].
    *   Layout: `hash_table[0 ... hash_size/2 - 1]` stores keys (voxel offsets) [S1, unofficial]. `hash_table[hash_size/2 ... hash_size - 1]` stores values (voxel IDs) [S1, unofficial].
    *   Key type: `uint32_t`. Value type: `uint32_t` [S1, unofficial].
    *   Empty key marker: `UINT32_MAX` [S1, unofficial].
    *   Size: `param_.max_points * 2 * 2 * sizeof(unsigned int)` (provides a load factor of 0.25, i.e., 2x capacity for keys and values relative to max points) [S1, unofficial].
2.  **Voxel Feature Buffer (`voxels_temp`)**: Temporary buffer of shape `[max_voxels, max_points_per_voxel, num_feature]` used for accumulation [S1, unofficial].
3.  **Point Counter (`num_points_per_voxel`)**: Array of size `max_voxels` tracking the number of points added to each voxel [S1, unofficial].

### Hash Function
The hash function for a key $k$ is defined as [S1, unofficial]:
$$
\begin{aligned}
k &\leftarrow k \oplus (k \gg 16) \\
k &\leftarrow k \times 0x85ebca6b \\
k &\leftarrow k \oplus (k \gg 13) \\
k &\leftarrow k \times 0xc2b2ae35 \\
k &\leftarrow k \oplus (k \gg 16) \\
\text{return } k
\end{aligned}
$$

### Parameters
*   `hash_table_size`: Calculated as `param_.max_points * 2 * 2 * sizeof(unsigned int)` [S1, unofficial].
*   `CoordinateOrder`: Template parameter. `XYZ` stores `{0, x, y, z}`; `ZYX` stores `{0, z, y, x}` in `sycl::uint4` [S1, unofficial].
*   `grid_size`: Computed as `size.x = round((max_range.x - min_range.x) / voxel_size.x)`, similarly for y and z [S1, unofficial].
*   Optimization Flag: `-DVOX_RELAXED_ATOMICS` enables relaxed atomics (memory ordering `relaxed` instead of `seq_cst`) for performance [S1, unofficial].

### Steps

1.  **Build Hash Table**:
    For each point index `point_idx`:
    1.  Extract coordinates `px, py, pz` [S1, unofficial].
    2.  Compute voxel indices: `voxel_idx = floor((px - min_range.x) / voxel_size.x)`, similarly for `voxel_idy`, `voxel_idz` [S1, unofficial].
    3.  Check bounds: If any index is outside `[0, grid_size)`, skip [S1, unofficial].
    4.  Compute linear offset: `voxel_offset = (voxel_idz * grid_size.y + voxel_idy) * grid_size.x + voxel_idx` [S1, unofficial].
    5.  Call `insert_to_hash_table(voxel_offset, real_voxel_num, hash_size, hash_table)` [S1, unofficial].

2.  **Voxelization (Scatter)**:
    For each point index `point_idx`:
    1.  Extract `px, py, pz` [S1, unofficial].
    2.  Check range bounds: If `px < min_range.x` or `px >= max_range.x` (same for y, z), skip [S1, unofficial].
    3.  Compute voxel indices and check grid bounds [S1, unofficial].
    4.  Compute `voxel_offset` [S1, unofficial].
    5.  Call `lookup_hash_table(voxel_offset, hash_size, hash_table)` to get `voxel_id` [S1, unofficial].
    6.  If `voxel_id >= param.max_voxels`, skip [S1, unofficial].
    7.  Atomically increment `num_points_per_voxel[voxel_id]` to get `current_num` [S1, unofficial].
    8.  If `current_num < param.max_points_per_voxel`:
        *   Compute `dst_offset = voxel_id * (num_feature * max_points_per_voxel) + current_num * num_feature` [S1, unofficial].
        *   Compute `src_offset = point_idx * num_feature` [S1, unofficial].
        *   Loop `feature_idx` from 0 to `num_feature - 1`: `voxels_temp[dst_offset + feature_idx] = (float)points[src_offset + feature_idx]` [S1, unofficial].
    9.  Save coordinates: `save_result_by_order<order>((sycl::uint4*)voxel_indices + voxel_id, x, y, z)` [S1, unofficial].

3.  **Reduce Mean**:
    For each `voxel_idx` from 0 to `num_voxels - 1`:
    1.  Clamp `num_points_per_voxel[voxel_idx]` to `max_points_per_voxel` [S1, unofficial].
    2.  If `valid_points_num <= 0`, skip [S1, unofficial].
    3.  Loop `feature_idx` from 0 to `num_feature - 1`:
        *   Initialize `sum = voxels_temp[voxel_idx * num_feature * max_points_per_voxel + feature_idx]` [S1, unofficial].
        *   Loop `point_idx` from 1 to `valid_points_num - 1`:
            *   `sum += voxels_temp[voxel_idx * num_feature * max_points_per_voxel + point_idx * num_feature + feature_idx]` [S1, unofficial].
        *   `voxels_temp[voxel_idx * num_feature * max_points_per_voxel + feature_idx] = sum / valid_points_num` [S1, unofficial].
    4.  Move to continuous output: Loop `feature_idx`: `voxel_features[voxel_idx * num_feature + feature_idx] = (sycl::half)voxels_temp[voxel_idx * num_feature * max_points_per_voxel + feature_idx]` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard SYCL/OpenCL helpers (defined for self-containment)
def get_global_id() -> int:
    """Returns the unique thread index in the kernel launch."""
    pass  # Implementation depends on SYCL queue/kernel launch context

def atomic_cas(addr: ptr, expected: int, desired: int) -> int:
    """Atomic compare-and-swap. Returns the old value at addr."""
    pass

def atomic_load(addr: ptr) -> int:
    """Atomic load with default memory ordering."""
    pass

def atomic_store(addr: ptr, value: int):
    """Atomic store with default memory ordering."""
    pass

def atomic_fetch_add(addr: ptr, value: int) -> int:
    """Atomic fetch-and-add. Returns the old value at addr."""
    pass

class sycl_uint4:
    def __init__(self, x0, x1, x2, x3):
        self.x0, self.x1, self.x2, self.x3 = x0, x1, x2, x3

class sycl_half:
    def __init__(self, val):
        self.val = val

# Helper: Hash function
def hash_key(k: int) -> int:
    k = k ^ (k >> 16)
    k = k * 0x85ebca6b
    k = k ^ (k >> 13)
    k = k * 0xc2b2ae35
    k = k ^ (k >> 16)
    return k

# Helper: Insert into hash table (Open Addressing)
def insert_to_hash_table(key: int, value_ptr: ptr, hash_size: int, hash_table: ptr):
    hash_value = hash_key(key)
    slot = hash_value % (hash_size // 2)
    empty_key = 0xFFFFFFFF
    while True:
        pre_key = atomic_cas(hash_table + slot, empty_key, key)
        if pre_key == empty_key:
            vid = atomic_fetch_add(value_ptr, 1)
            atomic_store(hash_table + slot + (hash_size // 2), vid)
            break
        elif pre_key == key:
            break
        else:
            slot = (slot + 1) % (hash_size // 2)

# Helper: Lookup in hash table
def lookup_hash_table(key: int, hash_size: int, hash_table: ptr) -> int:
    hash_value = hash_key(key)
    slot = hash_value % (hash_size // 2)
    empty_key = 0xFFFFFFFF
    while True:
        k = atomic_load(hash_table + slot)
        if k == key:
            return atomic_load(hash_table + slot + (hash_size // 2))
        elif k == empty_key:
            return empty_key
        else:
            slot = (slot + 1) % (hash_size // 2)
    return empty_key

# Helper: Save coordinates based on order
def save_result_by_order(output: ptr, x: int, y: int, z: int, order: str):
    if order == "XYZ":
        output[0] = sycl_uint4(0, x, y, z)
    elif order == "ZYX":
        output[0] = sycl_uint4(0, z, y, x)

# Kernel 1: Build Hash Table
def kernel_build_hash_table(points: ptr, min_range: tuple, voxel_size: tuple, grid_size: tuple, 
                            hash_size: int, hash_table: ptr, real_voxel_num: ptr, num_points: int):
    point_idx = get_global_id()
    if point_idx >= num_points: return
    
    px = points[point_idx * 5 + 0]
    py = points[point_idx * 5 + 1]
    pz = points[point_idx * 5 + 2]
    
    vx = int((px - min_range[0]) / voxel_size[0])
    vy = int((py - min_range[1]) / voxel_size[1])
    vz = int((pz - min_range[2]) / voxel_size[2])
    
    if vx < 0 or vx >= grid_size[0] or vy < 0 or vy >= grid_size[1] or vz < 0 or vz >= grid_size[2]:
        return
        
    voxel_offset = (vz * grid_size[1] + vy) * grid_size[0] + vx
    insert_to_hash_table(voxel_offset, real_voxel_num, hash_size, hash_table)

# Kernel 2: Voxelization (Scatter)
def kernel_voxelization(points: ptr, voxel_indices: ptr, 
                        num_points_per_voxel: ptr, voxels_temp: ptr,
                        hash_size: int, hash_table: ptr, max_voxels: int,
                        max_points_per_voxel: int, num_feature: int, order: str,
                        min_range: tuple, max_range: tuple, voxel_size: tuple, grid_size: tuple, num_points: int):
    point_idx = get_global_id()
    if point_idx >= num_points: return
    
    px = points[point_idx * 5 + 0]
    py = points[point_idx * 5 + 1]
    pz = points[point_idx * 5 + 2]
    
    if px < min_range[0] or px >= max_range[0] or py < min_range[1] or py >= max_range[1] or pz < min_range[2] or pz >= max_range[2]:
        return
        
    vx = int((px - min_range[0]) / voxel_size[0])
    vy = int((py - min_range[1]) / voxel_size[1])
    vz = int((pz - min_range[2]) / voxel_size[2])
    
    if vx < 0 or vx >= grid_size[0] or vy < 0 or vy >= grid_size[1] or vz < 0 or vz >= grid_size[2]:
        return
        
    voxel_offset = (vz * grid_size[1] + vy) * grid_size[0] + vx
    voxel_id = lookup_hash_table(voxel_offset, hash_size, hash_table)
    
    if voxel_id >= max_voxels:
        return
        
    current_num = atomic_fetch_add(num_points_per_voxel + voxel_id, 1)
    
    if current_num < max_points_per_voxel:
        dst_offset = voxel_id * (num_feature * max_points_per_voxel) + current_num * num_feature
        src_offset = point_idx * num_feature
        for feature_idx in range(num_feature):
            voxels_temp[dst_offset + feature_idx] = points[src_offset + feature_idx]
            
    save_result_by_order(voxel_indices + voxel_id, vx, vy, vz, order)

# Kernel 3: Reduce Mean
def kernel_reduce_mean(num_points_per_voxel: ptr, voxels_temp: ptr, 
                       voxel_features: ptr, max_voxels: int, 
                       max_points_per_voxel: int, num_feature: int):
    voxel_idx = get_global_id()
    if voxel_idx >= max_voxels: return
    
    valid_points_num = num_points_per_voxel[voxel_idx]
    if valid_points_num <= 0:
        return
        
    if valid_points_num > max_points_per_voxel:
        valid_points_num = max_points_per_voxel
        
    base_offset = voxel_idx * num_feature * max_points_per_voxel
    
    for feature_idx in range(num_feature):
        sum_val = voxels_temp[base_offset + feature_idx]
        for point_idx in range(1, valid_points_num):
            sum_val += voxels_temp[base_offset + point_idx * num_feature + feature_idx]
        mean_val = sum_val / valid_points_num
        voxel_features[voxel_idx * num_feature + feature_idx] = sycl_half(mean_val)
```

### Edge Cases and Pitfalls
*   **Div-by-zero in reduce_mean**: If `valid_points_num` is 0, division by zero occurs [S1, unofficial]. The code handles this by checking `if (valid_points_num <= 0) return;` before the accumulation loop [S1, unofficial]. This is necessary because `reduce_mean` is launched over `max_voxels` (including empty slots initialized to 0xff/0) to avoid host synchronization [S1, unofficial].
*   **Level Zero Backend Bug**: On Intel Arc [0xb080], the Level Zero backend causes segmentation faults [S1, unofficial]. The OpenCL backend must be used via `ONEAPI_DEVICE_SELECTOR=opencl:gpu` [S1, unofficial].
*   **Precision**: Intel GPU floating-point division may not be IEEE-correctly rounded, leading to ±1 voxel boundary shifts in real data (approx. 0.04% deviation) [S1, unofficial]. Synthetic data is bit-exact [S1, unofficial].
*   **Memory Latency Bound**: The voxelization kernel is memory-latency-bound due to random access in the hash table and scattered writes [S1, unofficial]. It does not saturate memory bandwidth [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ for hash table construction and scattering, where $N$ is the number of points [S1, unofficial]. The reduce mean step is $O(V \cdot M \cdot F)$, where $V$ is the number of voxels, $M$ is max points per voxel, and $F$ is the number of features [S1, unofficial].
*   **Memory Complexity**: $O(P)$ for the hash table, where $P$ is the max number of points (specifically $2 \cdot P \cdot 2 \cdot 4$ bytes) [S1, unofficial]. This avoids the $O(G)$ memory requirement of dense voxelization, where $G$ is the total number of grid cells [S1, unofficial].
*   **Measured Performance**: On Intel Arc Graphics [0xb080] with 240k real points, the optimized version achieves a 3.5-3.8x speedup, reducing wall time from 1.938ms to 0.530ms [S1, unofficial].
*   **Scaling**: The hash-table approach scales with the number of points, not the grid size [S1, unofficial]. This allows it to handle fine-grained voxelization parameters (e.g., 1440x1440x40 grid) that would cause Out-Of-Memory (OOM) errors in dense implementations [S1, unofficial].
*   **Strengths**: Memory efficiency for sparse data; ability to run with fine voxel sizes; portability to Intel hardware via SYCL [S1, unofficial].
*   **Limitations**: Memory-latency bound due to random hash table access; performance is limited by hash collisions and cache misses; requires careful handling of atomic operations and backend-specific bugs [S1, unofficial].
*   **When to use**: When voxelizing sparse lidar data with high-resolution grids where dense voxelization would exceed memory limits [S1, unofficial].
*   **When not to use**: When the grid is very coarse and dense access patterns are more efficient [S1, unofficial].

## Background
This method is a SYCL port of the NVIDIA BEVFusion PointPillars lidar voxelization operator (`lidar-voxelization.cu`) [S1, unofficial]. It was developed to enable BEVFusion workloads on Intel Arc GPUs, addressing the memory constraints of dense voxelization in high-resolution settings [S1, unofficial]. The implementation was validated for correctness against CPU references and tested on real-world nuScenes lidar data [S1, unofficial].

## Sources
[S1] wall1688/bevfusion-voxelization-sycl, https://github.com/wall1688/bevfusion-voxelization-sycl, fetched 2026-10-26 (unofficial)
