# Hash-Table Voxelization (SYCL)

Also called: BEVFusion Voxelization (SYCL Port), SYCL BEVFusion Voxelization, lidar-voxelization.cu port

## Overview
A SYCL implementation of the NVIDIA BEVFusion PointPillars lidar voxelization operator that uses open-addressing hash tables for sparse voxel storage, scatter for point feature aggregation, and reduce_mean for final output [S1, unofficial]. It solves the memory overflow problem of dense voxelization on fine-grained grids by allocating memory proportional to the number of points rather than the grid volume [S1, unofficial]. Unlike its CUDA parent [GPU-based Voxelization (CUDA)], this method is optimized for Intel Arc GPUs using relaxed atomics and register accumulation, achieving 3.5–3.8× speedup over the baseline while maintaining half-precision accuracy [S1, unofficial].

## How it works
**Inputs:**
- `points`: Array of $N$ points, each with $(x, y, z)$ coordinates and $F$ features (e.g., intensity, ring index). Format: $[N, 5]$ or $[N, F+3]$ [S1, unofficial].
- `min_range`, `max_range`: 3D vectors defining the voxelization bounds [S1, unofficial].
- `voxel_size`: 3D vector defining voxel dimensions [S1, unofficial].
- `max_voxels`: Maximum number of occupied voxels [S1, unofficial].
- `max_points_per_voxel`: Maximum points per voxel [S1, unofficial].
- `num_feature`: Number of features per point ($F$) [S1, unofficial].
- `hash_table_size`: Size of the hash table buffer [S1, unofficial].

**Outputs:**
- `voxel_features`: Output array of shape $[M, F]$, where $M \le \min(N, \text{max\_voxels})$ is the number of valid voxels [S1, unofficial].
- `voxel_coords`: Coordinates of the valid voxels, stored in a `sycl::uint4` structure with a leading zero [S1, unofficial].

**Data Structures:**
1. **Hash Table**: A flat array of size `hash_table_size` [S1, unofficial]. It stores keys (voxel offsets) and values (voxel IDs) in two contiguous halves [S1, unofficial].
   - Layout: `hash_table[0 ... hash_size/2 - 1]` stores keys. `hash_table[hash_size/2 ... hash_size - 1]` stores values [S1, unofficial].
   - Key type: `uint32_t`. Value type: `uint32_t` [S1, unofficial].
   - Empty key marker: `UINT32_MAX` [S1, unofficial].
2. **Voxel Feature Buffer (`voxels_temp`)**: Temporary buffer for aggregation [S1, unofficial]. Size: `max_voxels * max_points_per_voxel * num_feature` [S1, unofficial]. Type: `float` for intermediate accumulation, cast to `half` for output [S1, unofficial].
3. **Point Count Buffer (`num_points_per_voxel`)**: Array of size `max_voxels` [S1, unofficial]. Tracks the number of points currently stored in each voxel [S1, unofficial]. Type: `uint32_t` [S1, unofficial].

**Parameters:**
- `CoordinateOrder`: Template parameter `XYZ` or `ZYX`. Determines the order of coordinates stored in the output voxel coordinate vector [S1, unofficial].
- `VOX_RELAXED_ATOMICS`: Compilation flag. If defined, uses `memory_order_relaxed` for atomic operations; otherwise uses `memory_order_seq_cst` [S1, unofficial].

**Algorithm Steps:**

1. **Compute Grid Dimensions**:
   Calculate grid size $G = (G_x, G_y, G_z)$:
   $$ G_x = \text{round}\left(\frac{\text{max\_range}.x - \text{min\_range}.x}{\text{voxel\_size}.x}\right) $$
   (Similarly for $G_y, G_z$) [S1, unofficial].

2. **Build Hash Table (Kernel 1)**:
   For each point $i$ with coordinates $(p_x, p_y, p_z)$:
   a. Compute voxel indices:
      $$ v_x = \left\lfloor \frac{p_x - \text{min\_range}.x}{\text{voxel\_size}.x} \right\rfloor $$
      (Similarly for $v_y, v_z$) [S1, unofficial].
   b. Check bounds: If $v_x < 0$ or $v_x \ge G_x$ (same for $y, z$), discard point [S1, unofficial].
   c. Compute linear voxel offset:
      $$ \text{voxel\_offset} = (v_z \cdot G_y + v_y) \cdot G_x + v_x $$
   d. Insert into hash table:
      Call `insert_to_hash_table(voxel_offset, value_ptr, hash_size, hash_table)` [S1, unofficial].
      - Compute hash: $h = \text{hash}(\text{voxel\_offset})$ [S1, unofficial].
      - Slot: $s = h \pmod{\text{hash\_size}/2}$ [S1, unofficial].
      - Loop:
        1. Attempt to swap `UINT32_MAX` with `voxel_offset` at `hash_table[s]` using atomic CAS [S1, unofficial].
        2. If successful (was empty), assign a new voxel ID by atomically incrementing `value_ptr` [S1, unofficial].
        3. If key already exists, break [S1, unofficial].
        4. If collision, probe next slot: $s = (s + 1) \pmod{\text{hash\_size}/2}$ [S1, unofficial].

3. **Voxelization Scatter (Kernel 2)**:
   For each point $i$:
   a. Compute $v_x, v_y, v_z$ and $\text{voxel\_offset}$ as in Step 2 [S1, unofficial].
   b. Lookup hash table: Call `lookup_hash_table(voxel_offset, hash_size, hash_table)` [S1, unofficial].
      - Compute $h = \text{hash}(\text{voxel\_offset})$ [S1, unofficial].
      - Slot $s = h \pmod{\text{hash\_size}/2}$ [S1, unofficial].
      - Loop:
        1. Load key $k$ from `hash_table[s]` [S1, unofficial].
        2. If $k == \text{voxel\_offset}$, return value from `hash_table[s + hash_size/2]` [S1, unofficial].
        3. If $k == \text{UINT32\_MAX}$, return `UINT32_MAX` (not found) [S1, unofficial].
        4. Probe next slot [S1, unofficial].
   c. If returned `voxel_id` is `UINT32_MAX` or $\ge \text{max\_voxels}$, discard [S1, unofficial].
   d. Atomically increment `num_points_per_voxel[voxel_id]` to get `current_num` [S1, unofficial].
   e. If `current_num` $\ge \text{max\_points\_per\_voxel}$, discard [S1, unofficial].
   f. Scatter features:
      $$ \text{dst\_offset} = \text{voxel\_id} \cdot (\text{num\_feature} \cdot \text{max\_points\_per\_voxel}) + \text{current\_num} \cdot \text{num\_feature} $$
      $$ \text{src\_offset} = i \cdot \text{num\_feature} $$
      For $f$ from 0 to $\text{num\_feature}-1$:
      $$ \text{voxels\_temp}[\text{dst\_offset} + f] = \text{points}[\text{src\_offset} + f] $$
   g. Save coordinates:
      Call `save_result_by_order<order>((sycl::uint4*)voxel_indices + voxel_id, v_x, v_y, v_z)` [S1, unofficial].

4. **Reduce Mean (Kernel 3)**:
   For each voxel $j$ from 0 to $\text{max\_voxels}-1$:
   a. Let $C = \text{num\_points\_per\_voxel}[j]$ [S1, unofficial].
   b. Clamp $C = \min(C, \text{max\_points\_per\_voxel})$ [S1, unofficial].
   c. If $C \le 0$, skip (output 0 or handle empty) [S1, unofficial].
   d. For each feature $f$ from 0 to $\text{num\_feature}-1$:
      1. Initialize sum $S = 0$.
      2. For $k$ from 0 to $C-1$:
         $$ \text{offset} = j \cdot (\text{num\_feature} \cdot \text{max\_points\_per\_voxel}) + k \cdot \text{num\_feature} $$
         $$ S += \text{voxels\_temp}[\text{offset} + f] $$
      3. Average: $A = S / C$.
      4. Store in output:
         $$ \text{voxel\_features}[j \cdot \text{num\_feature} + f] = \text{half}(A) $$

**Hash Function:**
$$ k \leftarrow k \oplus (k \gg 16) $$
$$ k \leftarrow k \times 0x85ebca6b $$
$$ k \leftarrow k \oplus (k \gg 13) $$
$$ k \leftarrow k \times 0xc2b2ae35 $$
$$ k \leftarrow k \oplus (k \gg 16) $$
$$ \text{return } k $$ [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper: Hash function
def hash_key(k: int) -> int:
    k = k ^ (k >> 16)
    k = k * 0x85ebca6b
    k = k ^ (k >> 13)
    k = k * 0xc2b2ae35
    k = k ^ (k >> 16)
    return k

# Helper: Insert into hash table
def insert_to_hash_table(key: int, value_ptr: list, hash_size: int, hash_table: list) -> None:
    hash_val = hash_key(key)
    slot = hash_val % (hash_size // 2)
    empty_key = 0xFFFFFFFF
    while True:
        pre_key = atomic_cas(hash_table, slot, empty_key, key)
        if pre_key == empty_key:
            vid = atomic_fetch_add(value_ptr, 1)
            atomic_store(hash_table, slot + (hash_size // 2), vid)
            break
        elif pre_key == key:
            break
        else:
            slot = (slot + 1) % (hash_size // 2)

# Helper: Lookup in hash table
def lookup_hash_table(key: int, hash_size: int, hash_table: list) -> int:
    hash_val = hash_key(key)
    slot = hash_val % (hash_size // 2)
    empty_key = 0xFFFFFFFF
    while True:
        k = atomic_load(hash_table, slot)
        if k == key:
            return atomic_load(hash_table, slot + (hash_size // 2))
        elif k == empty_key:
            return empty_key
        else:
            slot = (slot + 1) % (hash_size // 2)
    return empty_key

# Helper: Save coordinates
def save_result_by_order(order: str, output: list, x: int, y: int, z: int) -> None:
    if order == "XYZ":
        output[0] = (0, x, y, z)
    elif order == "ZYX":
        output[0] = (0, z, y, x)

# Main Kernel 1: Build Hash Table
def kernel_build_hash_table(points, min_range, voxel_size, grid_size, hash_table, value_ptr, hash_size, num_points):
    point_idx = get_global_id()
    if point_idx >= num_points: return
    px, py, pz = points[point_idx].xyz
    vx = floor((px - min_range.x) / voxel_size.x)
    vy = floor((py - min_range.y) / voxel_size.y)
    vz = floor((pz - min_range.z) / voxel_size.z)
    if vx < 0 or vx >= grid_size.x or vy < 0 or vy >= grid_size.y or vz < 0 or vz >= grid_size.z:
        return
    voxel_offset = (vz * grid_size.y + vy) * grid_size.x + vx
    insert_to_hash_table(voxel_offset, value_ptr, hash_size, hash_table)

# Main Kernel 2: Voxelization Scatter
def kernel_voxelization(points, num_points_per_voxel, voxels_temp, hash_table, hash_size, max_voxels, max_points_per_voxel, num_feature, order, voxel_indices, min_range, voxel_size, grid_size, num_points):
    point_idx = get_global_id()
    if point_idx >= num_points: return
    px, py, pz = points[point_idx].xyz
    vx = floor((px - min_range.x) / voxel_size.x)
    vy = floor((py - min_range.y) / voxel_size.y)
    vz = floor((pz - min_range.z) / voxel_size.z)
    if vx < 0 or vx >= grid_size.x or vy < 0 or vy >= grid_size.y or vz < 0 or vz >= grid_size.z:
        return
    voxel_offset = (vz * grid_size.y + vy) * grid_size.x + vx
    voxel_id = lookup_hash_table(voxel_offset, hash_size, hash_table)
    if voxel_id >= max_voxels: return
    current_num = atomic_add(num_points_per_voxel, voxel_id, 1)
    if current_num >= max_points_per_voxel: return
    dst_offset = voxel_id * (num_feature * max_points_per_voxel) + current_num * num_feature
    src_offset = point_idx * num_feature
    for f in range(num_feature):
        voxels_temp[dst_offset + f] = points[point_idx].features[f]
    save_result_by_order(order, voxel_indices[voxel_id], vx, vy, vz)

# Main Kernel 3: Reduce Mean
def kernel_reduce_mean(num_points_per_voxel, voxels_temp, voxel_features, max_voxels, max_points_per_voxel, num_feature):
    voxel_idx = get_global_id()
    if voxel_idx >= max_voxels: return
    valid_points_num = num_points_per_voxel[voxel_idx]
    if valid_points_num <= 0:
        for f in range(num_feature):
            voxel_features[voxel_idx * num_feature + f] = 0.0
        return
    if valid_points_num > max_points_per_voxel:
        valid_points_num = max_points_per_voxel
    for f in range(num_feature):
        sum_val = 0.0
        base_offset = voxel_idx * (num_feature * max_points_per_voxel)
        for k in range(valid_points_num):
            sum_val += voxels_temp[base_offset + k * num_feature + f]
        avg_val = sum_val / valid_points_num
        voxel_features[voxel_idx * num_feature + f] = half(avg_val)
```

**Edge cases and pitfalls:**
- Div-by-zero in reduce_mean: If `valid_points_num` is 0, division by zero occurs. The code handles this by checking `if (valid_points_num <= 0) return;` before the accumulation loop [S1, unofficial].
- Level Zero Backend Bug: On Intel Arc [0xb080], the Level Zero backend causes segmentation faults. The OpenCL backend must be used via `ONEAPI_DEVICE_SELECTOR=opencl:gpu` [S1, unofficial].
- Floating-point precision: Intel GPU float division is not IEEE-correctly rounded, causing ~0.04% voxel count deviation on real data due to boundary voxel ±1 translation. Tests use ±1 neighbor analysis to distinguish device characteristics from bugs [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ for hash table construction and scatter, where $N$ is the number of points [S1, unofficial]. The reduce mean step is $O(M \cdot F \cdot P)$, where $M$ is the number of voxels, $F$ is features, and $P$ is max points per voxel [S1, unofficial].
- **Memory Complexity**: $O(H + M \cdot P \cdot F)$, where $H$ is the hash table size [S1, unofficial]. The hash table size is typically $2 \cdot N \cdot 2 \cdot 4$ bytes (load factor 0.25) [S1, unofficial]. The feature buffer is $M \cdot P \cdot F \cdot 4$ bytes [S1, unofficial].
- **Performance**: On Intel Arc GPU, achieves 3.5–3.8× speedup over baseline (1.938ms to 0.530ms for 240k points) [S1, unofficial]. The bottleneck is memory latency due to random access in the hash table and feature buffer [S1, unofficial].
- **Strengths**: Memory efficient for fine-grained grids where dense voxelization would OOM. Suitable for large-scale lidar data [S1, unofficial].
- **Limitations**: Hash table collisions can cause performance degradation. Not suitable for very coarse grids where dense lookup is faster [S1, unofficial]. Requires careful tuning of hash table size [S1, unofficial].
- **When to use**: When voxel grid is large and sparse, or when memory is constrained [S1, unofficial]. When using Intel Arc GPUs with SYCL [S1, unofficial].
- **When not to use**: When grid is small and dense, or when using hardware with better support for dense memory access patterns [S1, unofficial].

## Background
This method is a SYCL port of the NVIDIA BEVFusion PointPillars lidar voxelization CUDA operator [S1, unofficial]. It was developed to run on Intel Arc GPUs (specifically B390, ~29GB) using oneAPI 2025.3.3 and the OpenCL backend [S1, unofficial]. The original CUDA implementation uses a hash-table for open addressing, scatter for point feature storage, and reduce_mean for voxel aggregation, operating in half precision with XYZ or ZYX coordinate ordering [S1, unofficial]. The port includes optimizations such as relaxed atomics, removal of host synchronization, removal of memset, and register accumulation for reduce_mean [S1, unofficial].

## Sources
[S1] wall1688/bevfusion-voxelization-sycl, https://github.com/wall1688/bevfusion-voxelization-sycl, fetched 2026-10-26 (unofficial)
