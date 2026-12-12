# Brick-based Sparse Voxel Lookup with Open-Addressing Hash

Also called: BrickLookup, Hash Grid with Bricks

## Overview
A GPU-friendly sparse voxel storage and lookup scheme that groups active voxels into 8x8x8 bricks, stores brick occupancy as 512-bit bitsets, and maps brick coordinates to compact voxel/QEF arrays via an open-addressing hash table [S1, unofficial]. It differs from its parent [Voxel World Data Structure](1101-voxel-world-data-structure.md) by using brick-level occupancy bitsets and hash-based coordinate mapping rather than a flat HashSet of IVec3, and from its siblings [Multi-type Voxel Storage](1104-multi-type-voxel-storage.md) and [Hash-Map Voxel Storage](5782-hash-map-voxel-storage.md) by packing active voxels into fixed-size blocks for cache-friendly traversal [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Active voxel coordinates $(x, y, z)$ constrained within a grid bounding box $[grid\_min, grid\_max]$ [S1, unofficial].
*   **Output:** A `BrickLookup` structure containing hash keys, hash values, brick occupancy bitsets, and base indices for active voxels [S1, unofficial].

**Data Structures**
The core structure is `BrickLookup`, defined as [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BrickLookup:
    hash_keys: list[int]      # Open-addressing hash table keys (uint64)
    hash_vals: list[int]      # Open-addressing hash table values (uint32)
    brick_bits: list[int]     # Occupancy bitsets for each brick (uint32)
    brick_base: list[int]     # Base index into the active voxel array for each brick (int64)
    hash_capacity: int        # Capacity of the hash table (must be power of two)
```
Supporting types [S1, unofficial]:
*   `Int3`: Three integers $(x, y, z)$; component access via `(&x)[i]`.
*   `GridSpec`: Contains `voxel_size` (float3), `grid_min` (Int3), and `grid_max` (Int3).
*   `SymQEF10`: 10 floats storing the upper-triangle of a symmetric 4x4 QEF matrix.

**Constants**
*   `kBrickSize = 8` [S1, unofficial]
*   `kBrickLocalCells = 512` ($8 \times 8 \times 8$) [S1, unofficial]
*   `kBrickBitWords = 16` ($512 / 32$) [S1, unofficial]
*   `kEmptyBrickKey = 2**64 - 1` [S1, unofficial]
*   `kEmptyBrickVal = 2**32 - 1` [S1, unofficial]
*   `kOverflowBrickVal = 2**32 - 2` [S1, unofficial]

**Algorithm Steps**

1.  **Voxel Key Packing**
    Convert a global voxel coordinate $(x, y, z)$ to a dense row-major integer key relative to `grid_min` [S1, unofficial]:
    $$
    \begin{aligned}
    sx &= grid\_max.x - grid\_min.x \\
    sy &= grid\_max.y - grid\_min.y \\
    ux &= x - grid\_min.x \\
    uy &= y - grid\_min.y \\
    uz &= z - grid\_min.z \\
    key &= ux + sx \cdot (uy + sy \cdot uz)
    \end{aligned}
    $$

2.  **Voxel Key Unpacking**
    Inverse of packing. Given `key`, `sx`, `sy`, and `grid_min` [S1, unofficial]:
    $$
    \begin{aligned}
    z &= key // (sx \cdot sy) \\
    rem &= key - z \cdot (sx \cdot sy) \\
    y &= rem // sx \\
    x &= rem - y \cdot sx \\
    x_{global} &= x + grid\_min.x \\
    y_{global} &= y + grid\_min.y \\
    z_{global} &= z + grid\_min.z
    \end{aligned}
    $$

3.  **Brick Coordinate Calculation**
    Given a voxel $(x, y, z)$, compute brick coordinates $(bx, by, bz)$ and local voxel ID `local_id` within the brick [S1, unofficial]:
    $$
    \begin{aligned}
    bx &= x // kBrickSize \\
    by &= y // kBrickSize \\
    bz &= z // kBrickSize \\
    lx &= x - bx \cdot kBrickSize \\
    ly &= y - by \cdot kBrickSize \\
    lz &= z - bz \cdot kBrickSize \\
    local\_id &= lx + kBrickSize \cdot (ly + kBrickSize \cdot lz)
    \end{aligned}
    $$

4.  **Brick Hashing**
    Compute a hash for the brick key (derived from $bx, by, bz$) using a splitmix64-like mix function [S1, unofficial]:
    ```python
    def splitmix64_mix(slot_key: int) -> int:
        slot_key = (slot_key ^ (slot_key >> 33)) & 0xFFFFFFFFFFFFFFFF
        slot_key = (slot_key * 0xff51afd7ed558ccd) & 0xFFFFFFFFFFFFFFFF
        slot_key = (slot_key ^ (slot_key >> 33)) & 0xFFFFFFFFFFFFFFFF
        slot_key = (slot_key * 0xc4ceb9fe1a85ec53) & 0xFFFFFFFFFFFFFFFF
        return slot_key
    ```

5.  **Open-Addressing Lookup**
    Probe the hash table linearly using the mask `hash_capacity - 1` [S1, unofficial]:
    ```python
    def lookup_brick_bits_and_base(brick_key: int, lookup: BrickLookup) -> tuple:
        mask = lookup.hash_capacity - 1
        slot_key = splitmix64_mix(brick_key)
        index = slot_key & mask
        while True:
            key = lookup.hash_keys[index]
            if key == kEmptyBrickKey:
                return None, None  # Brick not found
            if key == brick_key:
                val = lookup.hash_vals[index]
                if val == kOverflowBrickVal:
                    return None, None  # Overflow/error
                return lookup.brick_bits, val  # Returns brick_bits pointer and brick_base index [G]
            index = (index + 1) & mask
    ```

6.  **Voxel Lookup in Brick**
    To find the index of a specific active voxel within a brick [S1, unofficial]:
    ```python
    def lookup_voxel_row_in_bricks(x: int, y: int, z: int, grid_min: Int3, grid_max: Int3, lookup: BrickLookup) -> int:
        # Check bounds
        if not (grid_min.x <= x < grid_max.x and grid_min.y <= y < grid_max.y and grid_min.z <= z < grid_max.z):
            return -1
        # Compute brick coords and local voxel ID
        bx, by, bz = x // kBrickSize, y // kBrickSize, z // kBrickSize [G]
        lx, ly, lz = x - bx * kBrickSize, y - by * kBrickSize, z - bz * kBrickSize [G]
        local_id = lx + kBrickSize * (ly + kBrickSize * lz)
        # Call lookup_brick_bits_and_base
        brick_bits, brick_base = lookup_brick_bits_and_base((bx, by, bz), lookup) [G]
        if brick_bits is None:
            return -1
        # Check occupancy bit
        word_idx = local_id // 32
        bit_idx = local_id % 32
        if not (brick_bits[word_idx] & (1 << bit_idx)):
            return -1
        # Compute rank (number of active voxels before local_id)
        rank = 0
        for i in range(word_idx):
            rank += brick_bits[i].bit_count()
        mask_pre = (1 << bit_idx) - 1
        rank += (brick_bits[word_idx] & mask_pre).bit_count() [G]
        return brick_base + rank
    ```

7.  **Ray Traversal**
    Traverse the brick structure along a ray, handling negative directions, zero direction components, and brick boundaries correctly [G]:
    ```python
    def traverse_bricks(origin: list[float], direction: list[float], grid_min: Int3, grid_max: Int3, lookup: BrickLookup) -> list[tuple[int, int, int]]:
        hits = []
        # Compute entry/exit t for the grid bounding box
        t_min = max((grid_min[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf') for i in range(3))
        t_max = min((grid_max[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf') for i in range(3))
        if t_min > t_max:
            return hits

        # Compute step direction and initial t_max for each axis
        steps = [1 if direction[i] > 0 else -1 for i in range(3)]
        t_maxs = [((grid_min[i] if steps[i] == -1 else grid_max[i]) - origin[i]) / direction[i] if direction[i] != 0 else float('inf') for i in range(3)] [G]
        t_deltas = [kBrickSize / abs(direction[i]) if direction[i] != 0 else float('inf') for i in range(3)]

        # Initial brick coordinates
        bx = int(origin[0] // kBrickSize)
        by = int(origin[1] // kBrickSize)
        bz = int(origin[2] // kBrickSize)

        while t_min <= t_max:
            # Check current brick
            brick_bits, brick_base = lookup_brick_bits_and_base((bx, by, bz), lookup) [G]
            if brick_bits is not None:
                # Traverse voxels within this brick
                for local_id in range(kBrickLocalCells):
                    if brick_bits[local_id // 32] & (1 << (local_id % 32)):
                        lx = local_id % kBrickSize
                        ly = (local_id // kBrickSize) % kBrickSize
                        lz = local_id // (kBrickSize * kBrickSize)
                        hits.append((bx * kBrickSize + lx, by * kBrickSize + ly, bz * kBrickSize + lz)) [G]
            # Advance to next brick
            if t_maxs[0] < t_maxs[1]:
                if t_maxs[0] < t_maxs[2]:
                    t_min = t_maxs[0]; bx += steps[0]
                else:
                    t_min = t_maxs[2]; bz += steps[2]
            else:
                if t_maxs[1] < t_maxs[2]:
                    t_min = t_maxs[1]; by += steps[1]
                else:
                    t_min = t_maxs[2]; bz += steps[2]
            # Update t_maxs
            t_maxs[0] += t_deltas[0] if t_deltas[0] != float('inf') else 0 [G]
            t_maxs[1] += t_deltas[1] if t_deltas[1] != float('inf') else 0 [G]
            t_maxs[2] += t_deltas[2] if t_deltas[2] != float('inf') else 0 [G]
        return hits
    ```

**Pitfalls**
*   Hash table capacity must be a power of two for the bitwise mask `(hash_capacity - 1)` to function correctly as a modulo operator [S1, unofficial].
*   `lookup_voxel_row_in_bricks` returns -1 if the voxel is inactive or out of bounds; callers must check for this sentinel [S1, unofficial].

## Subtopics

### [GPU-based Hash Table for Ray Guidance](2824-gpu-based-hash-table-for-ray-guidance.md)
This method provides efficient communication of ray guidance information (specifically, brick IDs) from the GPU, where rays are cast, to the CPU I/O layer, which manages volume data residency. It solves the problem of identifying non-resident bricks required for ray continuation without the overhead of locks or complex synchronization primitives. Unlike a standard hash map, it functions as a set where keys are values, storing only the presence of requested bricks to trigger data loading.

### [Two-Level Sparse Voxel Grid Layout](5065-two-level-sparse-voxel-grid-layout.md)
Two-Level Sparse Voxel Grid Layout stores a sparse voxel world using an outer grid of cells pointing to fixed-size inner bricks of packed voxels. It differs from its parent [Brick-based Sparse Voxel Lookup with Open-Addressing Hash](2587-brick-based-sparse-voxel-lookup-with-open-addressing-hash.md) by using a uniform grid for the top level rather than a hash table, trading hash collision resolution overhead for simpler, direct indexing at the cost of potential empty top-level cells.

### Block-hash allocation
Stores voxel state as fixed 8×8×8 blocks with hash-based bookkeeping, allocating every cell within a block regardless of activity status [S2, unofficial]. Hash allocator resize step requests a single contiguous slot buffer [S2, unofficial]. At fine voxel sizes or large trajectories, this contiguous allocation exceeds available GPU memory (e.g., 48 GB), causing out-of-memory crashes [S2, unofficial]. nvblox OOMs at Mai City 5 cm, KITTI 10 cm (all sequences), KITTI seq 02 5 cm, and KITTI Occupancy 1 cm [S2, unofficial]. Open3D crashes at Replica 3 mm and KITTI 3 mm [S2, unofficial]. Per-block bookkeeping cost is roughly fixed per frame regardless of voxel size [S2, unofficial]. Amortized efficiently over tightly packed contiguous allocations in Open3D, but penalizes time when sparse occupancy sidecars remain sparse [S2, unofficial].

### Block-Sparse Hash Grid
A sparse-volumetric representation where integer block coordinates (typically 8^3 voxels per block) are inserted into a parallel hash map [S2, unofficial]. Each occupied block heap-allocates a dense voxel payload [S2, unofficial]. Built around a static fusion-and-query loop [S2, unofficial]. They grow topology as new observations arrive but do not support bulk topological rewriting (dilation, union, pruning, refinement) [S2, unofficial].

## Operating characteristics
*   **Performance:** On Mai City and KITTI, this approach is 3.6–5.7× faster than nvblox at every cell where both run [S2, unofficial]. The speedup narrows monotonically as voxel size shrinks (e.g., 5.7× at 40 cm Mai City to 3.6× at 10 cm Mai City) [S2, unofficial].
*   **Scaling:** Scales through 1.25 cm on Mai City at 37.1 GB / 938.7 M voxels [S2, unofficial]. nvblox OOMs at 5 cm on Mai City and 10 cm on KITTI sequences due to contiguous buffer allocation limits [S2, unofficial].
*   **Strengths:** Efficient GPU communication, no locks, handles large sparse volumes better than contiguous block allocators [S2, unofficial].
*   **Limitations:** Hash table capacity must be power of two [S1, unofficial].

## Background
Originated in the context of GPU-accelerated sparse voxel rendering and reconstruction [S1, unofficial]. The specific implementation details are drawn from the `o-voxel-gpu` project [S1, unofficial]. The broader context of block-sparse hash grids was popularized by KinectFusion [S2, unofficial] and extended by Voxblox [S2, unofficial] and nvblox [S2, unofficial]. The open-addressing hash approach with brick-based occupancy is a variant designed to optimize for GPU memory bandwidth and parallel access patterns [S1, unofficial].

## Sources
[S1] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S2] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
