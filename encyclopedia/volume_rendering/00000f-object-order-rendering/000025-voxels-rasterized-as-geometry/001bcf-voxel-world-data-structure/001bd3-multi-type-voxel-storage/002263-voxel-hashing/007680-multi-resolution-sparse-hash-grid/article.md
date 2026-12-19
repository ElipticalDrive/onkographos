# Multi-Resolution Sparse Hash Grid

Also called: Hash-based Multi-Resolution Voxel Grid, MrHash Grid

## Overview
The Multi-Resolution Sparse Hash Grid (MrHash) is a GPU-accelerated sparse volumetric representation that stores active voxel blocks of varying internal resolutions within a single flat hash table [S1]. It solves the problem of memory inefficiency and access latency in large-scale 3D reconstruction by maintaining constant metric block sizes while allowing internal voxel density to vary [S1]. Unlike fixed-voxel methods [Nießner et al. 2013; Oleynikova et al. 2017] or hierarchical tree structures [Museth 2013, 2021], MrHash avoids recursive descent and pointer overhead, achieving average $O(1)$ access time for insertion, deletion, and neighborhood queries [S1].

## How it works
**Inputs:** Input depth images or TSDF volumes [G]; a predefined set of resolution levels $n \in \{0, \dots, N_{\text{levels}}-1\}$ [S1]; a hash table size $n_{\text{hash}}$ [S1]; a bucket capacity $N$ for collision resolution [S1].
**Outputs:** A hash table $\mathbf{H}$ mapping spatial keys to voxel block pointers [S1]; a set of resolution-specific memory heaps $\mathbf{h}_n$ [S1].

**Data Structures:**
1. **Hash Table $\mathbf{H}$**: An array of size $n_{\text{hash}}$ [S1]. Each entry $j$ contains: $\mathbf{b}_j \in \mathbb{Z}^3$ (integer coordinates of the voxel block origin, used as the spatial key), $o_j \in \mathbb{N}$ (auxiliary offset for collision resolution), $t_j \in \mathbb{Z}$ (pointer to the voxel block data in GPU memory), and $n_j \in \mathbb{N}$ (index of the resolution level corresponding to heap $\mathbf{h}_n$) [S1].
2. **Heaps $\mathbf{h}_n$**: For each resolution level $n$, a contiguous memory block storing voxel data [S1]. Blocks are allocated from the heap corresponding to $n_j$ [S1].
3. **Collision Buckets**: Each hash entry maintains a fixed-size bucket for up to $N$ voxel blocks [S1]. Overflow is handled by appending blocks to a per-entry linked list [S1].

**Hash Function:**
The spatial key $(x, y, z)$ is mapped to a bucket index using:
$$H(x, y, z) = (x \cdot p_1 \oplus y \cdot p_2 \oplus z \cdot p_3) \bmod n_{\text{hash}}$$
where $p_1 = 73856093$, $p_2 = 19349669$, $p_3 = 83492791$ are large prime numbers [S1].

**Algorithm Steps:**
1. **Block Allocation via DDA**: Use Digital Differential Analyzer (DDA) [Amanatides and Woo 1987] to efficiently identify all intersected voxel blocks in world space [S1].
2. **Key Generation**: For each intersected block, compute its integer origin coordinates $(x, y, z)$ based on the block's metric size and the current resolution level $n$ [G].
3. **Hashing**: Compute the hash index $idx = H(x, y, z)$ [S1].
4. **Collision Resolution**: Check the fixed-size bucket at $\mathbf{H}[idx]$ [S1]. If the block $(x, y, z)$ already exists in the bucket (verified by comparing $\mathbf{b}_j$), update the existing entry [S1]. If the bucket is full ($N$ entries), append the new block to the per-entry linked list [S1]. If the block is new, allocate a new voxel block from the heap $\mathbf{h}_{n_j}$ corresponding to the resolution level $n$ [S1].
5. **Entry Update**: Store the block's origin $\mathbf{b}_j$, pointer $t_j$, resolution index $n_j$, and auxiliary offset $o_j$ in the hash table entry [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class HashEntry:
    """Fixed-size bucket storing up to N voxel blocks per hash index."""
    def __init__(self, capacity):
        self.b = [None] * capacity  # spatial keys (x, y, z)
        self.o = [0] * capacity     # auxiliary offsets for collision resolution
        self.t = [0] * capacity     # pointers to voxel block data
        self.n = [0] * capacity     # resolution level indices

class Heap:
    """Contiguous memory allocator for a specific resolution level [G]."""
    def __init__(self, block_size):
        self.block_size = block_size
        self.next_offset = 0
    def allocate(self):
        ptr = self.next_offset
        self.next_offset += self.block_size
        return ptr

def integrate_voxel_block(hash_table, heaps, block_origin, resolution_level, bucket_capacity, n_hash):
    x, y, z = block_origin
    p1, p2, p3 = 73856093, 19349669, 83492791
    idx = (x * p1 ^ y * p2 ^ z * p3) % n_hash
    entry = hash_table[idx]

    # Check fixed-size bucket for existing block
    for i in range(bucket_capacity):
        if entry.b[i] == (x, y, z):
            return entry.t[i]

    # Find first free slot in bucket
    for i in range(bucket_capacity):
        if entry.b[i] is None:
            entry.b[i] = (x, y, z)
            entry.t[i] = heaps[resolution_level].allocate()
            entry.n[i] = resolution_level
            entry.o[i] = 0  # Auxiliary offset for collision resolution [S1]
            return entry.t[i]

    # Overflow: append to per-entry linked list [S1]
    # (Standard linked list node allocation and chaining omitted [G])
    return None
```

**Edge Cases and Pitfalls:**
*   **Hash Collisions**: Handled by fixed-size buckets and linked lists [S1].
*   **Precision**: Integer coordinates must be computed accurately to avoid misalignment [G].
*   **Memory Coherence**: GPU memory indirection and dynamic branching impact performance; ensure coalesced memory access where possible [G].

## Operating characteristics
*   **Time Complexity**: Average $O(1)$ for insertion, deletion, and neighborhood queries [S1]. This avoids the $O(\log n)$ cost of octree hierarchies [S1].
*   **Memory Complexity**: Sparse storage; only active voxel blocks are stored [S1]. Memory usage scales with the number of active blocks, not the total volume [S1].
*   **Performance**: Efficient for large-scale scene reconstruction without predefined spatial bounds [S1]. GPU-friendly due to flat structure and reduced pointer chasing [S1].
*   **Strengths**: Constant-time access, no hierarchical overhead, efficient parallel execution on GPUs [S1].
*   **Limitations**: Hash collisions can cause overflow; memory locality may be suboptimal compared to dense grids [S1].

## Background
The Multi-Resolution Sparse Hash Grid was introduced in "Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..." [S1]. It builds on earlier work in voxel hashing [Nießner et al. 2013; Oleynikova et al. 2017] and hash-based collision resolution [Teschner et al. 2003] [S1]. The method addresses the limitations of fixed-voxel and tree-based approaches by providing a unified, non-hierarchical structure for multi-resolution voxel data [S1].

## Sources
[S1] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
