# Brick-of-Bricks Decomposition
Also called: Flat hierarchy of bricks

## Overview
Brick-of-Bricks Decomposition is a storage format where a volume is stored as a flat hierarchy of bricks of size $n^3$ to improve cache-coherence in volume traversal [S1, unofficial][S2, book]. It arises from the fact that octrees do not have to be fully expanded into single-voxel leaf nodes [S1, unofficial][S2, book]. It sets itself apart from fully expanded octrees by grouping voxels into contiguous blocks for raycasting very large volumes [S1, unofficial][S2, book].

## How it works
**Inputs:** An octree structure where nodes are not necessarily expanded to single-voxel leaf nodes [S1, unofficial][S2, book].
**Outputs:** A flat array of bricks of size $n^3$, along with an indexing scheme to map hierarchical positions to memory addresses for the 8-neighborhood required for trilinear interpolation [S1, unofficial][S2, book].

**Data Structures:**
1. **Brick Array:** A 1D array storing voxel data grouped into contiguous blocks of $n^3$ [S1, unofficial][S2, book].
2. **Hierarchy Index:** A structure mapping the octree topology to the flat brick array, enabling fast lookup of the 8-neighborhood for trilinear interpolation [S1, unofficial][S2, book].

**Steps:**
1. **Construct Hierarchy:** Build an octree where non-leaf nodes may store aggregate metrics (e.g., average, standard deviation, minimum-maximum range, Lipschitz range, or error measures like root mean square) [S1, unofficial][S2, book].
2. **Flatten to Bricks:** Traverse the octree and group nodes into bricks of size $n^3$ to form a flat hierarchy [S1, unofficial][S2, book].
3. **Indexing Scheme:** Implement an efficient indexing scheme to quickly find the memory address of voxels in the 8-neighborhood required for trilinear interpolation [S1, unofficial][S2, book].
4. **Raycasting:** During traversal, use the indexing scheme to access voxel data for shading and interpolation [S1, unofficial][S2, book].

**Parameters:**
* $n$: The side length of a brick in voxels. Not given in the sources.

**Edge Cases and Pitfalls:**
* **Trilinear Interpolation:** Requires access to 8 neighboring voxels. The indexing scheme must correctly resolve cross-brick boundaries to locate adjacent bricks and compute local offsets [S1, unofficial][S2, book].
* **Irregular Octrees:** Since octrees do not have to be balanced, brick layouts may vary, requiring robust coordinate-to-brick-ID mapping [S1, unofficial][S2, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_voxel(brick_array, brick_offsets, brick_id, x, y, z, n):
    """Access a voxel at local coordinates (x, y, z) in brick_id."""
    offset = x + n * y + n * n * z
    return brick_array[brick_offsets[brick_id] + offset]

def get_neighbor(brick_array, brick_offsets, brick_id, x, y, z, n, dx, dy, dz, grid_dim_x, grid_dim_y, grid_dim_z):
    """Access a neighbor voxel, handling brick boundaries using global coordinates."""
    # Compute global coordinates from local coordinates and brick ID
    # Standard practice maps brick IDs to 3D grid positions for fast neighbor lookup [G]
    bx = brick_id % grid_dim_x
    by = (brick_id // grid_dim_x) % grid_dim_y
    bz = brick_id // (grid_dim_x * grid_dim_y)
    global_x = bx * n + x
    global_y = by * n + y
    global_z = bz * n + z
    # Compute neighbor global coordinates
    nx, ny, nz = global_x + dx, global_y + dy, global_z + dz
    # Determine neighbor brick ID and local coordinates
    n_brick_id = (nz // n) * (grid_dim_x * grid_dim_y) + (ny // n) * grid_dim_x + (nx // n)
    n_local_x = nx % n
    n_local_y = ny % n
    n_local_z = nz % n
    # Handle boundary checks
    if 0 <= n_brick_id < grid_dim_x * grid_dim_y * grid_dim_z and 0 <= n_local_x < n and 0 <= n_local_y < n and 0 <= n_local_z < n:
        return get_voxel(brick_array, brick_offsets, n_brick_id, n_local_x, n_local_y, n_local_z, n)
    return None
```

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** Improves cache-coherence in volume traversal compared to fully expanded octrees [S1, unofficial][S2, book].
**Strengths:** Flat storage improves cache-coherence for large volumes [S1, unofficial][S2, book].
**Limitations:** Requires an efficient indexing scheme for neighbor access [S1, unofficial][S2, book].

## Background
Brick-of-Bricks Decomposition was introduced by Parker et al. for raycasting very large volumes [S1, unofficial][S2, book]. It arises from the fact that octrees do not have to be fully expanded into single-voxel leaf nodes [S1, unofficial][S2, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
