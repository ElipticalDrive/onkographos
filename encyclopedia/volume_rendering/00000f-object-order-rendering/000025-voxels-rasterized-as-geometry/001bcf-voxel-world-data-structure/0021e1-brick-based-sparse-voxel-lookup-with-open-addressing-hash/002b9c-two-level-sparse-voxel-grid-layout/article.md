# Two-Level Sparse Voxel Grid Layout

Also called: BrickMap, BrickPool, Brickmaps / two-level grids, brickgrid, two-level grids

## Overview
Two-Level Sparse Voxel Grid Layout stores a sparse voxel world using an outer grid of cells pointing to fixed-size inner bricks of packed voxels [S1, unofficial]. It differs from its parent [Brick-based Sparse Voxel Lookup with Open-Addressing Hash](2587-brick-based-sparse-voxel-lookup-with-open-addressing-hash.md) by using a uniform grid for the top level rather than a hash table, trading hash collision resolution overhead for simpler, direct indexing at the cost of potential empty top-level cells [S2].

## How it works
**Inputs and Outputs**
- Input: World dimensions in voxels (`WORLDSIZE`, `BRICKSIZE`) and voxel data (occupancy, material, colour) [S1, unofficial][S2].
- Output: A memory layout consisting of a top-level grid of pointers and a dynamic brick pool [S1, unofficial].

**Data Structures**
1. **Top-Level Grid**: A 3D array of size $GRIDSIZE^3$ [S1, unofficial][S2]. Each cell stores a pointer (or index) to a brick, or `null` if the region is empty [S1, unofficial].
   - $GRIDSIZE = \lceil WORLDSIZE / BRICKSIZE \rceil$ [S1, unofficial].
   - Default `WORLDSIZE` is 512, default `GRIDSIZE` is 64 [S1, unofficial].
2. **Brick (BrickMap)**: A fixed-size structure representing an $8 \times 8 \times 8$ block of voxels [S2].
   - **Occupancy Mask**: A 512-bit bitset indicating which of the 512 voxels are active [S2].
   - **Voxel Data**: Packed `uint32_t` values for active voxels [S1, unofficial].
   - **Size**: The occupancy mask alone is "exactly 71 bytes, not counting shading attributes" [S2].
   - **Colour**: Stored separately, DXT1-compressed to ~4 bits per voxel. Each brick also stores an LOD colour [S2].

**Algorithm Steps**
1. **Initialization**: Allocate the top-level grid of size $GRIDSIZE^3$ initialized to `null` [G]. Create an empty dynamic brick pool [G].
2. **Insertion**: Given a voxel coordinate $(x, y, z)$, compute brick coordinates $(b_x, b_y, b_z)$ [G]. Access the top-level grid cell at $(b_x, b_y, b_z)$ [G]. If the cell is `null`, allocate a new brick from the dynamic pool and store its index [G]. The pool grows automatically when capacity is exceeded, but is safety-clamped to $GRIDSIZE^3$ [S1, unofficial]. Compute the local voxel index within the brick and set the corresponding bit in the 512-bit occupancy mask [G]. Store the voxel data in the brick's packed array at the position corresponding to the local index among active voxels [G].
3. **Access**: To read voxel $(x, y, z)$, compute brick coordinates $(b_x, b_y, b_z)$ [G]. Check if `top_level_grid[b_x][b_y][b_z]` is `null` [G]. If so, the voxel is empty. Otherwise, retrieve the brick and check `brick.occupancy_mask[local_index]` [G]. If set, retrieve the voxel data from the brick [G].

**Formulas**
- Grid dimension: $GRIDSIZE = \lceil WORLDSIZE / BRICKSIZE \rceil$ [S1, unofficial].
- Brick coordinates: $b_x = \lfloor x / BRICKSIZE \rfloor$, $b_y = \lfloor y / BRICKSIZE \rfloor$, $b_z = \lfloor z / BRICKSIZE \rfloor$ [G].
- Local index (row-major packing): $local\_index = (x \bmod BRICKSIZE) + BRICKSIZE \cdot ((y \bmod BRICKSIZE) + BRICKSIZE \cdot (z \bmod BRICKSIZE))$ [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_grid(worlsize, bricksize):
    gridsize = (worlsize + bricksize - 1) // bricksize
    top_level = [None] * (gridsize ** 3)
    brick_pool = []
    return top_level, brick_pool, gridsize

def insert_voxel(top_level, brick_pool, gridsize, x, y, z, voxel_data, bricksize):
    bx, by, bz = x // bricksize, y // bricksize, z // bricksize
    idx = (bx * gridsize + by) * gridsize + bz
    if top_level[idx] is None:
        if len(brick_pool) >= gridsize ** 3:
            raise OverflowError("Brick pool capacity exceeded")
        brick_pool.append({"mask": 0, "data": []})
        top_level[idx] = len(brick_pool) - 1
    b_idx = top_level[idx]
    local_x, local_y, local_z = x % bricksize, y % bricksize, z % bricksize
    local_idx = local_x + bricksize * (local_y + bricksize * local_z)
    brick_pool[b_idx]["mask"] |= (1 << local_idx)
    brick_pool[b_idx]["data"].append(voxel_data)

def get_voxel(top_level, brick_pool, x, y, z, bricksize):
    bx, by, bz = x // bricksize, y // bricksize, z // bricksize
    idx = (bx * gridsize + by) * gridsize + bz
    if top_level[idx] is None:
        return None
    b_idx = top_level[idx]
    local_x, local_y, local_z = x % bricksize, y % bricksize, z % bricksize
    local_idx = local_x + bricksize * (local_y + bricksize * local_z)
    if not (brick_pool[b_idx]["mask"] & (1 << local_idx)):
        return None
    return brick_pool[b_idx]["data"][local_idx]
```

**Parameters**
- `WORLDSIZE`: World dimension in voxels. Default: 512 [S1, unofficial].
- `BRICKSIZE`: Brick dimension. Default: 8 (implied by $8 \times 8 \times 8$ bricks) [S2].
- `GRIDSIZE`: Outer grid dimension. Calculated as $WORLDSIZE / BRICKSIZE$. Default: 64 [S1, unofficial].

**Edge Cases and Pitfalls**
- **Top-Level Memory Cost**: On planet-scale worlds, the dense top-level grid becomes the largest memory cost (e.g., 64 MB static grid vs ~50 MB bricks/colour) [S2]. The top level must be sparse for large worlds [S2].
- **Precision**: The sources do not specify floating-point precision requirements [G].
- **Boundaries**: The dynamic brick pool is safety-clamped to $GRIDSIZE^3$ [S1, unofficial].

## Subtopics

### [Brick with Sparse Top-Level](6925-brick-with-sparse-top-level.md)
This method stores planet-scale voxel data using sparse $8^3$ (512 voxel) bricks organized under a sparse top-level index, combining an occupancy mask with palette-compressed material IDs to minimize memory usage. It differs from dense grid approaches by trading trivial random access for excellent streaming properties and significantly lower memory footprint, while avoiding the split/relink complexity of full sparse trees.

### Debris and Fluid Grid Handling
Debris and Fluids maintain their own small grids and convert to and from the main brick format [S3, unofficial]. There is no heightfield or mesh fallback [S3, unofficial].

## Operating characteristics
- **Measured Performance**: 40–164 MRays/s on a Radeon HD 7970 [S2]. This beat the ESVO comparison (43.8 and 22.5 MRays/s) on the same scenes [S2].
- **Strengths**: Data stays in raw form, making it directly editable [S2]. Supports streaming from disk and basic LOD [S2]. Updates are fast [S2].
- **Limitations**: The dense top-level grid does not scale to planet-scale worlds without becoming the dominant memory cost [S2].
- **When to Use**: Suitable for worlds where the top-level sparsity is low or the world size is small enough that the top-level grid fits in memory [S2].
- **When Not to Use**: Planet-scale worlds where the top-level grid would consume excessive memory (e.g., >64 MB) [S2].

## Background
The method is described in van Wingerden's thesis (2015) [S2]. It uses a uniform "brickgrid" of pointers to $8 \times 8 \times 8$ "brickmaps" [S2]. The thesis supports rendering "potentially infinite landscapes while using a finite amount of memory" [S2]. The dense top-level grid was identified as a bottleneck, with 64 MB of static grid against at most ~50 MB of bricks and colour [S2]. The "Hybrid Voxel Formats" study (Arbore et al. 2024) notes that raw grids that are too fine can be detrimental on sparse models [S2].

## Sources
[S1] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S2] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S3] Choose voxel data structure & LOD scheme #9, https://github.com/theHimanshuShekhar/bhayanakvoxel/issues/9, fetched 2026-10-28 (unofficial)
