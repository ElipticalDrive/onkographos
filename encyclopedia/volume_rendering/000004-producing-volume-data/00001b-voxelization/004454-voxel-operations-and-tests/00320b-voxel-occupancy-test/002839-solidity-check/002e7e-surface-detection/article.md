# Surface Detection
## Overview
Surface detection identifies voxels or particles on the boundary of a solid volume by checking their immediate neighborhood for non-solid elements [S1, unofficial][S2]. It distinguishes boundary elements from interior ones, enabling surface-specific operations like tension application or geometric area measurement [S1, unofficial][S2][S3, unofficial]. Unlike basic occupancy tests that only query a single coordinate, this method evaluates the 6-connected neighborhood or spherical occlusion to determine surface status [S1, unofficial][S2].

## How it works
The implementation adapts to discrete voxel grids or continuous particle systems [S1, unofficial][S2].

### Voxel Grid Method (libvxl)
**Inputs and Outputs**
*   **Input**: A `libvxl_map` structure containing width, height, depth, chunk pointers, and a geometry array; integer coordinates $(x, y, z)$ [S1, unofficial].
*   **Output**: Boolean `true` if the voxel is on the surface, `false` otherwise [S1, unofficial].

**Data Structures**
The map is composed of chunks, each containing blocks [S1, unofficial]. The map also maintains a `geometry` array [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```c
struct libvxl_map {
    size_t width, height, depth;
    struct libvxl_chunk* chunks;
    size_t* geometry;
    size_t streamed;
};
struct libvxl_chunk {
    struct libvxl_block* blocks;
    size_t length, index;
};
struct libvxl_block {
    uint32_t position;
    uint32_t color;
};
```
[S1, unofficial]

**Steps**
1. Check if the input map pointer is null; if so, return `false` [S1, unofficial].
2. Iterate through the 6 neighbors: $(x, y+1, z)$, $(x, y-1, z)$, $(x+1, y, z)$, $(x-1, y, z)$, $(x, y, z+1)$, $(x, y, z-1)$ [S1, unofficial].
3. For each neighbor, query its solidity status using the underlying `libvxl_map_issolid` function [S1, unofficial].
4. If any neighbor returns `false` (is not solid), immediately return `true` [S1, unofficial].
5. If all 6 neighbors are solid, return `false` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def libvxl_map_onsurface(map, x, y, z):
    if map is None:
        return False
    # Helper to check solidity; assumes a grid lookup or library call [S1, unofficial]
    def is_solid(nx, ny, nz):
        # In a real implementation, this queries the voxel grid or chunks [S1, unofficial]
        return True  # Placeholder for grid lookup
    neighbors = [(x, y+1, z), (x, y-1, z), (x+1, y, z), (x-1, y, z), (x, y, z+1), (x, y, z-1)]
    for nx, ny, nz in neighbors:
        if not is_solid(nx, ny, nz):
            return True
    return False
```
[S1, unofficial]

**Formula**
$$ \text{onsurface}(x,y,z) = \neg \text{solid}(x,y+1,z) \lor \neg \text{solid}(x,y-1,z) \lor \neg \text{solid}(x+1,y,z) \lor \neg \text{solid}(x-1,y,z) \lor \neg \text{solid}(x,y,z+1) \lor \neg \text{solid}(x,y,z-1) $$
[S1, unofficial]

**Pitfalls**
*   Boundary conditions: Coordinates outside the map bounds must be handled, typically treating out-of-bounds voxels as non-solid or air, which triggers surface detection [S1, unofficial].
*   Performance: Checking 6 neighbors per voxel can be costly; early exit upon finding the first non-solid neighbor optimizes average-case performance [S1, unofficial].

### Particle Method (Gaussian Splashing)
**Inputs and Outputs**
*   **Input**: Particle position $p_i$, radius $R$, list of neighboring particles $p_j$, distance threshold $d_0$ [S2].
*   **Output**: Boolean indicating if particle $i$ is on the surface [S2].

**Steps**
1. Encapsulate the detection particle $i$ with a spherical cover of radius $R$ [S2].
2. For each neighboring particle $j$, calculate the vector $\Delta p = p_j - p_i$ [S2].
3. Calculate projection angles $\phi$ and $\theta$ for the neighbor's projection on the spherical screen [S2]:
   $$ \phi = \tan^{-1}\left(\frac{\Delta p_y}{\sqrt{\Delta p_x^2 + \Delta p_z^2}}\right), \quad \theta = \tan^{-1}\left(\frac{\Delta p_z}{\Delta p_x}\right) $$
   $$ \Delta \theta = \tan^{-1}\left(\frac{R}{\sqrt{\|\Delta p\|^2 - R^2}}\right), \quad \Delta \phi = \Delta \theta $$
   [S2]
4. Determine the occluding area on the screen, defined as $[\theta - \Delta \theta, \theta + \Delta \theta] \times [\phi - \Delta \phi, \phi + \Delta \phi]$ [S2].
5. Parameterize the screen as an $18 \times 36$ environment map [S2]. Each column corresponds to 18 bits of an integer [S2]. Mask 36 integers and count the mask ratio to determine the shadowed area [S2].
6. If the total projection area from neighbors is below a given threshold (i.e., significant unshadowed area remains), the particle is considered on the surface [S2].

**Pitfalls**
*   The calculation assumes the particle has a finite volume [S2].
*   The method can be parallelized on the GPU as calculations for each particle are independent [S2].

### Voxel Surface Area Calculation
**Inputs and Outputs**
*   **Input**: Sparse voxel keys, optional spacing $s$ [S3, unofficial].
*   **Output**: Total surface area [S3, unofficial].

**Steps**
1. Convert voxels to packed keys with a margin of 1 using `to_keys` [S3, unofficial].
2. If no keys exist, return 0.0 [S3, unofficial].
3. Determine spacing factors $s_x, s_y, s_z$ [S3, unofficial]. If spacing $s$ is `None`, all are 1.0; otherwise, convert $s$ components to floats [S3, unofficial].
4. Calculate axis areas [S3, unofficial]:
   *   $axis\_area[0] = s_y \times s_z$ (x-normal)
   *   $axis\_area[1] = s_x \times s_z$ (y-normal)
   *   $axis\_area[2] = s_x \times s_y$ (z-normal)
5. Iterate over 6-connected neighbor offsets and key deltas [S3, unofficial].
6. For each offset, determine the axis (index of max absolute value in offset) [S3, unofficial].
7. Count exposed faces along this axis by checking which keys in `keys` do not have a neighbor in `keys + delta` [S3, unofficial].
8. Add $exposed \times axis\_area[axis]$ to the total [S3, unofficial].

**Pitfalls**
*   The method calculates the blocky (staircase) surface area by counting voxel faces with no occupied neighbor [S3, unofficial]. It overestimates smooth surface area [S3, unofficial].

## Subtopics

### [Voxel Neighbor Activation Check](21589-voxel-neighbor-activation-check.md)
Voxel Neighbor Activation Check determines which of the 6 adjacent voxels (neighbors) are active or solid for a given voxel at $(x, y, z)$, considering both internal chunk data and external heightmap boundaries. It is distinguished from simple intra-grid neighbor checks by its explicit handling of inter-grid connectivity via heightmap queries when a neighbor crosses a chunk boundary.

### Voxel Air Setting
Sets a voxel to air, updates geometry bit, and restores surface status to previously covered neighbors [S1, unofficial].
**Steps**:
1. Check bounds [S1, unofficial].
2. Record `surface_prev[6]` for neighbors: true if neighbor is not solid, or if solid and on surface [S1, unofficial].
3. Call `libvxl_map_setair_internal` and set geometry bit to 0 [S1, unofficial].
4. For each neighbor, if `!surface_prev[i]` and now on surface, call `libvxl_map_set_internal` with `DEFAULT_COLOR` [S1, unofficial].
**Pitfall**: `surface_prev` defaults to true if the neighbor is not solid, preventing false restoration of air blocks [S1, unofficial].

### Surface Tension Detection
Detection of fluid surface particles by estimating occlusion on a spherical screen cover around each particle [S2]. Interior particles are shadowed by neighbors; boundary particles have unshadowed screen areas [S2]. This is used to apply tension forces that minimize surface area in particle-based fluid simulations [S2].

### Voxel Surface Area Calculation
Calculates the blocky (staircase) surface area by counting voxel faces with no occupied neighbor [S3, unofficial]. It overestimates smooth surface area [S3, unofficial]. This method is designed for sparse voxel grids to efficiently compute geometric properties without dense grid allocation [S3, unofficial].

## Operating characteristics
*   **Time Complexity**:
    *   Voxel Grid: $O(1)$ per voxel query, as it checks a fixed 6-neighborhood [S1, unofficial].
    *   Particle Method: $O(N)$ per particle, where $N$ is the number of neighbors, involving trigonometric calculations and bit masking [S2].
    *   Surface Area: $O(K)$, where $K$ is the number of keys, iterating through neighbors once [S3, unofficial].
*   **Memory Complexity**:
    *   Voxel Grid: $O(1)$ auxiliary space for the query [S1, unofficial].
    *   Particle Method: Not given in the sources.
    *   Surface Area: $O(K)$ to store keys and intermediate counts [S3, unofficial].
*   **Strengths**:
    *   Voxel Grid: Simple, fast, and robust for blocky environments [S1, unofficial].
    *   Particle Method: Captures continuous surface dynamics and allows for parallelization on GPU [S2].
    *   Surface Area: Efficient for sparse data structures, avoiding dense grid allocation [S3, unofficial].
*   **Limitations**:
    *   Voxel Grid: Staircase artifact in surface area; sensitive to grid alignment [S3, unofficial].
    *   Particle Method: Approximate; depends on neighbor search radius and threshold [S2].
    *   Surface Area: Overestimates true smooth surface area [S3, unofficial].
*   **When to Use**:
    *   Use Voxel Grid for discrete, block-based games or simulations (e.g., Minecraft-like) [S1, unofficial].
    *   Use Particle Method for fluid simulations requiring surface tension (e.g., Gaussian Splashing) [S2].
    *   Use Surface Area Calculation for sparse voxel analysis where exact smoothness is not critical [S3, unofficial].

## Background
The voxel-based surface detection method originates from the `libvxl` library, a C-based voxel map implementation [S1, unofficial]. The particle-based method was introduced in the "Gaussian Splashing" paper for unified particle motion synthesis and rendering, extending Position-Based Fluids (PBF) with surface tension [S2]. The sparse voxel surface area calculation is part of the `sparse-cubes` library, designed for efficient sparse voxel operations [S3, unofficial].

## Sources
[S1] xtreme8000/libvxl, https://github.com/xtreme8000/libvxl, fetched 2026-10-28 (unofficial)
[S2] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S3] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
