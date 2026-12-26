# Sparse Octree Terrain Representation

Also called: Sparse Octree Reconstruction Model, Sparse Octree Terrain

## Overview
Sparse Octree Terrain Representation replaces dense heightmap diffusion with a sparse octree structure that stores only occupied voxels, aligning with the Voxy schema to avoid wasting compute on empty cells [S1, unofficial]. It operates exclusively over the occupied $8 \times 8$ patch surface rather than diffusing all $256$ values of a full $16 \times 16$ heightmap [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A chunk identifier (`chunkX`, `chunkZ`), an $8 \times 8$ heightmap (`heightmap8x8`), biome data (`biomes64`), and a Level of Detail integer (`lod`) [S1, unofficial].
*   **Output:** A `TerrainPatch` object containing a set of occupied voxels and a binary occupancy grid [S1, unofficial].

**Data Structures**
1.  **Voxel**: An immutable value class representing a single occupied voxel at local coordinates $(x, y, z)$ [S1, unofficial]. It implements `equals` and `hashCode` to serve as a key in a Set [S1, unofficial].
2.  **TerrainPatch**: Contains two fields computed from the heightmap: `Set<Voxel> occupiedVoxels` (unmodifiable, terrain positions only) and `int[][][] octreeStructure` (an $8 \times 8 \times 8$ binary occupancy grid indexed by `[x][y][z]`) [S1, unofficial].
3.  **Constants**: `OCTREE_SIZE` is an integer constant with value $8$, defining the dimension of the binary occupancy grid and the number of Y-axis quantization levels [S1, unofficial].

**Algorithm Steps**
1.  **Validation**: Verify that the input `heightmap8x8` has dimensions exactly $8 \times 8$ [S1, unofficial]. Reject input if dimensions differ [S1, unofficial].
2.  **Smoothing**: Apply smoothing passes to the heightmap [S1, unofficial]. The number of passes is calculated as $\text{passes} = \text{OCTREE\_SIZE} - \text{lod}$ [S1, unofficial]. If $\text{lod} = 0$, apply $8$ smoothing passes for maximum detail [S1, unofficial]. If $\text{lod} \ge 8$, apply $0$ smoothing passes as a no-op [S1, unofficial].
3.  **Quantization and Grid Population**: Map the height values from the smoothed heightmap to Y-axis indices in the range $[0, \text{OCTREE\_SIZE} - 1]$ [S1, unofficial]. This quantizes the height range into `OCTREE_SIZE` levels [S1, unofficial]. Populate the `octreeStructure` $8 \times 8 \times 8$ grid by setting the binary value at the corresponding quantized Y-level to $1$ (occupied) and $0$ (empty) [S1, unofficial].
4.  **Invariant Enforcement**: Ensure that the lowest Y-level ($y=0$) in the `octreeStructure` is always occupied, even if the heightmap indicates a flat or empty terrain at that location [S1, unofficial].
5.  **Voxel Set Construction**: Iterate through the `octreeStructure` [S1, unofficial]. For every cell $(x, y, z)$ where `octreeStructure[x][y][z] == 1`, create a `Voxel(x, y, z)` and add it to the `occupiedVoxels` set [S1, unofficial]. The Set automatically handles deduplication [S1, unofficial].
6.  **Return**: Construct and return the `TerrainPatch` with the populated `occupiedVoxels` and `octreeStructure` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_sparse_octree(chunk_x, chunk_z, heightmap_8x8, biomes_64, lod):
    # 1. Validation
    if len(heightmap_8x8) != 8 or any(len(row) != 8 for row in heightmap_8x8):
        raise ValueError("Heightmap must be 8x8")

    # 2. Smoothing
    passes = 8 - lod
    smoothed_heightmap = heightmap_8x8
    if passes > 0:
        # [G] Smoothing filter not specified in sources; implement as needed.
        for _ in range(passes):
            new_grid = [[0.0] * 8 for _ in range(8)]
            for i in range(8):
                for j in range(8):
                    total = 0.0
                    count = 0
                    for di in [-1, 0, 1]:
                        for dj in [-1, 0, 1]:
                            ni, nj = i + di, j + dj
                            if 0 <= ni < 8 and 0 <= nj < 8:
                                total += smoothed_heightmap[ni][nj]
                                count += 1
                    new_grid[i][j] = total / count
            smoothed_heightmap = new_grid

    # 3. Quantization and Grid Population
    octree_structure = [[[0 for _ in range(8)] for _ in range(8)] for _ in range(8)]
    for x in range(8):
        for z in range(8):
            height_val = smoothed_heightmap[x][z]
            # [G] Quantize height to [0, 7] range based on source height scale
            y_level = max(0, min(7, int(height_val * (8 / max_height_scale))))
            octree_structure[x][y_level][z] = 1

    # 4. Invariant Enforcement: Lowest Y-level always occupied
    for x in range(8):
        for z in range(8):
            octree_structure[x][0][z] = 1

    # 5. Voxel Set Construction
    occupied_voxels = set()
    for x in range(8):
        for y in range(8):
            for z in range(8):
                if octree_structure[x][y][z] == 1:
                    occupied_voxels.add(Voxel(x, y, z))

    return TerrainPatch(occupied_voxels, octree_structure)

class Voxel:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __eq__(self, other):
        return isinstance(other, Voxel) and self.x == other.x and self.y == other.y and self.z == other.z
    def __hash__(self):
        return hash((self.x, self.y, self.z))

class TerrainPatch:
    def __init__(self, occupied_voxels, octree_structure):
        self.occupied_voxels = frozenset(occupied_voxels)
        self.octree_structure = octree_structure
```

**Parameters**
*   `OCTREE_SIZE`: $8$ [S1, unofficial].
*   `lod`: Level of Detail. $0$ is max detail, $\ge 8$ is no-op [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Flat Heightmap**: If the terrain is flat, the lowest Y-level ($y=0$) must still be marked as occupied in the `octreeStructure` to satisfy the invariant [S1, unofficial].
*   **Input Dimensions**: The method strictly requires an $8 \times 8$ heightmap [S1, unofficial]. Reject input if dimensions differ [S1, unofficial].

## Subtopics

## Operating characteristics
*   **Performance**: Significantly reduces compute waste compared to dense $16 \times 16$ heightmap diffusion by only processing occupied cells [S1, unofficial].
*   **Strengths**: Simple implementation, fixed memory usage, compatible with Voxy schema [S1, unofficial].
*   **Limitations**: Fixed resolution ($8 \times 8 \times 8$), Y-axis quantization limits vertical precision [S1, unofficial].
*   **Time Complexity**: Scales with the number of occupied voxels in the $8 \times 8$ patch rather than a fixed $16 \times 16$ grid [S1, unofficial].
*   **Memory Complexity**: Scales with the number of occupied voxels rather than storing a dense $16 \times 16 \times 8$ volume [S1, unofficial].
*   **When to use**: Used when terrain generation must align with the Voxy octree storage schema and avoid processing empty cells [S1, unofficial].
*   **When not to use**: Not given in the sources.

## Background
This method was introduced in a pull request to the LODiffusion project to align terrain generation with the Voxy octree storage schema, replacing a dense diffusion pipeline [S1, unofficial].

## Sources
[S1] feat: sparse octree terrain representation aligned with Voxy schema, https://github.com/rhythmatician/LODiffusion/pull/17, fetched 2026-10-26 (unofficial)
