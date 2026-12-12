# Sparse Octree Terrain Representation

Also called: Sparse Octree Reconstruction Model, Sparse Octree Terrain

## Overview
Sparse Octree Terrain Representation replaces dense heightmap diffusion with a sparse octree structure that stores only occupied voxels, aligning with the Voxy schema to avoid wasting compute on empty cells [S1, unofficial]. Unlike previous methods that diffuse all 256 values of a full 16x16 heightmap regardless of terrain presence, this method operates only over the occupied 8x8 patch surface, storing non-empty octree nodes to reduce memory and processing overhead [S1, unofficial].

## How it works
**Inputs:**
- `chunkX`, `chunkZ`: Integer coordinates of the terrain chunk [S1, unofficial].
- `heightmap8x8`: An 8x8 integer array representing the local heightmap [S1, unofficial].
- `biomes64`: Biome data associated with the chunk [S1, unofficial].
- `lod`: Level of Detail integer where 0 yields the most detail and values $\ge$ 8 act as a no-op [S1, unofficial].

**Outputs:**
- `TerrainPatch`: An object containing two fields computed from the heightmap [S1, unofficial].
    - `occupiedVoxels`: An immutable `Set<Voxel>` of terrain positions [S1, unofficial].
    - `octreeStructure`: An `int[8][8][8]` binary occupancy grid [S1, unofficial].

**Data Structures:**
1.  **Voxel**: An immutable value class representing a single occupied voxel at $(x, y, z)$ in octree-local space [S1, unofficial]. It implements `equals` and `hashCode` to be safe as a `Set` key [S1, unofficial].
2.  **TerrainPatch**: Contains two fields computed from the heightmap [S1, unofficial].
    - `Set<Voxel> occupiedVoxels`: Unmodifiable set of terrain positions [S1, unofficial].
    - `int[][][] octreeStructure`: An 8x8x8 binary occupancy grid indexed by `[x][y][z]` where the Y-axis quantizes the height range into `OCTREE_SIZE` levels [S1, unofficial].
3.  **Constants**:
    - `OCTREE_SIZE`: Integer constant with value 8, defining the dimension of the binary occupancy grid and the number of Y-axis quantization levels [S1, unofficial].

**Algorithm:**
The generation is performed by `buildSparseOctree(chunkX, chunkZ, heightmap8x8, biomes64, lod)` in `DiffusionChunkGenerator` [S1, unofficial].

1.  **Validation**: Validate that `heightmap8x8` has dimensions 8x8 and reject input if dimensions are incorrect [S1, unofficial].
2.  **Smoothing**: Apply `OCTREE_SIZE - lod` smoothing passes to the heightmap [S1, unofficial].
    - If `lod` = 0, apply 8 smoothing passes for the most detail [S1, unofficial].
    - If `lod` $\ge$ 8, apply 0 smoothing passes as a no-op [S1, unofficial].
3.  **Quantization and Occupancy**:
    - Quantize the height values into `OCTREE_SIZE` (8) levels along the Y-axis [S1, unofficial].
    - Construct the `octreeStructure` as an 8x8x8 binary grid where `octreeStructure[x][y][z] = 1` if the voxel is occupied and `0` otherwise [S1, unofficial].
    - **Invariant**: The lowest Y-level in the octree structure must always be occupied, even in the edge case of a flat heightmap [S1, unofficial].
4.  **Voxel Set Construction**:
    - Iterate through the `octreeStructure` [S1, unofficial].
    - For each occupied voxel at $(x, y, z)$, create a `Voxel` object and add it to `occupiedVoxels` [S1, unofficial].
5.  **Return**: Return a `TerrainPatch` object with the populated `occupiedVoxels` and `octreeStructure` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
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

def build_sparse_octree(chunk_x, chunk_z, heightmap_8x8, biomes_64, lod):
    # 1. Validation
    if len(heightmap_8x8) != 8 or any(len(row) != 8 for row in heightmap_8x8):
        raise ValueError("Heightmap must be 8x8")

    # 2. Smoothing
    # Sources do not specify the exact smoothing kernel or quantization formula [G]
    passes = 8 - lod
    smoothed_heightmap = heightmap_8x8  # Placeholder for unspecified smoothing logic

    # 3. Quantization and Occupancy
    OCTREE_SIZE = 8
    octree_structure = [[[0 for _ in range(OCTREE_SIZE)] for _ in range(OCTREE_SIZE)] for _ in range(OCTREE_SIZE)]
    occupied_voxels = set()

    for x in range(8):
        for z in range(8):
            height = smoothed_heightmap[x][z]
            # Quantize height into OCTREE_SIZE levels along the Y-axis
            # Exact mapping formula not detailed in sources [G]
            y_level = height % OCTREE_SIZE

            # Mark occupied voxel in the binary grid
            octree_structure[x][y_level][z] = 1
            occupied_voxels.add(Voxel(x, y_level, z))

            # Lowest-Y-level Invariant: y=0 must always be occupied
            octree_structure[x][0][z] = 1
            occupied_voxels.add(Voxel(x, 0, z))

    # 4. Return
    return TerrainPatch(occupied_voxels, octree_structure)
```

**Edge Cases and Pitfalls:**
- **Lowest-Y-level Invariant**: The lowest Y-level (y=0) in the octree structure must always be occupied, even if the terrain is flat or the quantized height is 0 [S1, unofficial].
- **Flat Heightmap**: The invariant applies specifically to flat heightmaps to ensure no empty base layers exist [S1, unofficial].
- **Input Dimensions**: The input heightmap must be exactly 8x8, as incorrect dimensions cause immediate rejection [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Depends on the number of smoothing passes [S1, unofficial]. For a fixed 8x8 patch, it is $O(1)$ with respect to chunk size, but scales linearly with the number of smoothing passes ($O(OCTREE\_SIZE - lod)$) [S1, unofficial].
- **Memory Complexity**: Proportional to the number of occupied voxels [S1, unofficial]. In the worst case it stores 8x8x8 voxels, but sparsity reduces this significantly in empty regions [S1, unofficial].
- **Performance**: Reduces compute waste by avoiding diffusion over empty cells compared to the previous 16x16 dense method [S1, unofficial].
- **Strengths**: Aligns with the Voxy schema, uses sparse storage, and remains fully backward-compatible [S1, unofficial].
- **Limitations**: Restricted to a fixed 8x8 patch size and relies on specific LOD smoothing behavior [S1, unofficial].

## Background
This method was introduced in a pull request to the LODiffusion project to replace dense heightmap diffusion with a sparse octree representation, aligning with the Voxy schema [S1, unofficial].

## Sources
[S1] feat: sparse octree terrain representation aligned with Voxy schema, https://github.com/rhythmatician/LODiffusion/pull/17, fetched 2026-10-26 (unofficial)
