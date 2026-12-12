# Terrain Generation via Noise

Also called: Perlin Noise Terrain Generation, Perlin Noise Heightmap Generation, Perlin Noise for Terrain

## Overview
Terrain Generation via Noise is a procedural method that creates 3D voxel terrain by sampling 2D noise functions to produce a heightmap, then extruding vertical columns of voxels based on those heights [S2, S3, S6, S8, S16, unofficial]. It solves the problem of generating continuous, natural-looking surface geometry for voxel worlds without manual placement [S6, unofficial]. Unlike polygonal heightmaps which are single-surface meshes, this method produces volumetric data suitable for voxel engines, allowing for subsurface layers and easy modification [S2, S3, unofficial]. It differs from [Diamond-Square Heightmap Generation](21582-diamond-square-heightmap-generation.md) by using gradient noise (Perlin/Simplex) for smoother, more organic features rather than deterministic fractal interpolation [S9, S16, unofficial].

## How it works
**Inputs:**
- `seed`: Integer seed for the noise generator, often derived from a random value or time [S12, S13, unofficial].
- `chunk_origin`: World coordinates $(x_{origin}, z_{origin})$ of the chunk's bottom-left corner [S8, S11, unofficial].
- `chunk_size`: Integer dimension $N$ of the square chunk ($N \times N$) [S9, S11, unofficial].
- `chunk_height`: Maximum vertical extent $H$ of the chunk [S9, S17, unofficial].
- `noise_params`: Configuration for the noise function (scale, octaves, persistence, lacunarity) [S9, S12, S14, unofficial].

**Outputs:**
- `voxel_map`: A 3D array of size $H \times N \times N$ containing density values or block types [S3, S8, S11, S17, unofficial].

**Data Structures:**
- **Permutation Table**: An array of 512 integers. Indices 0–255 contain a random permutation of 0–255; indices 256–511 repeat the first 256 entries to facilitate wrapping/tiling [S16, unofficial].
- **Noise State**: Includes current `octaves`, `persistence` (amplitude decay), `lacunarity` (frequency multiplier), and `scale` (input coordinate divisor) [S9, S12, unofficial].

**Steps:**

1. **Initialize Noise Generator**: Create a Perlin or Simplex noise instance using the provided `seed` [S12, S13, unofficial].

2. **Generate Heightmap**: For each column $(x, z)$ in the chunk ($0 \le x < N, 0 \le z < N$):
   a. Calculate world coordinates: $X = x_{origin} + x$, $Z = z_{origin} + z$ [S8, S11, unofficial].
   b. Sample base noise: $n = \text{Noise2D}(X \cdot \text{scale}, Z \cdot \text{scale})$ [S14, S15, unofficial].
   c. Apply fractal Brownian motion (FBm) if multiple octaves are used [S9, S12, unofficial]:
      $$ n = \sum_{i=0}^{octaves-1} \text{Noise2D}(X \cdot \text{scale} \cdot \text{lacunarity}^i, Z \cdot \text{scale} \cdot \text{lacunarity}^i) \cdot \text{persistence}^i $$
      Normalize the result to $[-1, 1]$ or $[0, 1]$ depending on implementation [S9, S17, unofficial].
   d. Apply non-linear shaping (optional): $n' = \text{sign}(n) \cdot |n|^{\text{power}}$ (commonly power 3) to steepen peaks and flatten valleys [S14, S15, unofficial].
   e. Scale to height: $h = \text{clamp}((n' \cdot \text{amplitude}) + \text{offset}, 0, H-1)$ [S8, S17, unofficial].

3. **Extrude Voxels**: For each column $(x, z)$ and height $h$:
   a. Iterate $y$ from $0$ to $H-1$ [S3, S8, S17, unofficial].
   b. Determine block type based on $y$ relative to $h$ [S11, S17, unofficial]:
      - If $y > h$: `Air` (or empty) [S14, S15, unofficial].
      - If $y == h$: `Grass` (or surface type) [S11, S17, unofficial].
      - If $h - \text{dirt\_depth} \le y < h$: `Dirt` [S11, S17, unofficial].
      - If $y < h - \text{dirt\_depth}$: `Stone` (or bedrock at $y=0$) [S11, S17, unofficial].

4. **Post-Processing (Optional)**:
   - Apply island masks or biome modifiers by multiplying height by a secondary noise function or distance-based falloff [S4, S12, unofficial].
   - Generate surface features (trees, caves) by iterating over the generated heightmap [S1, S11, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for block types
BLOCK_AIR = 0
BLOCK_GRASS = 1
BLOCK_DIRT = 2
BLOCK_STONE = 3

class PerlinNoise:
    """Standard 2D gradient noise implementation using a permutation table [G]."""
    def __init__(self, seed):
        self.perm = list(range(256)) + list(range(256))
        # Shuffle permutation table deterministically using seed
        import random
        random.seed(seed)
        random.shuffle(self.perm)
        
    def noise2d(self, x, y):
        # Standard 2D Perlin noise calculation
        # Returns value in [-1, 1]
        pass # Standard gradient noise implementation [G]

def generate_terrain_chunk(seed, chunk_origin_x, chunk_origin_z, chunk_size, chunk_height, scale, octaves, persistence, lacunarity, amplitude):
    """
    Generates a 3D voxel chunk using 2D Perlin noise.
    """
    noise_gen = PerlinNoise(seed)
    
    # Pre-calculate max amplitude for normalization
    max_amplitude = 0.0
    current_amp = 1.0
    for _ in range(octaves):
        max_amplitude += current_amp
        current_amp *= persistence

    # Initialize voxel map: [y][x][z]
    voxel_map = [[[BLOCK_AIR for _ in range(chunk_size)] for _ in range(chunk_size)] for _ in range(chunk_height)]

    for x in range(chunk_size):
        for z in range(chunk_size):
            # 1. Calculate world coordinates
            world_x = chunk_origin_x + x
            world_z = chunk_origin_z + z
            
            # 2. Generate height using FBm
            total_noise = 0.0
            current_amp = 1.0
            current_scale = scale
            
            for _ in range(octaves):
                # Sample 2D noise at scaled coordinates
                n = noise_gen.noise2d(world_x * current_scale, world_z * current_scale)
                total_noise += n * current_amp
                current_amp *= persistence
                current_scale *= lacunarity
            
            # Normalize to [-1, 1] then to [0, 1] range for height calculation
            normalized = (total_noise / max_amplitude + 1.0) * 0.5
            
            # Apply non-linearity (e.g., cubic) to steepen terrain
            height_val = pow(normalized, 3)
            
            # Scale to chunk height
            height = int(height_val * amplitude)
            
            # Clamp height to chunk bounds
            height = max(0, min(height, chunk_height - 1))
            
            # 3. Extrude voxels for this column
            for y in range(chunk_height):
                if y > height:
                    voxel_map[y][x][z] = BLOCK_AIR
                elif y == height:
                    voxel_map[y][x][z] = BLOCK_GRASS
                elif y > height - 3: # Dirt depth
                    voxel_map[y][x][z] = BLOCK_DIRT
                else:
                    voxel_map[y][x][z] = BLOCK_STONE

    return voxel_map
```

**Parameters & Typical Values:**
- `scale`: $0.01$ to $0.05$ (controls frequency) [S14, S15, S17, unofficial].
- `octaves`: $4$ to $8$ (controls detail) [S9, S14, S15, unofficial].
- `persistence`: $0.3$ to $0.5$ (amplitude decay) [S9, S16, unofficial].
- `lacunarity`: $2.0$ (frequency multiplier) [S8, S12, unofficial].
- `amplitude`: $10.0$ to $70.0$ (max height in blocks) [S14, S15, S17, unofficial].
- `power`: $3.0$ (non-linearity exponent) [S14, S15, unofficial].

**Edge Cases & Pitfalls:**
- **Global Randomness**: Using a global `rand()` without seeding per-chunk causes identical variance/features across chunks [S15, unofficial]. [G] Use a hash of chunk coordinates for local random seeds.
- **Flat Plateaus/Sharp Peaks**: High non-linearity (e.g., `pow(n, 3)`) can create flat plateaus if the noise distribution is not uniform, or sharp peaks if the noise has high variance [S15, unofficial].
- **Precision**: Floating-point precision errors in large world coordinates can cause noise artifacts. Use local chunk coordinates for noise sampling or double precision [S8, S11, unofficial].

## Subtopics

### [Procedural Cave Height and Layer Generation](3202-procedural-cave-height-and-layer-generation.md)
Modifies voxel density to create a horizontal cave layer with variable height, stalactites, and Perlin noise displacement. It builds on Terrain Generation via Noise by applying a Z-axis dependent noise profile to carve a specific elevation band [G].

### [Terrain Chunk Voxel Generation](21600-terrain-chunk-voxel-generation.md)
Populates a 3D voxel chunk grid with `Solid` or `Air` blocks based on a 2D Perlin noise heightmap. It explicitly handles both surface terrain ($y \ge 0$) and subsurface layers ($y < 0$) within the same generation pass.

## Operating characteristics
- **Time Complexity**: $O(N^2 \cdot H)$ for dense generation, as each column is processed independently [S3, S8, unofficial].
- **Memory Complexity**: $O(N^2 \cdot H)$ for dense voxel storage [S3, S8, unofficial].
- **Performance**: Generation is CPU-bound and fast for typical chunk sizes (e.g., $16^3$ to $64^3$). Rendering requires mesh generation (e.g., marching cubes, face culling) which is more expensive than simple voxel storage [S2, S11, unofficial].
- **Strengths**: Simple to implement [S16, unofficial]; produces smooth, natural-looking terrain [S6, unofficial]; easy to modify uncompressed data [S2, unofficial].
- **Limitations**: Cannot generate overhangs or caves natively (single heightmap per x,z) [S2, unofficial]; requires post-processing for complex features [S1, S11, unofficial].
- **When to Use**: Ideal for open-world voxel games where terrain is primarily surface-based and subsurface is uniform [S2, S11, unofficial].
- **When Not to Use**: When complex cave systems, overhangs, or non-heightmap-based features are required natively [S2, unofficial].

## Background
Originating from Ken Perlin's work on gradient noise [S16, unofficial], this method became standard in voxel games like Minecraft, where noise functions are overlaid with predefined features [S2, S16, unofficial]. It is widely used in procedural generation for games and simulations due to its balance of simplicity and natural appearance [S2, S12, unofficial].

## Sources
[S1] Ray-Marched Voxel Simulation, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S2] Heightmap, Voxel, Polygon (geometry) terrains, https://gamedev.stackexchange.com/questions/15573/heightmap-voxel-polygon-geometry-terrains, fetched 2026-10-26 (unofficial)
[S3] millerc3/Marching-Cubes, https://github.com/millerc3/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S4] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S5] how to make 3d terrain using voxels and perlin noise, https://stackoverflow.com/questions/24705511/how-to-make-3d-terrain-using-voxels-and-perlin-noise, fetched 2026-10-27 (unofficial)
[S6] How are voxel terrain engines made?, https://gamedev.stackexchange.com/questions/16563/how-are-voxel-terrain-engines-made, fetched 2026-10-27 (unofficial)
[S7] tonadr1022/vulkan_voxels, https://github.com/tonadr1022/vulkan_voxels, fetched 2026-10-27 (unofficial)
[S8] scarlyle0/voxel-compare, https://github.com/scarlyle0/voxel-compare, fetched 2026-10-27 (unofficial)
[S9] Rydgel/Vokuselu, https://github.com/Rydgel/Vokuselu, fetched 2026-10-27 (unofficial)
[S10] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S11] philip2012/voxel-forge, https://github.com/philip2012/voxel-forge, fetched 2026-10-27 (unofficial)
[S12] vittoboa/procedural-terrain-generation, https://github.com/vittoboa/procedural-terrain-generation, fetched 2026-10-27 (unofficial)
[S13] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
[S14] Creating a Voxel Engine with OpenGL | Walker McGilvary, https://theslabby.github.io/2023/12/24/start-voxelengine.html, fetched 2026-10-28 (unofficial)
[S15] GitHub Repo for VoxelEngine, https://github.com/TheSlabby/VoxelEngine, fetched 2026-10-29 (unofficial)
[S16] Voxel-Based Procedural Terrain Generation | PDF | Voxel | Rendering ..., https://www.scribd.com/document/840779393/Procedural-Terrain-Generation-Using-Voxels, fetched 2026-10-29 (unofficial)
[S17] GitHub - ernerdgn/voxel-engine: A voxel engine written from scratch in ..., https://github.com/ernerdgn/voxel-engine, fetched 2026-10-29 (unofficial)
