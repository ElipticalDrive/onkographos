# Terrain Generation via Noise

Also called: Perlin Noise Terrain Generation, Perlin Noise Heightmap Generation, Perlin Noise for Terrain

## Overview
Terrain Generation via Noise creates 3D voxel terrain by sampling 2D procedural noise functions (typically Perlin or Simplex) to generate a heightmap, then extruding vertical columns of voxels based on that height [S2, unofficial][S6, unofficial][S8, unofficial]. It differs from polygonal heightmaps by producing discrete voxel data suitable for voxel engines, and from pure 3D noise methods by decoupling surface topology (2D) from subsurface layering (1D vertical rules) [S2, unofficial][S9, unofficial]. This method is the standard approach for generating Minecraft-style terrain where a single height value per $(x, z)$ coordinate defines the surface [S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Chunk dimensions: $W \times H \times D$ (width, height, depth in voxels) [S8, unofficial][S15, unofficial].
*   World seed: Integer used to initialize the noise generator [S12, unofficial][S13, unofficial].
*   Noise parameters: Scale (frequency), Octaves, Persistence, Lacunarity [S9, unofficial][S12, unofficial].
*   Biome/Height thresholds: Arrays defining block types based on height [S12, unofficial][S14, unofficial].

**Outputs:**
*   3D Voxel Array: A grid of size $W \times H \times D$ where each cell contains a Block ID (e.g., Air, Stone, Dirt, Grass) [S6, unofficial][S11, unofficial].

### Data Structures

**Permutation Table:**
A static array of 512 integers. Indices 0–255 contain a random permutation of 0–255. Indices 256–511 repeat the first 256 entries to facilitate modulo arithmetic without branching [S16, unofficial].

**Vertex Struct (for rendering):**
*   `coords`: `vec3` (float[3])
*   `normal`: `vec3` (float[3])
*   `color`: `vec4` (float[4])
*   `shininess`: `float` (1)
*   Stride: `sizeof(Vertex)` [S12, unofficial].

**Terrain Type Struct:**
*   `color`: `vec3` (float[3])
*   `shininess`: `float`
*   `height`: `float` (threshold) [S12, unofficial].

### Algorithm Steps

1.  **Initialize Noise Generator:**
    Create a Perlin noise instance using the provided world seed. Initialize the permutation table [S12, unofficial][S13, unofficial][S16, unofficial].

2.  **Generate Heightmap:**
    For each column $(x, z)$ in the chunk footprint ($0 \le x < W, 0 \le z < D$):
    a.  Convert local chunk coordinates to world coordinates:
        $$x_{world} = x_{chunk} + x_{offset}$$
        $$z_{world} = z_{chunk} + z_{offset}$$
        [S8, unofficial][S11, unofficial].
    b.  Compute the base noise value using Fractional Brownian Motion (FBm). Initialize `total = 0`, `frequency = scale`, `amplitude = 1`, `maxAmplitude = 0` [S8, unofficial][S9, unofficial].
    c.  Loop for `i` from 0 to `octaves - 1`:
        i.  Sample noise: $n = \text{PerlinNoise}(x_{world} \cdot frequency, z_{world} \cdot frequency)$ [S9, unofficial].
        ii. Add to total: $total \leftarrow total + n \cdot amplitude$ [S9, unofficial].
        iii. Update amplitude: $amplitude \leftarrow amplitude \cdot persistence$ [S9, unofficial].
        iv. Update frequency: $frequency \leftarrow frequency \cdot lacunarity$ [S9, unofficial].
        v.  Update max amplitude: $maxAmplitude \leftarrow maxAmplitude + amplitude$ [S9, unofficial].
    d.  Normalize the accumulated noise to $[-1, 1]$ or $[0, 1]$. A common normalization is:
        $$n_{norm} = \frac{total}{maxAmplitude}$$
        [S9, unofficial].
    e.  Apply non-linear transformations if required (e.g., cubic falloff to steepen features):
        $$n_{final} = \text{sign}(n_{norm}) \cdot |n_{norm}|^3$$
        [S14, unofficial][S15, unofficial].
    f.  Scale to world height units:
        $$height = n_{final} \cdot \text{heightMultiplier}$$
        [S15, unofficial].
    g.  Clamp height to valid range $[0, H-1]$ [S17, unofficial].

3.  **Extrude Voxels:**
    For each column $(x, z)$:
    a.  Iterate $y$ from 0 to $H-1$.
    b.  Determine Block Type based on $y$ relative to $height$:
        i.  If $y > height$: Block = Air (ID 255) [S14, unofficial][S15, unofficial].
        ii. If $y == height$: Block = Surface Type (Grass/Snow) [S14, unofficial][S17, unofficial].
            *   Snow condition: If $height > \text{SnowThreshold} + \text{Variance}$, Block = Snow (ID 3), else Grass (ID 0) [S14, unofficial].
        iii. If $y < height$: Block = Subsurface (Dirt/Stone) [S14, unofficial][S17, unofficial].
            *   Dirt condition: If $y > height - \text{DirtDepth}$, Block = Dirt (ID 1) [S14, unofficial][S17, unofficial].
            *   Stone condition: Else, Block = Stone [S11, unofficial][S17, unofficial].
            *   Bedrock condition: If $y == 0$, Block = Bedrock [S11, unofficial].
    c.  Store Block ID in `VoxelMap[x][y][z]` [S11, unofficial].

4.  **Optional: Island Masking:**
    If generating islands, apply a radial falloff mask to the heightmap before extrusion:
    $$mask = \frac{1}{(\text{dist}(x, z, \text{center}))^{power} + \epsilon}$$
    [S4, unofficial]. Multiply height by mask.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class PerlinNoise:
    def __init__(self, seed):
        self.perm = self._generate_permutation(seed)

    def _generate_permutation(self, seed):
        p = list(range(256))
        state = seed
        for i in range(255, 0, -1):
            state = (state * 1103515245 + 12345) & 0x7fffffff
            j = state % (i + 1)
            p[i], p[j] = p[j], p[i]
        return p + p

    def noise2d(self, x, y):
        # Standard 2D Perlin noise implementation returning [-1, 1].
        # Not given in the sources.

    def octave2d(self, x, y, octaves, persistence, lacunarity):
        total = 0.0
        frequency = 1.0
        amplitude = 1.0
        max_amplitude = 0.0
        
        for _ in range(octaves):
            total += self.noise2d(x * frequency, y * frequency) * amplitude
            max_amplitude += amplitude
            amplitude *= persistence
            frequency *= lacunarity
            
        return total / max_amplitude

def pseudo_random_float(x, z):
    # Deterministic pseudo-random float in [0, 1) based on coordinates
    return math.fmod(math.sin(x * 12.9898 + z * 78.233) * 43758.5453, 1.0)

def generate_terrain_chunk(chunk_width, chunk_height, chunk_depth, 
                           chunk_origin_x, chunk_origin_z, 
                           seed, scale, octaves, persistence, lacunarity,
                           height_multiplier, snow_threshold, dirt_depth):
    
    noise_gen = PerlinNoise(seed)
    voxel_map = [[[0 for _ in range(chunk_depth)] for _ in range(chunk_height)] for _ in range(chunk_width)]
    
    for x in range(chunk_width):
        for z in range(chunk_depth):
            wx = chunk_origin_x + x
            wz = chunk_origin_z + z
            
            nx = wx * scale
            nz = wz * scale
            
            raw_noise = noise_gen.octave2d(nx, nz, octaves, persistence, lacunarity)
            
            # Apply cubic non-linearity to steepen terrain features
            if raw_noise > 0:
                noise_val = raw_noise ** 3
            else:
                noise_val = -((-raw_noise) ** 3)
                
            height = noise_val * height_multiplier
            height = max(0, min(chunk_height - 1, int(height)))
            
            for y in range(chunk_height):
                if y > height:
                    voxel_map[x][y][z] = 255  # Air
                elif y == height:
                    variance = pseudo_random_float(x, z) * 7
                    if height > snow_threshold + variance:
                        voxel_map[x][y][z] = 3    # Snow
                    else:
                        voxel_map[x][y][z] = 0    # Grass
                else:
                    if y == 0:
                        voxel_map[x][y][z] = 0    # Bedrock
                    elif y > height - dirt_depth:
                        voxel_map[x][y][z] = 1    # Dirt
                    else:
                        voxel_map[x][y][z] = 3    # Stone

    return voxel_map
```

### Parameters and Typical Values
*   **Scale:** 0.01 (controls spatial frequency) [S14, unofficial][S15, unofficial].
*   **Octaves:** 4 [S9, unofficial][S14, unofficial][S15, unofficial].
*   **Persistence:** 0.3 (amplitude decay) [S9, unofficial].
*   **Lacunarity:** 2.0 (frequency multiplier) [S8, unofficial].
*   **Height Multiplier:** 70 (scales noise to world units) [S14, unofficial][S15, unofficial].
*   **Snow Threshold:** 20 + variance [S14, unofficial][S15, unofficial].
*   **Dirt Depth:** 3 blocks [S11, unofficial][S17, unofficial].

### Edge Cases and Pitfalls
*   **Global Randomness:** Using a global `rand()` without seeding per-chunk causes identical random variance (e.g., snow lines) across all chunks [S15, unofficial]. Solution: Seed random number generator with chunk coordinates [G].
*   **Non-linear Amplification:** Applying `pow(noise, 3)` amplifies high values, potentially creating flat plateaus or sharp peaks depending on the noise distribution [S15, unofficial].
*   **Boundary Clamping:** Heights must be clamped to $[0, H-1]$ to prevent out-of-bounds array access [S17, unofficial].
*   **Single Height Constraint:** This method produces exactly one height per $(x, z)$, making overhangs and caves impossible without post-processing [S2, unofficial].

## Subtopics

### [Procedural Cave Height and Layer Generation](3202-procedural-cave-height-and-layer-generation.md)
Modifies voxel density to create a horizontal cave layer with variable height, stalactites, and Perlin noise displacement. It builds on Terrain Generation via Noise by applying a Z-axis dependent noise profile to carve a specific elevation band [G].

### [Terrain Chunk Voxel Generation](21600-terrain-chunk-voxel-generation.md)
Populates a 3D voxel chunk grid with `Solid` or `Air` blocks based on a 2D Perlin noise heightmap. It explicitly handles both surface terrain ($y \ge 0$) and subsurface layers ($y < 0$) within the same generation pass.

## Operating characteristics
*   **Time Complexity:** $O(W \cdot D \cdot H)$ for full voxel population, but often optimized to $O(W \cdot D)$ if only surface mesh is generated [S2, unofficial]. The noise generation itself is $O(W \cdot D \cdot \text{octaves})$ [S9, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Fast generation for small chunks. Rendering requires mesh extraction (e.g., Marching Cubes or face culling) which can be slow if not optimized [S2, unofficial].
*   **Strengths:** Deterministic (same seed = same terrain) [S16, unofficial], easy to implement [S2, unofficial], smooth terrain [S6, unofficial].
*   **Limitations:** Cannot generate overhangs or caves natively [S2, unofficial]. Resolution is tied to voxel size [S2, unofficial].
*   **When to Use:** Voxel-based games, Minecraft-like worlds, procedural landscapes where verticality is simple [S2, unofficial][S11, unofficial].
*   **When Not to Use:** Complex geological features, overhangs, caves [S2, unofficial].

## Background
The method originated with the development of voxel-based games, notably popularized by Minecraft's terrain generation, which overlays noise functions with predefined features [S2, unofficial]. It is a standard technique in procedural content generation for games, leveraging the pseudo-random property of Perlin noise to ensure consistent terrain across frames [S16, unofficial].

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
