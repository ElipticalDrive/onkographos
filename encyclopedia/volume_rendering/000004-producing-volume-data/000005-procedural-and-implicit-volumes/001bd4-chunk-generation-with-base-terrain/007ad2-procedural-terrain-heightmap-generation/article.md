# Procedural Terrain Heightmap Generation

Also called: FBM Heightmap Chunk Generation, Heightmap-based Terrain Generation, Procedural World Generation

## Overview
Procedural Terrain Heightmap Generation creates 3D voxel terrain by sampling 2D procedural noise functions to generate a heightmap, then extruding vertical columns of voxels based on that height [S2, unofficial][S6, unofficial]. It differs from polygonal heightmaps by producing discrete voxel data suitable for voxel engines, and from pure 3D noise methods by decoupling surface topology (2D) from subsurface layering (1D vertical rules) [S2, unofficial]. This method is the standard approach for generating Minecraft-style terrain where a single height value per $(x, z)$ coordinate defines the surface [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Chunk coordinates $(cx, cz)$, chunk dimensions $(CX, CZ, CY)$, noise generator state (seed, frequency, type), and world offset [S3, unofficial]. Biome/shape parameters (base frequency, scale, plateau thresholds) are used for advanced height calculations [G].
*   **Outputs:** A 3D voxel array `block_data` of size $[CX][CY][CZ]$ (e.g., $16 \times 64 \times 16$) containing block IDs, where index 0 represents air [S3, unofficial].

**Data Structures:**
*   `block_data`: A 3D array of integers. Layout is typically `[x][y][z]` or `[z][y][x]` depending on memory layout preferences, but logically indexed by chunk-local coordinates [G]. Size is defined by `chunk_maxsize_x`, `chunk_maxsize_y`, `chunk_maxsize_z` (e.g., 16, 64, 16) [S3, unofficial]. Index 0 represents air [S3, unofficial].

**Numbered Steps:**

1.  **Initialize Data:** Create `block_data` of size $[CX][CY][CZ]$ and fill with 0 (air) [S3, unofficial].
2.  **Iterate Grid:** Loop $x$ from 0 to $CX-1$ and $z$ from 0 to $CZ-1$ [S2, unofficial][S3, unofficial].
3.  **Calculate World Coordinates:** Compute world position $(wx, wz)$ using chunk offset and local coordinates:
    $$ wx = cx \cdot CX + x $$
    $$ wz = cz \cdot CZ + z $$
    [S2, unofficial][S3, unofficial]
4.  **Sample Noise:** Evaluate 2D noise function $N(wx, wz)$ [S3, unofficial]. Common types include OpenSimplex2 or Perlin [S3, unofficial].
5.  **Compute Height:** Transform noise output to a block height $h$ [S2, unofficial][S3, unofficial].
    *   *Simple FBM:* $h = \lfloor \text{fbm}(wx/s, wz/s) \cdot \text{scale} \rfloor + \text{offset}$ [S2, unofficial].
    *   *Layered Plateau:* Use base noise, continent noise, and variation noise to calculate a plateau mask and height, blending with base terrain using `SmoothMax` [S1, unofficial].
        *   Base value: $baseVal = \frac{noiseBase(x \cdot baseFreq, z \cdot baseFreq) + 1.0}{2.0} \cdot baseScale$ [S1, unofficial].
        *   Plateau mask: $mask = inner^{1.0/sharpness}$ where $inner = \frac{n - threshold}{1.0 - threshold}$ [S1, unofficial].
        *   SmoothMax blend: $h = \text{clamp}(0.5 + 0.5 \frac{a - b}{k}, 0, 1)$; Result: $\text{lerp}(b, a, h) + k \cdot h \cdot (1 - h)$ [S1, unofficial].
6.  **Fill Voxels:** Loop $y$ from 0 to $CY-1$ for each $(x, z)$:
    *   If $y < h$: Set solid block.
        *   If $y == h$: Set surface block (e.g., Grass) [S2, unofficial]. Surface type may depend on slope: if slope > 4.0, Rock; if slope > 1.5, Dirt; else Grass [S1, unofficial].
        *   If $y > h - 4$ (and $y < h$): Set Dirt [S2, unofficial].
        *   Else: Set Stone [S2, unofficial].
    *   If $y > h$:
        *   If $y \le SeaLevel$: Set Water [S1, unofficial].
        *   Else: Set Air [S1, unofficial].
    *   *Special Case:* If $y == MIN\_Y$ (bottom of chunk), set Bedrock [S1, unofficial].
7.  **Finalize:** Update chunk state to ready [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_chunk(cx, cz, chunk_size_x, chunk_size_y, chunk_size_z, noise_state, sea_level=70):
    # 1. Initialize block data with air (0)
    block_data = [[[0 for z in range(chunk_size_z)] for y in range(chunk_size_y)] for x in range(chunk_size_x)]
    
    # 2. Iterate over chunk grid
    for x in range(chunk_size_x):
        for z in range(chunk_size_z):
            # 3. Calculate world coordinates
            wx = cx * chunk_size_x + x
            wz = cz * chunk_size_z + z
            
            # 4. Sample noise
            noise_val = noise_state.get_noise_2d(wx / 80.0, wz / 80.0)
            
            # 5. Transform to height
            h = int(math.floor(noise_val * 60)) + 60
            
            # 6. Fill voxels
            for y in range(chunk_size_y):
                if y <= h:
                    if y == h:
                        block_data[x][y][z] = 1  # Grass
                    elif y > h - 4:
                        block_data[x][y][z] = 2  # Dirt
                    else:
                        block_data[x][y][z] = 3  # Stone
                elif y <= sea_level:
                    block_data[x][y][z] = 4  # Water
                # else remains 0 (Air)
    return block_data
```

**Parameters:**
*   `chunk_maxsize_x`, `chunk_maxsize_y`, `chunk_maxsize_z`: Chunk dimensions. Typical values: 16, 64, 16 [S3, unofficial].
*   `noise.frequency`: Controls terrain roughness/scale. Typical value: 0.025f [S3, unofficial].
*   `noise.noise_type`: Algorithm used. Typical value: OpenSimplex2 [S3, unofficial].
*   `SeaLevel`: Height at which water begins. Typical value: 70 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Continuity:** Noise must be sampled at world coordinates, not chunk-local coordinates, to ensure seamless transitions between adjacent chunks [S2, unofficial][S3, unofficial].
*   **Precision:** Integer casting of height must be consistent to determine exact block boundaries [S2, unofficial][S3, unofficial].
*   **Empty Chunks:** If the entire chunk is above the renderable height or below the minimum height, it may be skipped or culled [G].

## Subtopics

### [Terrain Generation via Noise](2412-terrain-generation-via-noise.md)
Terrain Generation via Noise creates 3D voxel terrain by sampling 2D procedural noise functions (typically Perlin or Simplex) to generate a heightmap, then extruding vertical columns of voxels based on that height. It differs from polygonal heightmaps by producing discrete voxel data suitable for voxel engines, and from pure 3D noise methods by decoupling surface topology (2D) from subsurface layering (1D vertical rules). This method is the standard approach for generating Minecraft-style terrain where a single height value per $(x, z)$ coordinate defines the surface.

### [Procedural Terrain Feature Generation](2572-procedural-terrain-feature-generation.md)
Procedural Terrain Feature Generation is a method for creating specific volumetric structures, primarily cliffs and overhangs, by approximating their topology as a bicubic Bézier surface combined with a parabolic plateau function. It produces local delta values (additive blending) applied directly to volumetric data, allowing for nondestructive editing where parameters can be adjusted and transformations applied before surface extraction. It differs from general noise-based terrain generation by focusing on explicit geometric primitives for sharp features rather than stochastic displacement.

### [Smooth Terrain Grid](5026-smooth-terrain-grid.md)
Smooth Terrain Grid is a smoothing technique for voxel terrain that replaces flat voxel faces with interpolated planes by computing corner heights from neighboring voxel values. It generates a terrain grid with smoothed heights using interpolation between random sample points.

### [Heightmap generation via circular displacements](5186-heightmap-generation-via-circular-displacements.md)
This method generates a procedural terrain heightmap by iteratively applying overlapping circular displacement functions to a flat vertex grid. It constructs height by accumulating discrete, localized perturbations defined by random centers, radii, and signs.

### [Terrain Skinning via Perturbation Function](13510-terrain-skinning-via-perturbation-function.md)
Terrain Skinning via Perturbation Function represents complex terrain as a simple base surface (e.g., a plane) perturbed by a scalar altitude map, eliminating the need for polygonal triangulation. Unlike voxel-based methods that require mesh extraction (e.g., Marching Cubes) or traditional heightmap rendering that suffers from LOD cracking and high depth complexity, this method uses recursive voxel subdivision and direct sampling of the altitude map to modulate the base surface equation, resulting in low depth complexity and seamless rendering.

### [Heightmap Combination & Seamless Terrain Generation](15472-heightmap-combination-seamless-terrain-generation.md)
This method generates macroscopic terrain by stitching together multiple pre-existing heightmaps into a single seamless composite, using simplex noise to guide the selection and blending of regions. It differs from pure procedural noise generation by leveraging real-world or high-fidelity source data, optimizing memory bandwidth by packing multiple heightmaps into a single RGB/RGBA texture for simultaneous retrieval.

### [Far-Terrain Grid Generation](15837-far-terrain-grid-generation.md)
Far-Terrain Grid Generation produces a coarse, linear-space RGBA vertex grid and height lattice for rendering distant terrain features using analytic heightfield sampling. It differs from sibling methods like [Terrain Generation via Noise](2412-terrain-generation-via-noise.md) by explicitly calculating local slope to drive surface color selection and hill shading, and by providing a dedicated map image generation path that includes underwater depth fading and contour banding.

### [Heightmap-based Chunk Processing](18783-heightmap-based-chunk-processing.md)
Heightmap-based Chunk Processing is a family of techniques for generating procedural terrain by decoupling the 2D heightmap generation from the 3D volumetric or mesh representation [G]. It solves the problem of efficiently populating large-scale voxel or mesh terrains by processing data in fixed-size spatial units (chunks) rather than the entire world at once [G]. It differs from sibling methods by integrating culling, LOD management, and chunk lifecycle logic directly into the generation pipeline, ensuring that computational resources are only spent on visible, non-empty, or necessary terrain segments [G].

### [Procedural Island Generation](21427-procedural-island-generation.md)
An algorithm to generate island heightmaps using flares, noise, erosion simulation, and slope-based coloring. It ensures the generated terrain is surrounded by water by applying a radial distance-based multiplier, then enhances natural features through noise multiplication and power-law exaggeration.

### [Diamond-Square Heightmap Generation](21582-diamond-square-heightmap-generation.md)
Diamond-Square Heightmap Generation is a procedural terrain generation algorithm that recursively subdivides a grid, calculating new vertex heights based on the average of surrounding vertices plus a random offset. It creates a heightmap by iteratively subdividing a grid and displacing the center of diamond and square shapes with an average of surrounding points plus a random offset. It differs from noise-based alternatives by relying on explicit geometric subdivision and controlled displacement rather than continuous function evaluation [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md).

### [Heightmap Terrain](22654-heightmap-terrain.md)
Heightmap terrain is a storage and rendering method where landscape geometry is defined by a single height value for every $(x, y)$ coordinate, typically stored in a 2D texture. It decouples data storage from mesh generation, which is performed dynamically each frame via geometry shaders or hardware tessellation. Compared to voxel terrain, heightmaps are much faster to store and render for collision detection, though they cannot represent overhangs or caves.

### Terrain Generation via Image Sampling
A method to dictate voxel Y-axis height and vertex colors by extracting raw pixel arrays from 2D .png files (grayscale heightmap and RGB colormap) using `getImageData()` [S4, unofficial]. It loads heightmap.png and colormap.png, extracts pixel data, and iterates over the grid to calculate world positions and scales based on pixel intensity [S4, unofficial]. If local image sampling fails due to CORS restrictions, the engine falls back to a mathematical terrain generation using `Math.sin` and `Math.cos` [S4, unofficial].

### Cliffs Layer
A terrain layer that creates escarpments by stepping into terraces of a specific height, joined by cliffs over the last portion of each step [S5, unofficial]. Implementation uses integer terracing in 32 bits, identical on CPU and GPU [S5, unofficial]. A boundary pitfall is that a terrace moves a height by less than a step and is not Lipschitz, so each level's margin grows by two steps to contain it [S5, unofficial].

### Biome Height Shapers
Biome-specific height generation functions using 2D noise or sine/cosine waves to create distinct terrain profiles for different biomes [S6, unofficial]. Plains height: $h = (1 \cdot N_1(x,y) + 0.25 \cdot N_2(x,y)) \cdot 8 + 15$, where $N_1$ is noise at scale 0.005 and $N_2$ at scale 0.02 [S6, unofficial]. Mountain height (ridged noise): $n1 = 1 - |2N_1 - 1|$, $n2 = 1 - |2N_2 - 1|$, $h = (n1^2 + 0.5 \cdot n2^2) \cdot 35 + 15$, where $N_1$ is noise at scale 0.008 and $N_2$ at scale 0.02 [S6, unofficial]. Desert height (dunes): $h = |\sin(x \cdot 0.02 + N_1(x,y) \cdot 2) \cdot \cos(z \cdot 0.02)| \cdot 10 + 14$, where $N_1$ is noise at scale 0.01 [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(CX \cdot CZ \cdot CY)$ per chunk, as every voxel in the chunk volume is potentially visited and set [S2, unofficial][S3, unofficial].
*   **Memory Complexity:** Block data array size is $16 \times 64 \times 16$ integers [S3, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Larger chunks increase memory usage and generation time proportionally [G].
*   **Strengths:** Simple to implement; decouples surface shape from subsurface structure; efficient for flat or gently rolling terrain; standard for voxel games [S2, unofficial].
*   **Limitations:** Cannot generate overhangs or caves (vertical columns only); noise artifacts at chunk boundaries if not sampled in world space [S1, unofficial][S2, unofficial].
*   **When to use:** Standard voxel terrain where overhangs are not required [G].
*   **When not to use:** When complex subsurface structures (caves, tunnels) are needed; use [Procedural Cave Generation](2579-procedural-cave-generation.md) or [Volumetric Terrain Generation via Layered Limits](13346-volumetric-terrain-generation-via-layered-limits.md) instead [G].

## Background
Procedural Terrain Heightmap Generation is a foundational technique in voxel game development, popularized by games like Minecraft [G]. It relies on 2D noise functions (Perlin, Simplex, OpenSimplex) to create heightmaps, which are then extruded into 3D voxel grids [S2, unofficial][S3, unofficial]. The method has been adapted in various engines and frameworks, including Godot (using GDScript/C#) and WebGL (using JavaScript) [S1, unofficial][S2, unofficial][S4, unofficial].

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
[S2] Build a 3D Voxel Engine in WebGL | Tutorials, https://www.mysimulator.uk/content/tutorials/voxel-engine.html, fetched 2026-10-27 (unofficial)
[S3] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S4] evjapont-hash/CubeWorld-Canyon, https://github.com/evjapont-hash/CubeWorld-Canyon, fetched 2026-10-26 (unofficial)
[S5] Voxel planet: chunk trees, a fully destructible planet, and the lighting to show it, https://github.com/Far-Beyond-Pulsar/Helio/pull/327, fetched 2026-10-28 (unofficial)
[S6] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
