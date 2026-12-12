# Procedural Terrain Heightmap Generation

Also called: FBM Heightmap Chunk Generation, Procedural World Generation

## Overview
Procedural Terrain Heightmap Generation creates 3D voxel terrain by sampling 2D noise functions to determine column heights, then filling solid blocks from a base level up to the computed height for each $(x,z)$ position within a chunk [S2, unofficial]. Unlike polygonal heightmaps which are single-surface meshes, this method produces volumetric data suitable for voxel engines, allowing for subsurface layers and easy modification [S2, unofficial].

## How it works
**Inputs:**
- Chunk coordinates $(cx, cz)$ defining the spatial origin [S1, unofficial].
- Chunk dimensions: width $W$, depth $D$, and height $H$ (typically $16 \times 64 \times 16$ blocks) [S2, unofficial].
- Noise generator state (seed, frequency, type) [S2, unofficial].

**Outputs:**
- A 3D array `block_data[W][H][D]` where each integer index represents a voxel type (e.g., 0=air, 1=grass, 2=dirt, 3=stone, 4=water) [S1, S2, unofficial].

**Data Structures:**
- `block_data`: A 3D array of integers. Layout is `[width][height][depth]`. Index 0 represents air, index 1 represents solid terrain block [S2, unofficial].

**Parameters:**
- `noise.frequency`: Controls terrain roughness/scale. Typical value: $0.025$ [S2, unofficial].
- `noise.noise_type`: Algorithm used. Typical value: `OPENSIMPLEX2` [S2, unofficial].
- Scaling factor: World coordinates are divided by $80$ before noise sampling [S1, unofficial].
- Height formula: $h = \lfloor \text{fbm}(wx/80, wz/80) \cdot 60 \rfloor + 60$ [S1, unofficial].

**Steps:**
1. Initialize `block_data` with air (0) [S2, unofficial].
2. For each column $(x, z)$ in the chunk ($0 \le x < W, 0 \le z < D$):
   a. Calculate world coordinates: $wx = cx \cdot W + x$, $wz = cz \cdot D + z$ [S1, unofficial].
   b. Compute height: $h = \lfloor \text{fbm}(wx/80, wz/80) \cdot 60 \rfloor + 60$ [S1, unofficial].
   c. For $y$ from $0$ to $h$:
      - If $y == h$, set `block_data[x][y][z] = 1` (grass) [S1, unofficial].
      - Else if $y > h - 4$, set `block_data[x][y][z] = 2` (dirt) [S1, unofficial].
      - Else, set `block_data[x][y][z] = 3` (stone) [S1, unofficial].
   d. For $y$ from $h + 1$ to $70$, set `block_data[x][y][z] = 4` (water) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fnl_get_noise_2d(state, x, y):
    """Returns a noise value in [-1, 1] using the given state."""
    return state.sample_2d(x, y)

def generate_chunk(cx, cz, chunk_width, chunk_depth, chunk_height, noise_state, scale=80, height_scale=60, height_offset=60, water_level=70):
    block_data = [[[0 for _ in range(chunk_depth)] for _ in range(chunk_height)] for _ in range(chunk_width)]
    for x in range(chunk_width):
        for z in range(chunk_depth):
            wx = cx * chunk_width + x
            wz = cz * chunk_depth + z
            noise_val = fnl_get_noise_2d(noise_state, wx / scale, wz / scale)
            h = math.floor(noise_val * height_scale) + height_offset
            for y in range(chunk_height):
                if y <= h:
                    if y == h:
                        block_data[x][y][z] = 1  # grass
                    elif y > h - 4:
                        block_data[x][y][z] = 2  # dirt
                    else:
                        block_data[x][y][z] = 3  # stone
                elif y <= water_level:
                    block_data[x][y][z] = 4  # water
                else:
                    block_data[x][y][z] = 0  # air
    return block_data
```

## Subtopics

### [Terrain Generation via Noise](2412-terrain-generation-via-noise.md)
Terrain Generation via Noise is a procedural method that creates 3D voxel terrain by sampling 2D noise functions to produce a heightmap, then extruding vertical columns of voxels based on those heights. It solves the problem of generating continuous, natural-looking surface geometry for voxel worlds without manual placement [G]. Unlike polygonal heightmaps which are single-surface meshes, this method produces volumetric data suitable for voxel engines, allowing for subsurface layers and easy modification. It differs from [Diamond-Square Heightmap Generation](21582-diamond-square-heightmap-generation.md) by using gradient noise (Perlin/Simplex) for smoother, more organic features rather than deterministic fractal interpolation [G].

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
A method to dictate voxel Y-axis height and vertex colors by extracting raw pixel arrays from 2D .png files (grayscale heightmap and RGB colormap) using `getImageData()` [S3, unofficial].
**Steps:**
1. Load `heightmap.png` and `colormap.png` images [S3, unofficial].
2. Extract pixel data using `ctx.getImageData(0, 0, gridSize, gridSize).data` [S3, unofficial].
3. Iterate $x$ from $0$ to $gridSize-1$ and $z$ from $0$ to $gridSize-1$ [S3, unofficial].
4. Calculate world position: $posX = (x \cdot spacing) - offset$, $posZ = (z \cdot spacing) - offset$, where $offset = (gridSize \cdot spacing) / 2$ [S3, unofficial].
5. Calculate pixel index: $pixelIndex = (z \cdot gridSize + x) \cdot 4$ [S3, unofficial].
6. Calculate Y scale from heightmap: $yScale = 1 + (heightData[pixelIndex] / 255.0) \cdot 100$ [S3, unofficial].
7. Calculate color from colormap: $r = colorData[pixelIndex] / 255.0$, $g = colorData[pixelIndex + 1] / 255.0$, $b = colorData[pixelIndex + 2] / 255.0$ [S3, unofficial].
8. Store instance data: `instancePositions[i3] = posX`, `instancePositions[i3+1] = yScale - 1`, `instancePositions[i3+2] = posZ`; `instanceScales[i1] = yScale`; `instanceColors[i3] = r`, `instanceColors[i3+1] = g`, `instanceColors[i3+2] = b` [S3, unofficial].
**Pitfall:** If local image sampling fails due to CORS restrictions, the engine falls back to a mathematical terrain generation using `Math.sin` and `Math.cos` [S3, unofficial].

### Cliffs Layer
A terrain layer that creates escarpments by stepping into terraces of a specific height, joined by cliffs over the last portion of each step [S4, unofficial].
**Steps:**
1. Implementation uses integer terracing in 32 bits, identical on CPU (`landform::terrace`) and GPU (`landform_terrace`) [S4, unofficial].
2. The riser share rides in the stack layer's kind bits [S4, unofficial].
**Pitfall:** A terrace moves a height by less than a step and is not Lipschitz, so each level's margin grows by two steps to contain it [S4, unofficial].

### Biome Height Shapers
Biome-specific height generation functions using 2D noise or sine/cosine waves to create distinct terrain profiles for different biomes [S5, unofficial].
**Formulas:**
- Plains height: $h = (1 \cdot N_1(x,y) + 0.25 \cdot N_2(x,y)) \cdot 8 + 15$, where $N_1$ is noise at scale $0.005$ and $N_2$ at scale $0.02$ [S5, unofficial].
- Mountain height (ridged noise): $n1 = 1 - |2N_1 - 1|$, $n2 = 1 - |2N_2 - 1|$, $h = (n1^2 + 0.5 \cdot n2^2) \cdot 35 + 15$, where $N_1$ is noise at scale $0.008$ and $N_2$ at scale $0.02$ [S5, unofficial].
- Desert height (dunes): $h = |\sin(x \cdot 0.02 + N_1(x,y) \cdot 2) \cdot \cos(z \cdot 0.02)| \cdot 10 + 14$, where $N_1$ is noise at scale $0.01$ [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(W \cdot D \cdot H)$ per chunk, where $W, D, H$ are chunk dimensions [G].
- **Memory Complexity:** $O(W \cdot D \cdot H)$ for the voxel array [S2, unofficial].
- **Performance:** Efficient for generating large, continuous terrains. Chunk-based processing allows for streaming and LOD management [S1, unofficial].
- **Strengths:** Supports subsurface layers [S2, unofficial].
- **Limitations:** Cannot easily create overhangs or caves without additional logic (e.g., [Procedural Cave Generation](2579-procedural-cave-generation.md)) [S1, unofficial].

## Background
Originated in early voxel games and sandbox environments as a method to generate infinite worlds [S1, S2, unofficial]. Developed alongside noise functions like Perlin and Simplex noise for procedural content generation [S2, unofficial]. Widely used in voxel engines for terrain generation [S1, S2, unofficial].

## Sources
[S1] Build a 3D Voxel Engine in WebGL | Tutorials, https://www.mysimulator.uk/content/tutorials/voxel-engine.html, fetched 2026-10-27 (unofficial)
[S2] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S3] evjapont-hash/CubeWorld-Canyon, https://github.com/evjapont-hash/CubeWorld-Canyon, fetched 2026-10-26 (unofficial)
[S4] Voxel planet: chunk trees, a fully destructible planet, and the lighting to show it, https://github.com/Far-Beyond-Pulsar/Helio/pull/327, fetched 2026-10-28 (unofficial)
[S5] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
