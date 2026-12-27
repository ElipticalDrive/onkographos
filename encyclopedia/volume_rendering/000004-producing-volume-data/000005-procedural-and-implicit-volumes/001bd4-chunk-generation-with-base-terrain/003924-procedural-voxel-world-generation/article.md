# Procedural Voxel World Generation

Also called: Voxel ID Assignment with Caves and Biomes, Voxel Random Walk Generation, Voxel Type Assignment Logic, Voxel World Shader

## Overview
Procedural Voxel World Generation determines the material type of every voxel in a 3D grid by evaluating a deterministic function per coordinate, typically implemented as a shader or callback [S1, S3, unofficial]. It solves the problem of generating complex, multi-layered terrain with features like caves, trees, and clouds without storing explicit geometry data [S1, S3, unofficial]. It differs from sibling methods like [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md) by computing block types per voxel rather than relying on a single 2D elevation map, and from [Procedural Cave Generation](2579-procedural-cave-generation.md) by integrating cave noise directly into the per-voxel block type evaluation rather than using a separate random-walk or octree traversal [S1, S4, unofficial].

## How it works
**Inputs and Outputs:**
The primary input is a 3D integer coordinate $(x, y, z)$ representing the voxel cell in game units [S3, unofficial]. The output is an integer block ID mapping to a material type [S1, unofficial]. Configuration parameters include `QUALITY` (integer), `CLOUD_HEIGHT`, and boolean flags for features like `ENABLE_TREES`, `ENABLE_CAVES`, `BLOCK_LIGHT`, and `ENDLESS_LOWER_HEIGHT` [S1, unofficial].

**Data Structures:**
Block IDs are mapped as follows: 1=grass, 2=dirt, 3=stone, 4=wood, 5=leaves, 6=BLOCK_EMISSIVE, 7=BLOCK_CLOUD [S1, unofficial]. Air is represented by 0 [S3, unofficial].

**Pseudocode:**
The following Python-like pseudocode implements the logic described in [S1, unofficial]. It defines all required helpers to be self-contained.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec2(x, y): return (x, y)
def vec3(x, y, z): return (x, y, z)
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def fract(x): return x - math.floor(x)
def floor(x): return math.floor(x)
def abs(x): return x if x >= 0 else -x

def hash12(p):
    return fract(math.sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123)

def hash13(p):
    return fract(math.sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123)

def fbm3(p):
    # Standard 3-octave fractal Brownian motion [G]
    return (hash13(p) + hash13(p * 2.0) + hash13(p * 4.0)) / 3.0

def procedural_terrain_height(fx, fz, quality):
    s = 0.045 if quality == 1 else (0.055 if quality == 2 else 0.06)
    h = fbm3(vec3(fx * s, 0.0, fz * s))
    vertical_scale = 10.0 if quality == 1 else (11.0 if quality == 2 else 12.0)
    base = 3.5 if quality == 1 else 4.0
    return h * vertical_scale + base

def has_tree_at_column(cx, cz, quality):
    r = hash12(vec2(float(cx) * 0.374, float(cz) * 0.912))
    if quality == 1: return r > 0.995
    elif quality == 2: return r > 0.985
    else: return r > 0.97

def get_block_type(cell_x, cell_y, cell_z, quality, cloud_height, enable_trees, enable_caves, block_light, endless_lower_height):
    # 1. Lower Boundary Check
    if not endless_lower_height and cell_y <= -50:
        return 3  # Stone

    # 2. Quality 0: Stochastic Sparse Generation
    if quality == 0:
        r = hash13(vec3(cell_x * 0.12, cell_y * 0.08, cell_z * 0.15))
        density = 0.30 + 0.360 * r + 0.15
        threshold = 0.8069 if cell_y >= 15 else 0.6
        if density > threshold:
            if r > 0.999: return 6  # BLOCK_EMISSIVE
            pick = hash12(vec2(cell_x * 0.19, cell_z * 0.23))
            if pick < 0.33: return 1  # Grass
            elif pick < 0.4: return 4  # Wood
            elif pick < 0.66: return 2  # Dirt
            else: return 3  # Stone
        if cell_y >= 15: return 0
        return 0

    # 3. Quality > 0: Structured Terrain
    else:
        # Cloud Layer
        if cell_y == cloud_height:
            ch = hash12(vec2(floor(cell_x * 0.21), floor(cell_z * 0.13)) * 2.0)
            if ch > 0.74: return 7  # BLOCK_CLOUD
            return 0
        if cell_y >= 19: return 0

        # Terrain Height Calculation
        terrain_h_f = procedural_terrain_height(float(cell_x), float(cell_z), quality)
        terrain_h = floor(terrain_h_f)

        # Cave Generation
        is_cave = False
        if enable_caves:
            cave_noise = 2.0 * fbm3(vec3(cell_x * 0.10, cell_y * 0.10, cell_z * 0.10))
            cave_thresh = 0.68 if quality == 2 else 0.66
            if cave_noise > cave_thresh: is_cave = True

        # Emissive Block Logic (Lighting)
        if block_light:
            rr = hash13(vec3(cell_x * 0.23, cell_y * 0.17, cell_z * 0.19))
            if is_cave:
                cave_light_thresh = 0.9975 if quality == 1 else (0.9965 if quality == 2 else 0.995)
                if rr > cave_light_thresh: return 6  # BLOCK_EMISSIVE
            if cell_y == terrain_h:
                surf_light_thresh = 0.9995 if quality == 1 else (0.999 if quality == 2 else 0.998)
                if rr > surf_light_thresh: return 6  # BLOCK_EMISSIVE

        # Terrain Layering (Grass, Dirt, Stone)
        if cell_y <= terrain_h and not is_cave:
            if cell_y == terrain_h: return 1  # Grass
            elif cell_y >= terrain_h - 3: return 2  # Dirt
            else: return 3  # Stone

        # Tree Generation
        if enable_trees and has_tree_at_column(cell_x, cell_z, quality):
            trunk_h = 3 + floor(hash12(vec2(cell_x * 0.11, cell_z * 0.08)) * 3.0)
            base_y = terrain_h + 1
            top_y = base_y + trunk_h
            if base_y <= cell_y < top_y: return 4  # Wood

        # Leaf Placement
        search_max = 1 if quality == 1 else 3
        max_offset = 1 if quality == 1 else (2 if quality == 2 else 3)
        for ox in range(-search_max, search_max + 1):
            for oz in range(-search_max, search_max + 1):
                if abs(ox) > max_offset or abs(oz) > max_offset: continue
                if has_tree_at_column(cell_x + ox, cell_z + oz, quality):
                    n_trunk_h = 3 + floor(hash12(vec2((cell_x + ox) * 0.11, (cell_z + oz) * 0.08)) * 3.0)
                    n_terrain_h = floor(procedural_terrain_height(float(cell_x + ox), float(cell_z + oz), quality))
                    n_top_y = n_terrain_h + 1 + n_trunk_h
                    local_dx = ox
                    local_dz = oz
                    local_dy = cell_y - n_top_y
                    if local_dy == 0 or local_dy == 1:
                        if -1 <= local_dx <= 2 and -1 <= local_dz <= 2: return 5  # Leaves
                        if local_dx == -2 and -1 <= local_dz <= 2: return 5  # Leaves
                    if local_dy == 2:
                        if (local_dx == 0 and local_dz == 0) or (-1 <= local_dx <= 1 and local_dz == 0) or (-1 <= local_dz <= 1 and local_dx == 0): return 5  # Leaves
        return 0
```

**Parameters:**
- `QUALITY`: Controls detail. 0 is stochastic sparse; 1 is medium (simple terrain, leaf search radius 1); 2 is high (detailed terrain, leaf search radius 3) [S1, unofficial].
- `CLOUD_HEIGHT`: Y-coordinate for the cloud layer [S1, unofficial].
- `voxelsToCreate`, `inflationPasses`, `startBlockSize`: Parameters used in random-walk variants for cave/island generation [S4, unofficial].

**Edge Cases and Pitfalls:**
- Vertical limits at $y \ge 15$ (Quality 0) and $y \ge 19$ (Quality > 0) return air unless density or cloud thresholds are met [S1, unofficial].
- The leaf placement logic uses a nested loop bounded by `SEARCH_MAX`; failure to clamp `max_offset` correctly causes out-of-bounds neighbor lookups [S1, unofficial].
- In Quality 0, the vertical range is limited; cells with $y \ge 15$ return air unless density thresholds are met [S1, unofficial].

## Subtopics

### [Deterministic Fixture Worlds](3941-deterministic-fixture-worlds.md)
Pure functions generating small-scale geometric primitives (slabs, towers) based on `VolumeId` without RNG, used for regression testing.

### [Biome and Voxel Layer Determination](4167-biome-and-voxel-layer-determination.md)
Assigns voxel types based on height relative to terrain and biome parameters (moisture, temperature), using a unified layering system.

### [Procedural Tree Generation](4826-procedural-tree-generation.md)
Places voxel trees on terrain surfaces by identifying valid ground positions and filling volumes with trunk and leaf blocks.

### [Procedural Chunk Generation with Density Falloff](15703-procedural-chunk-generation-with-density-falloff.md)
Generates chunks using normalized coordinates, plateau falloff, and center falloff to create isolated floating structures.

### [3D Diamond-Square Terrain Generation](18670-3d-diamond-square-terrain-generation.md)
Produces a 3D fractal surface map for complex internal geometry like canyons and quarries, acting as the geometric skeleton.

## Operating characteristics
- **Time Complexity:** $O(1)$ average per voxel query, but $O(k^2)$ worst-case per voxel due to the nested leaf search loop bounded by `SEARCH_MAX` [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space per query, as no global world data is stored during evaluation [S3, unofficial].
- **Performance:** Highly efficient on GPU due to parallelizability of voxel evaluation [S1, unofficial]. Quality 0 is the fastest, while Quality 2 with leaf search loops is more expensive [S1, unofficial].
- **Strengths:** Deterministic, stateless, and easily parallelizable. Supports infinite world generation without pre-computation [S3, unofficial].
- **Limitations:** Quality 0 lacks structured features like trees and caves [S1, unofficial]. Leaf placement logic can be computationally intensive if not optimized [S1, unofficial].

## Background
Originating from GLSL voxel shaders and early voxel engines, this method allows for real-time world generation directly in the rendering pipeline [S1, unofficial]. It is used in games like *DigBuild* which divide generation into constraints, biome picking, and terrain population [S5, unofficial], and in engines like *voxel-engine-stackgl* which pass generation functions to the game loop [S3, unofficial]. Variants using random walks and octrees are also employed for cave generation [S4, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S3] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S4] ForlornU/ProceduralGeneration, https://github.com/ForlornU/ProceduralGeneration, fetched 2026-10-27 (unofficial)
[S5] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
