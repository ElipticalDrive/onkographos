# Biome and Voxel Layer Determination

Also called: Biome-based Voxel Classification, Voxel Type Assignment Logic

## Overview
Biome and Voxel Layer Determination is the procedural logic that assigns specific voxel types to 3D integer coordinates based on height relative to a generated terrain surface and biome parameters such as moisture, temperature, and wackiness [S1, unofficial]. It solves the problem of translating abstract noise-based terrain generation into concrete, renderable block types with appropriate surface and subsurface layers [S1, unofficial]. It differs from sibling methods by using a unified height-relative layering system driven by biome parameters, rather than unique generation systems per celestial body [S1, unofficial] or simple distance-based selection [S1, unofficial].

## How it works
**Inputs:**
- `genHeight`: The generated terrain surface height at the current `(x, z)` coordinate [S1, unofficial].
- `moisture`: A value in `[0, 1]` derived from noise [S1, unofficial].
- `temperature`: A value in `[0, 1]` derived from noise and world configuration [S1, unofficial].
- `wackiness`: A value in `[0, 1]` derived from noise [S1, unofficial].
- `water_level`: The elevation threshold for water bodies [S1, unofficial].
- `config`: World configuration including `equator_temp`, `temp_decay_coeff`, `world_size` [S1, unofficial].

**Outputs:**
- Block type identifier (e.g., `"STONE"`, `"GRASS"`, `"WATER"`) [S1, unofficial].

**Parameters:**
- `temp_decay_coeff`: Scales the falloff of temperature from the equator. Typical value: `0.1` [S1, unofficial].
- `equator_temp`: Base temperature at the equator. Typical value: `1.0` [S1, unofficial].
- `world_size`: The total extent of the world in X/Z dimensions. Typical value: `1000` [S1, unofficial].

**Steps:**

1.  **Calculate Temperature:**
    Compute the temperature at coordinate `z` using the formula:
    $$ T(z) = \text{clamp}(\text{equator\_temp} - |z - \text{world\_size}/2| \times \text{temp\_decay\_coeff}, 0, 1) $$
    [S1, unofficial]

2.  **Determine Biome:**
    Classify the biome based on `moisture`, `temperature` ($T$), and `wackiness` ($W$):
    -   **Desert:** $T \ge 0.7$ and moisture $\le 0.3$ [S1, unofficial].
    -   **Tundra:** $T \le 0.3$ and moisture $\le 0.4$ [S1, unofficial].
    -   **Jungle/Mushroom:** moisture $> 0.7$ [S1, unofficial].
    -   **Default:** All other cases [S1, unofficial].

3.  **Assign Voxel Type based on Height ($y$) relative to `genHeight`:**

    -   **Underwater Logic:**
        If $y < \text{water\_level}$:
        -   If $y \ge \text{genHeight}$: Return `WATER` [S1, unofficial].
        -   If $y + 2 \ge \text{genHeight}$: Return `SAND` [S1, unofficial].
        -   If $y + 8 \ge \text{genHeight}$: Return `MUD` [S1, unofficial].
        -   If $y + 14 \ge \text{genHeight}$: Return `SANDSTONE` [S1, unofficial].
        -   Else: Return `STONE` [S1, unofficial].

    -   **Sky/Air Logic:**
        If $y > \text{genHeight}$: Return `AIR` [S1, unofficial].

    -   **Desert Biome:**
        -   If $y + 3 \ge \text{genHeight}$: Return `SAND` [S1, unofficial].
        -   If $y + 7 \ge \text{genHeight}$: Return `SANDSTONE` [S1, unofficial].
        -   Else: Return `STONE` [S1, unofficial].

    -   **Tundra Biome:**
        -   If $y + 1 \ge \text{genHeight}$: Return `SNOW` [S1, unofficial].
        -   If $y + 6 \ge \text{genHeight}$: Return `PACKED_DIRT` [S1, unofficial].
        -   Else: Return `STONE` [S1, unofficial].

    -   **Jungle/Mushroom Biome:**
        -   If $W > 0.7$ and $T > 0.7$:
            -   If $y \ge \text{genHeight}$: Return `MYCELIUM` [S1, unofficial].
            -   Else: Return `DIRT` [S1, unofficial].
        -   Else (Jungle):
            -   If $y \ge \text{genHeight}$: Return `GRASS` or `FERTILE_DIRT` [S1, unofficial].
            -   Else: Return `DIRT` [S1, unofficial].

    -   **Default Biome:**
        -   If $y + 1 \ge \text{genHeight}$: Return `GRASS` [S1, unofficial].
        -   If $y + 6 \ge \text{genHeight}$: Return `DIRT` [S1, unofficial].
        -   Else: Return `STONE` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def determine_voxel_type(x, y, z, gen_height, moisture, wackiness, config):
    # 1. Calculate Temperature
    temp = config.equator_temp - abs(z - config.world_size / 2) * config.temp_decay_coeff
    temp = max(0.0, min(1.0, temp))

    # 2. Determine Biome and Assign Type
    # Underwater logic
    if y < config.water_level:
        if y >= gen_height:
            return "WATER"
        elif y + 2 >= gen_height:
            return "SAND"
        elif y + 8 >= gen_height:
            return "MUD"
        elif y + 14 >= gen_height:
            return "SANDSTONE"
        else:
            return "STONE"
    # Sky/Air logic
    elif y > gen_height:
        return "AIR"
    # Surface/Subsurface logic
    else:
        is_desert = (moisture <= 0.3) and (temp >= 0.7)
        is_tundra = (moisture <= 0.4) and (temp <= 0.3)
        is_jungle_mushroom = (moisture > 0.7)

        if is_desert:
            if y + 3 >= gen_height:
                return "SAND"
            elif y + 7 >= gen_height:
                return "SANDSTONE"
            else:
                return "STONE"
        elif is_tundra:
            if y + 1 >= gen_height:
                return "SNOW"
            elif y + 6 >= gen_height:
                return "PACKED_DIRT"
            else:
                return "STONE"
        elif is_jungle_mushroom:
            if wackiness > 0.7 and temp > 0.7:
                if y >= gen_height:
                    return "MYCELIUM"
                else:
                    return "DIRT"
            else:
                if y >= gen_height:
                    return "GRASS"
                else:
                    return "DIRT"
        else:
            if y + 1 >= gen_height:
                return "GRASS"
            elif y + 6 >= gen_height:
                return "DIRT"
            else:
                return "STONE"
```

## Subtopics

### [Archetype Biome System with RGBA Palette](14171-archetype-biome-system-with-rgba-palette.md)
The Archetype Biome System with RGBA Palette assigns voxel materials using a shared set of six archetypes (rock, regolith, earth, ice, lava, dune) mapped across 16 celestial bodies. It decouples structural archetype layering from per-body visual palettes to avoid duplicating generation logic for each body. It differs from sibling methods by using a unified archetype system with per-body color/atmosphere overrides and an emissive RGBA palette, rather than unique systems per body or simple distance-based selection.

### Depth-Dependent Ore Distribution
Generates ore distribution by seeding blocks based on depth-dependent frequency and weighting ore types by their desired depth ranges [S2, unofficial]. It loops through the terrain height, calculates a depth percentage, and applies a probability multiplier based on the distance of the current depth from the ore's desired center depth [S2, unofficial].
1. Loop `x` from `0` to `worldWidth` and `z` from `0` to `worldWidth` [S2, unofficial].
2. Get `terrainHeight` from `_heightMap[x][z]` [S2, unofficial].
3. Loop `y` from `0` to `terrainHeight` (inclusive) [S2, unofficial].
4. Calculate `currentDepthPercent = 1 - (y / terrainHeight)` [S2, unofficial].
5. Calculate `seedFrequency = defaultSeedDensity * MapRange(currentDepthPercent, 0, 1, 1, densityDepthMultiplier)` [S2, unofficial].
6. For each ore `o`, get `center` and `radius` from `desiredDepthRanges[o]` [S2, unofficial].
7. Calculate `probabilityMult = 1 - (Math.abs(center - currentDepthPercent) / radius)` and clamp to `[0, 1]` [S2, unofficial].
8. Set `currentOreProbabilities[o] = probabilityMult * defaultOreProbabilities[o]` [S2, unofficial].
9. Select `oreType` using `WeightedRandomChoice(currentOreProbabilities)` and set block at `(x, y, z)` to `oreType` [S2, unofficial].

### Bedrock Voxel Layer Generation
Defines a single-voxel-height bedrock layer at the bottom of the world [S3, unofficial]. It calculates voxel dimensions based on world size and voxel size, defines a geometry origin, and uses a voxel presence function to return solid voxels outside an excavation rect and empty voxels inside [S3, unofficial]. It merges voxels into buckets using a jittered coordinate key and colors them based on a bedrock color or fallback [S3, unofficial].
1. Calculate voxel dimensions: `nX = Math.round(size.x / vs)` and `nZ = Math.round(size.z / vs)` [S3, unofficial]. The layer has height 1 voxel [S3, unofficial].
2. Define the geometry origin at `[-halfX, bedrock - vs, -halfZ]` and voxel size `vs` [S3, unofficial].
3. Define the voxel presence function `get`: returns `1` (solid) if the voxel center is outside the excavation rect, `0` (empty) if inside [S3, unofficial]. The rect check uses the voxel center coordinates: `wx = -halfX + (x + 0.5) * vs`, `wz = -halfZ + (z + 0.5) * vs` [S3, unofficial].
4. Color the voxels using `jitteredColor` based on `bedrockColor` (or fallback `color`/`groundColor`) [S3, unofficial].
5. Merge voxels into buckets using `jitterBucket(x, y, z)` as the merge key [S3, unofficial].

## Operating characteristics
**Time Complexity:** $O(1)$ per voxel, as it involves a constant number of comparisons and arithmetic operations based on height and biome parameters [S1, unofficial].
**Memory Complexity:** $O(1)$ auxiliary space per voxel calculation [S1, unofficial].
**Strengths:** Simple, deterministic, and fast to compute [S1, unofficial]. Allows for diverse biomes with minimal logic [S1, unofficial].
**Limitations:** Layer thicknesses are fixed constants (e.g., +2, +8, +14), which may not suit all aesthetic preferences or scale requirements [S1, unofficial]. The temperature calculation is linear and 1D, ignoring X-coordinate variations [S1, unofficial].
**When to use:** When performance is critical and biome diversity is driven primarily by height and simple noise parameters [S1, unofficial].
**When not to use:** When complex, non-linear layering or 2D temperature variations are required [S1, unofficial].

## Background
Originated in the `web_voxel_terrain` project by Andrew Bloese, published in January 2025 [S1, unofficial]. It is part of a chunk-based rendering system that utilizes octaved noise functions for terrain generation [S1, unofficial]. The method utilizes multiple octaved noise functions (moisture, height, wackiness) and world configuration parameters to determine biome types and voxel layers [S1, unofficial].

## Sources
[S1] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
[S2] mayakeele/bad-minecraft, https://github.com/mayakeele/bad-minecraft, fetched 2026-10-27 (unofficial)
[S3] JerzySukiennik/voxel-demolition, https://github.com/JerzySukiennik/voxel-demolition, fetched 2026-10-28 (unofficial)
