# Voronoi Biome Blending

Also called: Voronoi Cell Biome Generation

## Overview
Voronoi Biome Blending is a procedural terrain generation technique that uses Voronoi cells to define macro-biomes and smoothstep interpolation to create seamless transitions between them [S1, unofficial]. It builds on the [Archetype Biome System with RGBA Palette](14171-archetype-biome-system-with-rgba-palette.md) by determining biome selection through macro noise (temperature, moisture, height hint) rather than simple distance, ensuring contiguous macro-climates [S1, unofficial].

## How it works
**Inputs:** Global world coordinate $(globalX, globalZ)$, world seed, `VORONOI_CELL_SIZE`, `BLEND_RADIUS` [S1, unofficial].
**Outputs:** Blended terrain height and color (RGBA) for the target coordinate [S1, unofficial].

**Data Structures:**
*   **Voronoi Point Cache:** A map or array storing the offset $(ox, oz)$ for each cell center $(cx, cz)$ [S1, unofficial]. The offset is generated once per cell using a PRNG seeded with `seed + key` [S1, unofficial].
*   **Biome Data:** Per-cell data containing height parameters and RGBA color palettes, derived from the Archetype Biome System [S1, unofficial].

**Parameters:**
*   `VORONOI_CELL_SIZE`: Size of Voronoi cells in world units. Typical value: 256 [S1, unofficial].
*   `BLEND_RADIUS`: Distance over which biome blending occurs. Typical value: 64.0 [S1, unofficial].

**Steps:**
1.  **Generate Voronoi Points:** For each cell $(cx, cz)$ in the relevant grid area, generate a random offset $(ox, oz)$ using a PRNG seeded with `seed + key` [S1, unofficial].
2.  **Find Nearest Cells:** For the target global coordinate $(globalX, globalZ)$, identify the 9 surrounding cells defined by $dx, dz \in \{-1, 0, 1\}$ [S1, unofficial].
3.  **Calculate Distances:** Compute the Euclidean distance from $(globalX, globalZ)$ to the center of each cell plus its offset [S1, unofficial].
4.  **Track Nearest Points:** Track the closest point ($minDist1$) and the second closest point ($minDist2$) among the 9 candidates [S1, unofficial].
5.  **Calculate Blend Factor:** Compute the difference $diff = minDist2 - minDist1$ [S1, unofficial].
6.  **Compute Smooth Factor:** Calculate the raw factor $factor = \min(diff / BLEND\_RADIUS, 1.0)$ [S1, unofficial].
7.  **Apply Smoothstep:** Calculate $factor_{smooth} = factor^2 (3 - 2 \cdot factor)$ [S1, unofficial].
8.  **Determine Weights:** The weight for the closest biome is $w1 = 0.5 + 0.5 \cdot factor_{smooth}$ [S1, unofficial].
9.  **Interpolate:** If $w1 = 1.0$ (only one biome is dominant), use its height and color directly [S1, unofficial].
10. **Blend:** Otherwise, interpolate the terrain height and color between the two biomes using weights $w1$ and $(1-w1)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def voronoi_biome_blend(global_x, global_z, seed, cell_size=256.0, blend_radius=64.0, biome_cache=None):
    if biome_cache is None:
        biome_cache = {} # [G] Standard cache populated by the Archetype Biome System
        
    cx_start = math.floor(global_x / cell_size) - 1
    cz_start = math.floor(global_z / cell_size) - 1
    
    min_dist1 = float('inf')
    min_dist2 = float('inf')
    closest_biome = None
    second_biome = None
    
    for dx in range(-1, 2):
        for dz in range(-1, 2):
            cx = cx_start + dx
            cz = cz_start + dz
            
            # Generate offset deterministically using PRNG seeded with seed + key [S1, unofficial]
            key = (cx, cz)
            prng = random.Random(seed + key)
            offset_x = prng.uniform(-cell_size / 2, cell_size / 2)
            offset_z = prng.uniform(-cell_size / 2, cell_size / 2)
            
            cell_center_x = cx * cell_size
            cell_center_z = cz * cell_size
            
            point_x = cell_center_x + offset_x
            point_z = cell_center_z + offset_z
            
            dist = math.sqrt((global_x - point_x)**2 + (global_z - point_z)**2)
            
            biome = biome_cache.get((cx, cz), None)
            if biome is None:
                continue
                
            if dist < min_dist1:
                min_dist2 = min_dist1
                second_biome = closest_biome
                min_dist1 = dist
                closest_biome = biome
            elif dist < min_dist2:
                min_dist2 = dist
                second_biome = biome
                
    if blend_radius <= 0:
        blend_radius = 1e-9 # Guard against division by zero [G]
        
    diff = min_dist2 - min_dist1
    factor = min(diff / blend_radius, 1.0)
    factor_smooth = factor**2 * (3 - 2 * factor)
    
    w1 = 0.5 + 0.5 * factor_smooth
    w2 = 1.0 - w1
    
    if w1 >= 1.0 - 1e-6:
        return closest_biome.height, closest_biome.color
    
    height = w1 * closest_biome.height + w2 * second_biome.height
    color = (
        w1 * closest_biome.color[0] + w2 * second_biome.color[0],
        w1 * closest_biome.color[1] + w2 * second_biome.color[1],
        w1 * closest_biome.color[2] + w2 * second_biome.color[2],
        w1 * closest_biome.color[3] + w2 * second_biome.color[3]
    )
    
    return height, color
```

**Edge Cases:**
*   **Precision:** Floating point precision may affect distance calculations for very large world coordinates [G].
*   **Boundaries:** Ensure the cache or PRNG generation handles negative cell indices correctly [G].
*   **Degenerate Input:** If `BLEND_RADIUS` is 0, blending is disabled or requires a guard to prevent division by zero [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query, as it only checks 9 cells [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Smooth transitions between biomes; contiguous macro-climates due to macro noise integration [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** When smooth biome transitions are desired over sharp boundaries [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Voronoi Biome Blending is used in procedural voxel world generation, specifically in the CubWrldJS project, to create visually appealing and contiguous terrain biomes [S1, unofficial]. It extends the Archetype Biome System by adding spatial blending capabilities [S1, unofficial].

## Sources
[S1] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
