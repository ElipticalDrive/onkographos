# Random Spots Noise
Also called: Cellular Noise (Spot variant), Spots Pattern
## Overview
Random Spots Noise is a procedural noise function that generates random spots within a 3D grid cell, supporting multiple shapes (step, linear, quadratic) and jitter [S1, unofficial]. It solves the problem of generating organic, spot-like structures for volume rendering by evaluating a 3x3x3 neighborhood of grid cells and applying a shape function to each spot's distance [S1, unofficial]. Unlike its sibling [Worley Noise](1726-worley-noise.md), which explicitly computes geometric distances to scattered feature points to create distinct cell boundaries, Random Spots Noise generates spots within grid cells using deterministic seeds, creating isolated spot intensities [S1, unofficial]. It builds on [Spot Noise](2959-spot-noise.md) by defining a specific sparse convolution kernel where impulses are placed deterministically within grid cells [S1, unofficial].
## How it works
**Inputs:**
- `pos`: Input 3D position (float3) [S1, unofficial].
- `scale`: Frequency multiplier (float) [S1, unofficial].
- `seed`: Integer seed (int) [S1, unofficial].
- `size`: Spot radius/threshold (float) [S1, unofficial].
- `minNum`: Minimum spots per cell (int) [S1, unofficial].
- `maxNum`: Maximum spots per cell (int) [S1, unofficial].
- `jitter`: Random offset scale (float) [S1, unofficial].
- `shape`: Profile shape enum (`SHAPE_STEP`, `SHAPE_LINEAR`, `SHAPE_QUADRATIC`) [S1, unofficial].

**Outputs:**
- `val`: The computed noise value [S1, unofficial].

**Data Structures:**
- A deterministic pseudo-random number generator (PRNG) seeded by cell coordinates and a global seed to generate spot positions and counts [S1, unofficial].

**Steps:**
1. If `size` < `EPSILON`, return `0.0f` [S1, unofficial].
2. Compute integer grid coordinates:
   $$ ix = \lfloor pos.x \cdot scale \rfloor $$
   $$ iy = \lfloor pos.y \cdot scale \rfloor $$
   $$ iz = \lfloor pos.z \cdot scale \rfloor $$ [S1, unofficial].
3. Compute fractional coordinates:
   $$ u = pos.x - ix $$
   $$ v = pos.y - iy $$
   $$ w = pos.z - iz $$ [S1, unofficial].
4. Initialize `val` to `-1.0f` [S1, unofficial].
5. Loop over `x`, `y`, `z` from `-1` to `1` (inclusive) to traverse the 3x3x3 neighborhood of grid cells [S1, unofficial].
6. For each neighbor cell $(ix+x, iy+y, iz+z)$:
   a. Calculate the number of spots in the current neighbor cell using a deterministic PRNG seeded by the cell coordinates and global seed [S1, unofficial]. Clamp the result between `minNum` and `maxNum` [G].
   b. For each spot `i` in `numSpots`:
      i. Generate a random position for the spot within the local cell coordinates using the PRNG [S1, unofficial]. Apply jitter if `jitter` > 0 [S1, unofficial].
      ii. Calculate the distance from the query point to the spot in local coordinates:
          $$ distU = u - spotU_i $$
          $$ distV = v - spotV_i $$
          $$ distW = w - spotW_i $$ [S1, unofficial].
      iii. Compute the squared distance:
          $$ distSq = distU^2 + distV^2 + distW^2 $$ [S1, unofficial].
      iv. Update `val` based on the `shape`:
          - `SHAPE_STEP`: If `distSq` < `size`, set `val = max(val, 1.0f)` [S1, unofficial].
          - `SHAPE_LINEAR`: Use Manhattan distance $D = |distU| + |distV| + |distW|$. Apply linear falloff: $val = \max(val, 1.0f - D / size)$ [S1, unofficial].
          - `SHAPE_QUADRATIC`: Use Euclidean distance squared. Apply quadratic falloff: $val = \max(val, 1.0f - distSq / size^2)$ [S1, unofficial].
7. Return `val` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

SHAPE_STEP = 0
SHAPE_LINEAR = 1
SHAPE_QUADRATIC = 2

class DeterministicPRNG:
    def __init__(self, seed, cell_x, cell_y, cell_z):
        # Simple hash-based seed mixing for deterministic generation [G]
        self.state = seed ^ (cell_x * 374761393) ^ (cell_y * 668265263) ^ (cell_z * 1274126177)
    
    def next_int(self, min_val, max_val):
        # Linear congruential generator for deterministic integer output [G]
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return min_val + (self.state % (max_val - min_val + 1))
    
    def next_float(self):
        # Normalize to [0, 1)
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return self.state / 0x7FFFFFFF

def random_spots_noise(pos, scale, seed, size, min_num, max_num, jitter, shape):
    EPSILON = 1e-6
    if size < EPSILON:
        return 0.0

    ix = math.floor(pos[0] * scale)
    iy = math.floor(pos[1] * scale)
    iz = math.floor(pos[2] * scale)

    u = pos[0] - ix
    v = pos[1] - iy
    w = pos[2] - iz

    val = -1.0

    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                cell_x = ix + x
                cell_y = iy + y
                cell_z = iz + z

                rng = DeterministicPRNG(seed, cell_x, cell_y, cell_z)
                
                num_spots = rng.next_int(min_num, max_num)
                
                for i in range(num_spots):
                    spot_u = rng.next_float()
                    spot_v = rng.next_float()
                    spot_w = rng.next_float()
                    
                    if jitter > 0:
                        spot_u = (spot_u - 0.5) * jitter + 0.5
                        spot_v = (spot_v - 0.5) * jitter + 0.5
                        spot_w = (spot_w - 0.5) * jitter + 0.5
                    
                    dist_u = u - spot_u
                    dist_v = v - spot_v
                    dist_w = w - spot_w
                    dist_sq = dist_u**2 + dist_v**2 + dist_w**2
                    
                    if shape == SHAPE_STEP:
                        if dist_sq < size:
                            val = max(val, 1.0)
                    elif shape == SHAPE_LINEAR:
                        manhattan_dist = abs(dist_u) + abs(dist_v) + abs(dist_w)
                        val = max(val, 1.0 - manhattan_dist / size)
                    elif shape == SHAPE_QUADRATIC:
                        val = max(val, 1.0 - dist_sq / (size**2))
                        
    return val
```

**Parameters:**
- `size`: The radius/scale of the spots. If `size` < `EPSILON`, the function returns `0.0f` [S1, unofficial].
- `shape`: Enum determining the falloff of the spot value. Options: `SHAPE_STEP`, `SHAPE_LINEAR`, `SHAPE_QUADRATIC` [S1, unofficial].
- `jitter`: Random offset scale that controls the randomness of spot positions within the cell [S1, unofficial].
- `minNum`, `maxNum`: Control the density of spots per cell [S1, unofficial].

**Edge Cases and Pitfalls:**
- The function requires traversing the entire 3x3x3 neighborhood to correctly handle spots near cell edges [S1, unofficial].
- Degenerate input (`size` = 0 or below `EPSILON`) is handled by returning `0.0f` [S1, unofficial].

## Subtopics

### [Worley Cellular Noise](18073-worley-cellular-noise.md)
Worley Cellular Noise is a procedural noise function that calculates the distance to the nearest feature point in a 3D grid, returning a value in $[-1, 1]$. It solves the problem of generating organic, cell-like structures for volume rendering by leveraging the spatial partitioning properties of Voronoi diagrams. Unlike its sibling [Random Spots Noise](18072-random-spots-noise.md), which generates spots within grid cells using deterministic seeds, Worley noise explicitly computes geometric distances to scattered feature points, creating distinct cell boundaries rather than isolated spot intensities.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
