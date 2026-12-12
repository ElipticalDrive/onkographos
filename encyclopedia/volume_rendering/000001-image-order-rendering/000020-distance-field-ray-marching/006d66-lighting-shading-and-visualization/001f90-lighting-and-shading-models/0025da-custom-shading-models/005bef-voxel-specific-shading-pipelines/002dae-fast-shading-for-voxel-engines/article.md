# Fast Shading for Voxel Engines
## Overview
Fast Shading for Voxel Engines (fast_shade2) is a CPU-based lighting algorithm for voxel engines that simulates directional lighting by modifying voxel palette indices directly in memory [S1, unofficial]. It assumes vertical sun rays [S1, unofficial]. It builds on [Custom Shading Models](3660-custom-shading-models.md) [G].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel grid of dimensions $xsize \times ysize \times zsize$, where each voxel stores a palette index [S1, unofficial].
- Output: The same voxel grid with modified palette indices to simulate shading [S1, unofficial].

**Data Structures:**
- The voxel grid is a 3D array of integers [S1, unofficial]. Palette indices 1-32, 33-64, etc., represent dark-to-light gradients [S1, unofficial]. Index 0 represents empty space [S1, unofficial].

**Steps:**
1. Iterate through the voxel grid for $x$ from 1 to $xsize-2$, $y$ from 1 to $ysize-2$, and $z$ from 1 to $zsize-2$ [S1, unofficial].
2. Retrieve the current voxel's palette index: `voxel = get_voxel_pal(x,y,z)` [S1, unofficial].
3. Calculate the lower bound (color margin) for the current tone group: `color_margin = math.floor((voxel-1)/32)*32 + 1` [S1, unofficial].
4. If the voxel is not empty (`voxel != 0`), apply shading by subtracting values based on neighboring voxels being non-zero [S1, unofficial]:
   - Subtract 3 if $(x, y+1, z)$ is occupied [S1, unofficial].
   - Subtract 2 if $(x+1, y+1, z)$, $(x-1, y+1, z)$, $(x+1, y+1, z+1)$, or $(x+1, y+1, z-1)$ is occupied [S1, unofficial].
   - Subtract 1 if $(x+1, y, z+1)$, $(x-1, y, z-1)$, $(x+1, y, z-1)$, or $(x-1, y, z+1)$ is occupied [S1, unofficial].
5. Clamp the modified voxel index to the lower bound: if `voxel < color_margin`, set `voxel = color_margin` [S1, unofficial].
6. Write the modified voxel index back: `set_voxel_pal(x,y,z,voxel)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_shade2(voxel_grid, xsize, ysize, zsize):
    for x in range(1, xsize - 1):
        for y in range(1, ysize - 1):
            for z in range(1, zsize - 1):
                voxel = voxel_grid[x][y][z]
                if voxel == 0:
                    continue
                
                color_margin = ((voxel - 1) // 32) * 32 + 1
                
                shading = 0
                if voxel_grid[x][y + 1][z] != 0:
                    shading += 3
                if voxel_grid[x + 1][y + 1][z] != 0:
                    shading += 2
                if voxel_grid[x - 1][y + 1][z] != 0:
                    shading += 2
                if voxel_grid[x + 1][y + 1][z + 1] != 0:
                    shading += 2
                if voxel_grid[x + 1][y + 1][z - 1] != 0:
                    shading += 2
                if voxel_grid[x + 1][y][z + 1] != 0:
                    shading += 1
                if voxel_grid[x - 1][y][z - 1] != 0:
                    shading += 1
                if voxel_grid[x + 1][y][z - 1] != 0:
                    shading += 1
                if voxel_grid[x - 1][y][z + 1] != 0:
                    shading += 1
                
                voxel -= shading
                if voxel < color_margin:
                    voxel = color_margin
                
                voxel_grid[x][y][z] = voxel
```

**Parameters:**
- $xsize, ysize, zsize$: The dimensions of the current level in voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
- The voxel index must not drop below the lower bound of its tone group (color_margin). If `voxel < color_margin`, clamp it to `color_margin` [S1, unofficial].

## Subtopics

### [fast_shade1](5608-fast-shade1.md)
fast_shade1 is a lightweight, CPU-based shading algorithm for voxel engines that simulates directional lighting by modifying voxel palette indices directly in memory. It assumes vertical sun rays and distinguishes itself from [fast_shade2](5606-fast-shading-for-voxel-engines.md) by using fewer neighbor checks to prioritize computational speed over visual detail.

## Operating characteristics
Time complexity: $O(xsize \times ysize \times zsize)$ [S1, unofficial].
Memory complexity: $O(1)$ auxiliary space [S1, unofficial].
Measured performance: Not given in the sources [S1, unofficial].
Scaling: Not given in the sources.
Strengths: Fast, simple, suitable for CPU-based rendering [S1, unofficial].
Limitations: Assumes vertical sun rays [S1, unofficial].
When to use: When computational speed is prioritized over visual detail in a CPU-based voxel engine [S1, unofficial].
When not to use: When realistic lighting or complex light sources are required [S1, unofficial].

## Background
Origin: The algorithm is part of the DOOMMY voxel engine, a voxel-based game engine which uses only CPU for rendering and Lua for scripting [S1, unofficial].
History and development: The DOOMMY voxel engine was created by jabberx in 2012 [S1, unofficial].
Where it is used: The DOOMMY voxel engine [S1, unofficial].

## Sources
[S1] jabberx/doommy, https://github.com/jabberx/doommy, fetched 2026-10-27 (unofficial)
