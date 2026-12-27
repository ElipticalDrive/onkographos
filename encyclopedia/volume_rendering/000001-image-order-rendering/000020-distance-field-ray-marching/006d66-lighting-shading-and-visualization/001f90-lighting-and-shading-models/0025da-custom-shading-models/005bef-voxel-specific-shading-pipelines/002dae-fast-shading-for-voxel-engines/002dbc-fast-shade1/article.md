# fast_shade1


## Overview
fast_shade1 is a lightweight, CPU-based shading algorithm for voxel engines that simulates directional lighting by modifying voxel palette indices directly in memory [S1, unofficial]. It assumes vertical sun rays and distinguishes itself from [fast_shade2](5606-fast-shading-for-voxel-engines.md) by using fewer neighbor checks to prioritize computational speed over visual detail [S1, unofficial].

## How it works
**Inputs and Outputs:**
The input is a voxel chunk defined by dimensions $xsize$, $ysize$, and $zsize$ [S1, unofficial]. The output is the same voxel data structure with modified palette indices representing shaded lighting states [S1, unofficial]. The algorithm assumes a palette where indices are grouped into tone groups of 32 (indices 1–32, 33–64, etc.), representing dark-to-light gradients [S1, unofficial].

**Data Structures:**
The voxel data is typically stored as a 3D array or flattened 1D array of unsigned integers representing palette indices [G]. Index 0 represents empty space, while non-zero indices represent solid blocks [G].

**Parameters:**
- $xsize, ysize, zsize$: The dimensions of the current voxel level or chunk [S1, unofficial].

**Algorithm Steps:**
1. Iterate $x$ from 1 to $xsize-2$, $y$ from 1 to $ysize-2$, and $z$ from 1 to $zsize-2$ [S1, unofficial].
2. Retrieve the current voxel's palette index: $voxel = \text{get\_voxel\_pal}(x, y, z)$ [S1, unofficial].
3. Calculate the lower bound (color margin) for the current tone group: $color\_margin = \lfloor \frac{voxel - 1}{32} \rfloor \times 32 + 1$ [S1, unofficial].
4. If the voxel is not empty ($voxel \neq 0$), apply shading by subtracting values based on neighboring voxels being non-zero: subtract 3 if $(x, y+1, z)$ is occupied; subtract 2 if $(x+1, y+1, z)$ is occupied; subtract 1 if $(x+1, y, z+1)$ or $(x-1, y, z-1)$ is occupied [S1, unofficial].
5. Clamp the resulting voxel index to ensure it does not drop below the calculated $color\_margin$ [S1, unofficial].
6. Write the modified voxel index back: $\text{set\_voxel\_pal}(x, y, z, voxel)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_shade1(chunk, xsize, ysize, zsize):
    """
    Applies fast shading to a voxel chunk assuming vertical sun rays.
    chunk: 3D list or flattened array of voxel palette indices.
    xsize, ysize, zsize: Dimensions of the chunk.
    """
    for x in range(1, xsize - 1):
        for y in range(1, ysize - 1):
            for z in range(1, zsize - 1):
                voxel = chunk[x][y][z]
                
                # Skip empty voxels
                if voxel == 0:
                    continue
                
                # Calculate lower bound for the tone group (size 32)
                color_margin = ((voxel - 1) // 32) * 32 + 1
                
                shading = 0
                
                # Check neighbors for shading contribution
                if chunk[x][y + 1][z] != 0:
                    shading += 3
                if chunk[x + 1][y + 1][z] != 0:
                    shading += 2
                if chunk[x + 1][y][z + 1] != 0 or chunk[x - 1][y][z - 1] != 0:
                    shading += 1
                
                # Apply shading and clamp
                new_voxel = voxel - shading
                if new_voxel < color_margin:
                    new_voxel = color_margin
                
                chunk[x][y][z] = new_voxel
```

**Edge Cases and Pitfalls:**
- **Clamping:** The voxel index must not drop below the `color_margin`. If `voxel < color_margin`, it must be clamped to `color_margin` [S1, unofficial].

## Subtopics

### [Voxel Neighborhood Light Gathering](13187-voxel-neighborhood-light-gathering.md)
Computes local lighting conditions for a target voxel by sampling the light intensity of its 26 immediate neighbors within a voxel chunk. It solves discontinuous lighting at chunk boundaries and provides smoothed shading for voxel engines by aggregating neighbor data. It differs from [fast_shade1](5608-fast-shade1.md) by explicitly handling inter-chunk neighbor lookups and boundary conditions. Choose it when smooth, boundary-aware lighting is required over raw speed.

### Voxel PBR Triplanar Shader
A shader technique for voxel blocks that uses world-coordinate triplanar blending to eliminate vertical wall stretching, combined with tangent normal mapping, dynamic rain surface wetness, seasonal winter snow accumulation, and crevice ambient occlusion [S2, unofficial]. Snow accumulates on upward-facing faces where the normal's Y component is greater than 0.7 [S2, unofficial]. Dynamic rain surface wetness is implemented as specular puddle shine [S2, unofficial]. The shader file path is `\assets/shaders/voxel_pbr_triplanar.gdshader` [S2, unofficial].

## Operating characteristics
- **Time and memory complexity:** Not given in the sources. [S1, unofficial]
- **Measured performance with its hardware, resolution and scene:** Not given in the sources. [S1, unofficial]
- **Scaling:** Not given in the sources. [S1, unofficial]
- **Strengths and limitations:** Not given in the sources. [S1, unofficial]
- **When to use it and when not:** Not given in the sources. [S1, unofficial]

## Background
fast_shade1 originates from the DOOMMY voxel engine, a voxel-based game engine that uses only CPU for rendering and Lua for scripting [S1, unofficial]. The engine was developed by jabberx, with a copyright date of 2012 [S1, unofficial]. The algorithm was designed to provide basic lighting effects in a resource-constrained, CPU-only environment [S1, unofficial].

## Sources
[S1] jabberx/doommy, https://github.com/jabberx/doommy, fetched 2026-10-27 (unofficial)
[S2] feat(milestone-31): Implement Realistic PBR Voxel Textures, Triplanar Shader, Structural Load Physics & Atmospheric Realism, https://github.com/dilmurodmuxsinjonov/my-game/issues/21, fetched 2026-10-27 (unofficial)
