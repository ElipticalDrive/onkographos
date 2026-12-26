# Lookup Table Shadow Rendering

Also called: One-pass Shadow with Lookup Tables, Shadow Rendering, VolPack Shadow Algorithm

## Overview
Lookup Table Shadow Rendering is a fast, one-pass shadowing technique implemented within the VolPack volume rendering system [S1]. It applies precomputed shadow and transmittance values via lookup tables to fog and voxel color components during rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset, light source parameters, and a configured shadow lookup shader [S1].
*   **Output:** A rendered image with shadows and fog applied to the volume [S1].

**Data Structures:**
*   **Lookup Table:** The specific layout and size of the lookup table are not given in the sources [S1]. It is implied to store precomputed shadow or transmittance values based on density and depth [S1].
*   **Volume Data:** The exact volume data structure is not specified in the sources [S1].

**Steps:**
1.  Configure the shadow algorithm using the `vpSetShadowLookupShader` function [S1]. The exact parameters for this function are detailed in the VolPack man page but are not provided in the source text [S1].
2.  Declare the output image buffer using `vpSetImage`, specifying the image pointer, width, height, bytes per scan, and pixel type [S1].
3.  During rendering, the system applies fog transparency to each voxel color component using the precomputed lookup table and the transmittance formula [S1].

**Formulas:**
The transparency of the fog is calculated as:
$$ T = front\_factor \cdot \exp(-density \cdot depth) $$
where:
*   $T$ is the transparency [S1].
*   $front\_factor$ is a scaling factor [S1].
*   $density$ controls the fog density [S1].
*   $depth$ is the normalized distance from the front plane ($0$) to the back plane ($1$) of the viewing volume [S1].

**Parameters:**
*   `front_factor`: Default value is $1.0$, and larger values can be used to brighten the foreground [S1].
*   `density`: Controls the fog density [S1].
*   `depth`: Normalized distance from front to back plane [S1].

**Edge Cases and Pitfalls:**
*   The sources do not specify precision issues or boundary conditions for the lookup table method itself [S1].
*   The `vpSetShadowLookupShader` configuration details are missing from the provided text [S1].

## Subtopics

### Voxel Shadow Raycasting
A shadowing algorithm that casts rays from a light source to each voxel to determine if it is in shadow, darkening the voxel index accordingly [S2, unofficial]. It is distinct from the lookup table method as it performs explicit ray casting per voxel rather than using precomputed tables [S2, unofficial]. Choose this method when implementing a CPU-only voxel engine with simple palette-based shading [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_shadow_raycasting(lx, ly, lz, depth, xsize, ysize, zsize, grid):
    for x in range(xsize):
        for y in range(ysize):
            for z in range(zsize):
                voxel = grid[x, y, z]
                if voxel != 0:
                    # Standard ray-voxel traversal from light to voxel
                    hx, hy, hz, i = ray_voxel_intersection((lx, ly, lz), (x, y, z), grid)
                    if i != 0:
                        voxel = voxel - depth
                        color_margin = math.floor((voxel - 1) / 32) * 32 + 1
                        if voxel < color_margin:
                            voxel = color_margin
                        grid[x, y, z] = voxel

def ray_voxel_intersection(origin, target, grid):
    # Standard DDA ray-voxel traversal; returns first non-empty voxel index i
    # Implementation details omitted as sources do not specify the traversal method [S2, unofficial]
    return 0, 0, 0, 0
```

**Parameters:**
*   $lx, ly, lz$: World coordinates of the light source [S2, unofficial].
*   `depth`: Amount to darken the voxel index if in shadow, typically between $1$ and $32$ [S2, unofficial].
*   $xsize, ysize, zsize$: Dimensions of the current level in voxels [S2, unofficial].

**Pitfalls:**
*   The voxel index must not drop below the lower bound of its tone group [S2, unofficial]. Calculate `color_margin = math.floor((voxel - 1) / 32) * 32 + 1` [S2, unofficial]. If `voxel < color_margin`, clamp it to `color_margin` [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   The lookup table method is described as "fast" and "one-pass" [S1]. Exact complexity is not given in the sources [S1].
*   The Voxel Shadow Raycasting variant iterates over all voxels and casts a ray for each, implying $O(N)$ complexity where $N$ is the number of voxels, plus ray-casting cost [S2, unofficial].

**Measured Performance:**
*   Not given in the sources [S1].

**Scaling:**
*   Not given in the sources [S1].

**Strengths and Limitations:**
*   **Strengths:** Fast one-pass execution [S1].
*   **Limitations:** Requires precomputed lookup tables [S1]. The Voxel Shadow Raycasting variant is CPU-bound and may be slow for large volumes [S2, unofficial].

**When to Use:**
*   Use Lookup Table Shadow Rendering when using VolPack and performance is critical [S1].
*   Use Voxel Shadow Raycasting in simple CPU-based voxel engines with palette-based rendering [S2, unofficial].

## Background
VolPack supports a fast one-pass shadow algorithm implemented with lookup tables [S1]. The Voxel Shadow Raycasting method is part of the "DOOMMY" voxel engine, an unofficial CPU-based voxel game engine using Lua for scripting [S2, unofficial].

## Sources
[S1] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S2] jabberx/doommy, https://github.com/jabberx/doommy, fetched 2026-10-27 (unofficial)
