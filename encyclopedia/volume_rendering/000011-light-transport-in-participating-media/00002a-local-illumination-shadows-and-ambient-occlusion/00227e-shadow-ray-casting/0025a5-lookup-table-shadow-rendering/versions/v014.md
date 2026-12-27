# Lookup Table Shadow Rendering

Also called: One-pass Shadow with Lookup Tables, Shadow Rendering, VolPack Shadow Algorithm

## Overview
Lookup Table Shadow Rendering is a fast, one-pass shadowing technique implemented within the VolPack volume rendering system [S1]. It solves the problem of computing shadows for participating media by precomputing visibility information into lookup tables, avoiding the per-voxel ray-casting overhead of standard shadow ray methods [S1]. Unlike [Shadow Ray Casting](2796-shadow-ray-casting.md), which evaluates transmittance along rays for each sample, this method accelerates shadow determination through table lookups, trading memory for speed [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset (voxels), light source parameters, and a configured shadow lookup shader [S1].
*   **Output:** A rendered image with shadows applied to the volume [S1].

**Data Structures:**
*   **Lookup Table:** The specific layout and size of the lookup table are not given in the sources [S1]. It is implied to store precomputed shadow or transmittance values based on density and depth [S1].
*   **Volume Data:** Standard voxel grid [S1].

**Steps:**
1.  **Configuration:** The shadow algorithm is enabled and configured using the `vpSetShadowLookupShader` function [S1]. The specific parameters for this function are detailed in the VolPack man page but are not provided in the source text [S1].
2.  **Rendering Setup:** The volume is rendered using `vpSetImage` to specify the output buffer dimensions and pixel type [S1].
3.  **Shadow Application:** During rendering, for each voxel or fragment, the shadow lookup shader accesses the precomputed table to determine the shadow factor [S1].
4.  **Transmittance Calculation:** The transparency of the fog is calculated using the formula:
    $$ T = front\_factor \cdot \exp(-density \cdot depth) $$
    where:
    *   $T$ is the transparency [S1].
    *   $front\_factor$ is a scaling factor (default 1.0, larger values brighten the foreground) [S1].
    *   $density$ controls the fog density [S1].
    *   $depth$ is the normalized distance from the front plane (0) to the back plane (1) of the viewing volume [S1].
5.  **Color Modulation:** Each voxel color component is multiplied by the fog transparency $T$ during rendering [S1].

**Parameters:**
*   `front_factor`: Default 1.0 [S1].
*   `density`: Controls fog density [S1].
*   `depth`: Normalized distance from front to back plane [S1].

**Edge Cases and Pitfalls:**
*   The sources do not specify precision issues or boundary conditions for the lookup table method itself [S1].
*   The `vpSetShadowLookupShader` configuration details are missing from the provided text [S1].

## Subtopics

### Voxel Shadow Raycasting
A shadowing algorithm that casts rays from a light source to each voxel to determine if it is in shadow, darkening the voxel index accordingly [S2, unofficial]. It is distinct from the lookup table method as it performs explicit ray casting per voxel rather than using precomputed tables [S2, unofficial]. Choose this method when implementing a CPU-only voxel engine with simple palette-based shading [S2, unofficial].

**Steps:**
1.  Iterate $x$ from $0$ to $xsize-1$, $y$ from $0$ to $ysize-1$, and $z$ from $0$ to $zsize-1$ [S2, unofficial].
2.  Retrieve the current voxel's palette index: `voxel = get_voxel_pal(x, y, z)` [S2, unofficial].
3.  If the voxel is not empty (`voxel != 0`), cast a ray from the light position $(lx, ly, lz)$ to the voxel position $(x, y, z)$ using `throw_ray_to_pos` [S2, unofficial]. Let the result be $(hx, hy, hz, i)$, where $i$ is the index of the first non-empty voxel hit along the ray [S2, unofficial].
4.  If the ray hit a voxel ($i \neq 0$), darken the current voxel by subtracting depth: `voxel = voxel - depth` [S2, unofficial].
5.  Write the modified voxel index back: `set_voxel_pal(x, y, z, voxel)` [S2, unofficial].

**Parameters:**
*   $lx, ly, lz$: World coordinates of the light source [S2, unofficial].
*   `depth`: Amount to darken the voxel index if in shadow, typically between 1 and 32 [S2, unofficial].
*   $xsize, ysize, zsize$: Dimensions of the current level in voxels [S2, unofficial].

**Pitfalls:**
*   The voxel index must not drop below the lower bound of its tone group [S2, unofficial]. Calculate `color_margin = math.floor((voxel - 1) / 32) * 32 + 1` [S2, unofficial]. If `voxel < color_margin`, clamp it to `color_margin` [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   The lookup table method is described as "fast" and "one-pass" [S1]. Specific complexity is not given in the sources [S1].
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
