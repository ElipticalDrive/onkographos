# Voxel UV Unwrapping for AO Interpolation

Also called: Voxel UV Unwrapping

## Overview
This method computes 2D texture coordinates from a world-space hit position and surface normal to interpolate pre-computed Ambient Occlusion (AO) values across a voxel surface [S1, unofficial]. It projects voxel-space coordinates onto a 2D plane using the surface normal and wraps the result with modulo arithmetic to map onto a texture atlas [S1, unofficial].

## How it works
**Inputs:**
- `hit.pos`: Position vector [S1, unofficial].
- `hit.normal`: Normal vector [S1, unofficial].
- `VOXELS_PER_METER`: Scaling factor [S1, unofficial].
- `texture_size`: Atlas dimension scalar [S1, unofficial].
- `ao`: Four-component vector containing pre-computed AO values (`ao.x`, `ao.y`, `ao.z`, `ao.w`) [S1, unofficial].

**Outputs:**
- `voxel_ao`: Final interpolated and gamma-corrected AO scalar [S1, unofficial].

**Data Structures:**
- `texture_coords`: 3D vector for scaled position [S1, unofficial].
- `uv`: 2D vector for normalized texture coordinates [S1, unofficial].
- `interpolated_ao_pweig`: Scalar for bilinearly interpolated AO [S1, unofficial].

**Steps:**

1. **Calculate Voxel-Space Texture Coordinates:**
   $$ \text{texture\_coords} = \text{hit.pos} \times \text{VOXELS\_PER\_METER} + \frac{\text{texture\_size}}{2.0} $$
   [S1, unofficial]

2. **Calculate UV Coordinates:**
   $$ \text{uv} = \text{glmod}\left( \text{vec2}\left( \text{dot}(\text{hit.normal} \times \text{texture\_coords.yzx}, \text{vec3}(1.0)), \text{dot}(\text{hit.normal} \times \text{texture\_coords.zxy}, \text{vec3}(1.0)) \right), \text{vec2}(1.0) \right) $$
   [S1, unofficial]

3. **Interpolate AO Values:**
   $$ \text{interpolated\_ao\_pweig} = \text{mix}\left( \text{mix}(\text{ao.z}, \text{ao.w}, \text{uv.x}), \text{mix}(\text{ao.y}, \text{ao.x}, \text{uv.x}), \text{uv.y} \right) $$
   [S1, unofficial]

4. **Apply Gamma Correction:**
   $$ \text{voxel\_ao} = \text{pow}(\text{interpolated\_ao\_pweig}, 1.0 / 3.0) $$
   [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_uv_unwrap_for_ao(hit_pos, hit_normal, voxels_per_meter, texture_size, ao):
    """Computes AO value for a voxel surface intersection [S1, unofficial]."""
    texture_coords = hit_pos * voxels_per_meter + texture_size / 2.0
    
    # glmod(x, 1.0) is equivalent to fract(x) for positive x, implemented as x - floor(x)
    uv_x = (hit_normal.x * texture_coords.y + hit_normal.y * texture_coords.z + hit_normal.z * texture_coords.x) - math.floor(hit_normal.x * texture_coords.y + hit_normal.y * texture_coords.z + hit_normal.z * texture_coords.x)
    uv_y = (hit_normal.x * texture_coords.z + hit_normal.y * texture_coords.x + hit_normal.z * texture_coords.y) - math.floor(hit_normal.x * texture_coords.z + hit_normal.y * texture_coords.x + hit_normal.z * texture_coords.y)
    
    # mix(a, b, t) = a * (1-t) + b * t
    mix_zw = ao.z * (1.0 - uv_x) + ao.w * uv_x
    mix_yx = ao.y * (1.0 - uv_x) + ao.x * uv_x
    interpolated_ao_pweig = mix_zw * (1.0 - uv_y) + mix_yx * uv_y
    
    voxel_ao = pow(interpolated_ao_pweig, 1.0 / 3.0)
    return voxel_ao
```

**Parameters:**
- `VOXELS_PER_METER`: Scene-dependent density. Not given in the sources.
- `texture_size`: Atlas resolution. Not given in the sources.
- Gamma exponent: Fixed at $1/3.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Input:** If `hit.normal` is zero, the dot products yield zero, resulting in `uv = (0, 0)` [G].
- **Precision & Boundaries:** Floating-point precision in `texture_coords` may cause UV jitter at large coordinates; the modulo operation wraps UVs to $[0, 1)$ but may cause discontinuities at integer boundaries without appropriate texture filtering [G].

## Subtopics

### [Voxel Face Texture Coordinate Unwrapping](14779-voxel-face-texture-coordinate-unwrapping.md)
Computes 2D texture coordinates for a voxel/cube grid based on vertex position and normal, handling face selection and coordinate mapping. It maps world-space vertices to a tiled texture atlas by determining which block face a vertex lies on and unwrapping its local offset into UV space. Chosen when explicit face-based UV mapping is required rather than normal-based projection [G].

## Operating characteristics
**Time Complexity:** $O(1)$ per fragment [G]. The method performs a constant number of arithmetic operations [G].
**Memory Complexity:** $O(1)$ auxiliary memory [G]. Requires storage for `texture_coords`, `uv`, and `interpolated_ao_pweig` [G].
**Measured Performance:** Not given in the sources.
**Scaling:** Linear with respect to the number of fragments processed, as each fragment executes the same constant-time projection and interpolation pipeline [G].
**Strengths:** Deterministic projection based on surface normal and simple arithmetic operations suitable for GPU shaders [G].
**Limitations:** Relies on pre-computed AO values at voxel corners/faces [S1, unofficial].
**When to Use:** Rendering voxel-based scenes with pre-computed AO data where consistent texture mapping across boundaries is required [G].
**When Not to Use:** High-fidelity, non-deterministic UV parameterization or dynamic per-frame AO computation without pre-computation [G].

## Background
Origin and history: Not given in the sources.
Usage: It is used to render voxel data with ambient occlusion effects by leveraging the discrete nature of voxel grids to simplify UV unwrapping through normal-based projection [S1, unofficial].

## Sources
[S1] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)
