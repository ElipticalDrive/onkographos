# Ambient Occlusion Specific Distance Function

Also called: Distance function for a cube sized 3D texture (AO variant), Distance function for a cube sized 3D texture. Version for ambient occlusion

## Overview
This method is a specialized distance function for a cube-sized 3D texture designed to mitigate artifacts in ambient occlusion (AO) calculations caused by the texture's bounding shell [S1, unofficial]. While the standard distance function returns the distance to the outer boundary for points outside the texture volume, this variant returns a constant step size $\Delta t$ [S1, unofficial]. This prevents the bounding "red box" from contributing to the occlusion result, which otherwise causes visible artifacts on surfaces like the bunny's face [S1, unofficial]. It is used in conjunction with [Bounded 3D Distance Texture Ray Marching](1115-bounded-3d-distance-texture-ray-marching.md) but modifies the boundary handling logic specifically for AO shading [S1, unofficial].

## How it works
**Inputs:**
- Query point $x$ (vec3) [S1, unofficial].
- 3D texture containing signed distance values [S1, unofficial].
- Constant $\Delta t$ (float), passed from the ambient occlusion algorithm to determine the sample point along the ray equation [S1, unofficial].
- Parameters: `textureBoundary` = $(0.5, 0.5, 0.5)$, `textureShell` = $(0.05, 0.05, 0.05)$ [S1, unofficial].

**Outputs:**
- Distance value `res` (float) [S1, unofficial].

**Data Structures:**
- The 3D texture is cube-sized [S1, unofficial].
- `textureBoundary` and `textureShell` are constant vectors initialized to $(0.5, 0.5, 0.5)$ and $(0.05, 0.05, 0.05)$ respectively [S1, unofficial].

**Steps:**
1. Compute the component-wise absolute value of the query point: $|x|$ [S1, unofficial].
2. Calculate the distance vector $d_i$ using the formula:
   $$ d_i = |x| - \text{textureBoundary} + \text{textureShell} $$
   This computes the component-wise difference adjusted by the shell offset [S1, unofficial].
3. Determine if the point $x$ is inside the inner valid region (the "green box") by computing:
   $$ c = \max(d_{ix}, \max(d_{iy}, d_{iz})) $$
4. If $c < 0$, the point is inside the inner valid region:
   - Adjust the coordinates to map back to the texture space: $x = x + \text{textureBoundary}$ [S1, unofficial].
   - Lookup the distance value from the 3D texture: `res` = `lookupTexture(texture, x)` [S1, unofficial].
5. If $c \ge 0$ (point is outside the inner valid region):
   - Return the constant $\Delta t$: `res` = $\Delta t$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lookup_texture(texture, coords):
    # Clamp coordinates to [0, 1] and sample nearest neighbor [G]
    x = max(0.0, min(1.0, coords[0]))
    y = max(0.0, min(1.0, coords[1]))
    z = max(0.0, min(1.0, coords[2]))
    return texture[int(x)][int(y)][int(z)]

def distance_function_ao(x, texture, delta_t):
    texture_boundary = (0.5, 0.5, 0.5)
    texture_shell = (0.05, 0.05, 0.05)
    abs_x = (abs(x[0]), abs(x[1]), abs(x[2]))
    di = (
        abs_x[0] - texture_boundary[0] + texture_shell[0],
        abs_x[1] - texture_boundary[1] + texture_shell[1],
        abs_x[2] - texture_boundary[2] + texture_shell[2]
    )
    c = max(di[0], max(di[1], di[2]))
    if c < 0:
        adjusted_x = (x[0] + texture_boundary[0], x[1] + texture_boundary[1], x[2] + texture_boundary[2])
        res = lookup_texture(texture, adjusted_x)
    else:
        res = delta_t
    return res
```

**Edge Cases and Pitfalls:**
- Using the standard distance function (Algorithm 4.1) for ambient occlusion causes the bounding red box to contribute to the occlusion result, leading to artifacts on the bunny's face [S1, unofficial].
- The mesh must be closed (holes filled) before conversion to a 3D distance texture to ensure correct representation [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method originates from work on GPU ray marching for ambient occlusion using the GEL (GEometry and Linear algebra) framework [S1, unofficial]. It addresses specific artifacts observed when rendering the Stanford Bunny mesh, where the standard distance function caused incorrect occlusion near the texture boundaries [S1, unofficial]. The approach modifies the distance function $f(x)$ used in the ambient occlusion algorithm (Algorithm 3.4) to use $f_{BA}(x)$ instead of $f_B(x)$, while keeping the sphere tracing algorithm unchanged [S1, unofficial].

## Sources
[S1] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
