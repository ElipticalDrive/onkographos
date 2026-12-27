# Trilinear Interpolation via Interleaved Fetches

Also called: interleaved trilinear, texture3Dfrom2D trilinear

## Overview
This method performs 3D trilinear interpolation on volume data stored in a 2D texture array or packed format by interleaving texture fetches and mixing operations [S1, unofficial]. It sets itself apart from standard [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md) by reusing intermediate X-axis results before proceeding to Y and Z [S1, unofficial].

## How it works
**Inputs:**
- `p`: The 3D coordinate to sample [S1, unofficial].
- `W, H, D`: Dimensions of the volume grid (width, height, depth) [S1, unofficial].
- `texture3Dfrom2D(uv)`: A helper function that maps a 3D coordinate `uv` to a 2D texture coordinate and fetches a scalar value (e.g., the `.r` channel) from a 2D texture array or packed representation [S1, unofficial].

**Outputs:**
- `float`: The interpolated scalar value at `p` [S1, unofficial].

**Data Structures:**
- The volume is assumed to be stored in a format accessible via `texture3Dfrom2D` [S1, unofficial]. The exact packing is handled by the helper function [S1, unofficial].

**Parameters:**
- `mult`, `g1`, `w3`, `index`: Parameters used in the coordinate mapping formula [S1, unofficial].

**Steps:**
1. **Coordinate Mapping:** Calculate the normalized upper corner coordinate `h1` using the source formula `h1 = mult * ((w3 / g1) + 1.5 + index)` to map from `[-0.5, nrOfVoxels-0.5]` to `[0,1]` [S1, unofficial]. Compute the lower corner `h0 = h1 - 1.0` and the fractional weights `g0 = h1 - h0` [S1, unofficial].
2. **X-Axis Interpolation (Layer 0, Z=0):** Fetch `tex000` at `h0` and `tex100` at `h1.x, h0.y, h0.z` [S1, unofficial]. Interpolate along X using weight `g0.x`: `tex000 = mix(tex100, tex000, g0.x)` [S1, unofficial].
3. **X-Axis Interpolation (Layer 1, Y=1, Z=0):** Fetch `tex010` at `h0.x, h1.y, h0.z` and `tex110` at `h1.x, h1.y, h0.z` [S1, unofficial]. Interpolate along X using weight `g0.x`: `tex010 = mix(tex110, tex010, g0.x)` [S1, unofficial].
4. **Y-Axis Interpolation (Layer 0, Z=0):** Interpolate along Y using weight `g0.y`: `tex000 = mix(tex010, tex000, g0.y)` [S1, unofficial].
5. **X-Axis Interpolation (Layer 0, Z=1):** Fetch `tex001` at `h0.x, h0.y, h1.z` and `tex101` at `h1.x, h0.y, h1.z` [S1, unofficial]. Interpolate along X using weight `g0.x`: `tex001 = mix(tex101, tex001, g0.x)` [S1, unofficial].
6. **X-Axis Interpolation (Layer 1, Z=1):** Fetch `tex011` at `h0.x, h1.y, h1.z` and `tex111` at `h1` [S1, unofficial]. Interpolate along X using weight `g0.x`: `tex011 = mix(tex111, tex011, g0.x)` [S1, unofficial].
7. **Y-Axis Interpolation (Layer 1, Z=1):** Interpolate along Y using weight `g0.y`: `tex001 = mix(tex011, tex001, g0.y)` [S1, unofficial].
8. **Z-Axis Interpolation:** Final interpolation along Z using weight `g0.z`: `return mix(tex001, tex000, g0.z)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mix(a, b, t):
    return a * (1.0 - t) + b * t

def vec3(x, y, z):
    return (x, y, z)

def trilinear_interleaved(p, W, H, D, mult, g1, w3, index, texture3Dfrom2D):
    # Calculate normalized upper corner coordinate h1 [S1, unofficial]
    h1 = mult * ((w3 / g1) + 1.5 + index)
    # Lower corner h0 and fractional weights g0 [S1, unofficial]
    h0 = h1 - 1.0
    g0 = h1 - h0

    # Fetch and mix X for Z=0, Y=0
    tex000 = texture3Dfrom2D(h0)
    tex100 = texture3Dfrom2D(vec3(h1[0], h0[1], h0[2]))
    tex000 = mix(tex100, tex000, g0[0])

    # Fetch and mix X for Z=0, Y=1
    tex010 = texture3Dfrom2D(vec3(h0[0], h1[1], h0[2]))
    tex110 = texture3Dfrom2D(vec3(h1[0], h1[1], h0[2]))
    tex010 = mix(tex110, tex010, g0[0])

    # Mix Y for Z=0
    tex000 = mix(tex010, tex000, g0[1])

    # Fetch and mix X for Z=1, Y=0
    tex001 = texture3Dfrom2D(vec3(h0[0], h0[1], h1[2]))
    tex101 = texture3Dfrom2D(vec3(h1[0], h0[1], h1[2]))
    tex001 = mix(tex101, tex001, g0[0])

    # Fetch and mix X for Z=1, Y=1
    tex011 = texture3Dfrom2D(vec3(h0[0], h1[1], h1[2]))
    tex111 = texture3Dfrom2D(h1)
    tex011 = mix(tex111, tex011, g0[0])

    # Mix Y for Z=1
    tex001 = mix(tex011, tex001, g0[1])

    # Mix Z
    return mix(tex001, tex000, g0[2])
```

**Edge Cases and Pitfalls:**
- Boundary handling is delegated to `texture3Dfrom2D` [S1, unofficial].
- The coordinate mapping formula maps from `[-0.5, nrOfVoxels-0.5]` to `[0,1]` [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, requiring exactly 8 texture fetches and 6 mix operations [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory [S1, unofficial].
- **Performance:** The method reduces texture lookups and improves stability through interleaved fetch and mix operations [S1, unofficial].
- **Strengths:** The interleaved structure minimizes redundant sampling [S1, unofficial].
- **Limitations:** Performance depends on the `texture3Dfrom2D` implementation [S1, unofficial].

## Background
This method originates from a WebGL volume rendering implementation [S1, unofficial]. It is designed to work with 2D texture arrays or packed 2D textures to simulate 3D texture lookups [S1, unofficial].

## Sources
[S1] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
