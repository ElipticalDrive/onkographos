# Procedural Terrain Density Function

Also called: Marching Cubes Density Shader, sdTerrain

## Overview
The Procedural Terrain Density Function is a Signed Distance Function (SDF) for procedural terrain generation used as the density field for Marching Cubes, featuring layered FBM noise, domain warping, terraces, canyons, flared stone pillars, and caves [S1, unofficial]. It generates complex, infinite procedural terrain for real-time mesh generation by combining domain warping, geometric primitives, and boolean SDF operations to introduce structural variety [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 3D position vector $p = (x, y, z)$ in world space.
- Output: A scalar signed distance value $d$. Positive values indicate outside the terrain, negative values inside [G].

**Data Structures**
No complex data structures are required; all state is derived from the input coordinate $p$ and static constants [S1, unofficial].

**Noise Functions**
The implementation relies on two noise primitives assumed from parent articles: `noise3(v)` for single-point evaluation and `fbm3(v, octaves)` for multi-octave fractal Brownian motion [G].

**Step-by-Step Method**

1.  **Domain Warping**: Calculate warp vector $w_p = p \cdot k_{\text{WarpFreq}}$ [S1, unofficial]. Compute 3D FBM noise for X, Y, Z components using `fbm3` with 2 octaves and specific seed offsets $(3.1, 7.7, 1.3)$, $(9.2, 1.4, 5.5)$, $(5.5, 2.2, 8.1)$ [S1, unofficial]. Displace position $q = p + w \cdot k_{\text{WarpAmp}}$ [S1, unofficial].
2.  **Terrace Generation**: Calculate mask $m = \text{smoothstep}(-0.1, 0.35, \text{fbm3}((q_x, 1.7, q_z) \cdot 0.004, 2))$ [S1, unofficial]. Compute stepped Y $t_y = q_y / k_{\text{TerraceHeight}}$, $t_{\text{step}} = k_{\text{TerraceHeight}} \cdot (\lfloor t_y \rfloor + \text{smoothstep}(0.62, 0.95, \text{frac}(t_y)))$ [S1, unofficial]. Interpolate Y: $q_y = \text{lerp}(q_y, t_{\text{step}}, k_{\text{TerraceStrength}} \cdot m)$ [S1, unofficial].
3.  **Relief Calculation**: Apply vertical squash $s = (1.0, k_{\text{VerticalSquash}}, 1.0)$ [S1, unofficial]. Calculate relief $r = k_{\text{ReliefAmp}} \cdot \text{fbm3}(q \cdot s \cdot k_{\text{ReliefFreq}}, 3) + k_{\text{DetailAmp}} \cdot \text{fbm3}(q \cdot s \cdot k_{\text{DetailFreq}}, 2) + k_{\text{GrainAmp}} \cdot \text{noise3}(q \cdot k_{\text{GrainFreq}})$ [S1, unofficial].
4.  **Base Terrain SDF**: Establish the initial distance field relative to the ground level: $d = q_y - k_{\text{GroundLevel}} - r$ [S1, unofficial].
5.  **Canyon Carving**: Generate canyon noise $n = \text{fbm3}((q_x, 5.5, q_z) \cdot k_{\text{CanyonFreq}}, 3)$ [S1, unofficial]. Calculate canyon factor $c = 1.0 - \text{smoothstep}(0.0, k_{\text{CanyonWidth}}, |n|)$ [S1, unofficial]. Add to SDF: $d += k_{\text{CanyonDepth}} \cdot c \cdot \text{smoothstep}(-0.2, 0.3, r / k_{\text{ReliefAmp}} + 0.2)$ [S1, unofficial].
6.  **Pillar Addition**: Compute `sdPillars(p)` and smooth union with $d$ using `opSmoothUnion(d, sdPillars(p), 6.0)` [S1, unofficial].
7.  **Floor Carving**: Subtract floor volume $d -= \text{saturate}((k_{\text{FloorLevel}} - p_y) / 20.0) \cdot 80.0$, where $\text{saturate}(x) = \max(0.0, \min(1.0, x))$ [G].
8.  **Cave Carving**: Compute tube SDF $t_{\text{tube}} = \|(\text{fbm3}(c_q + (17.0, 3.0, 29.0), 2), \text{fbm3}(c_q + (71.0, 41.0, 5.0), 2))\| \cdot 45.0$ where $c_q = p \cdot k_{\text{CaveFreq}}$ [S1, unofficial]. Calculate cave SDF $c_{\text{ave}} = t_{\text{tube}} - k_{\text{CaveRadius}} - 1.6 \cdot \text{noise3}(p \cdot 0.11)$ [S1, unofficial]. Adjust cave for Y depth $c_{\text{ave}} += (1.0 - \text{smoothstep}(-62.0, -44.0, p_y)) \cdot 30.0$ [S1, unofficial]. Perform smooth subtraction $d = \text{opSmoothSubtraction}(d, c_{\text{ave}}, 2.5)$ [S1, unofficial].

**Sub-functions**

**sdPillars(p)**:
1.  Determine grid cell: $cell = \lfloor p_{xz} / k_{\text{PillarCell}} \rfloor$ [S1, unofficial].
2.  Generate pseudo-random height vector $h$ using a PCG3D hash: $h = \text{pcg3d}(\text{uint3}(\text{int3}(\text{int}(cell_x), 7, \text{int}(cell_y)))) \cdot \frac{1.0}{4294967295.0}$ [S1, unofficial].
3.  If $h_x > k_{\text{PillarChance}}$, return $1000.0$ (no pillar) [S1, unofficial].
4.  Calculate pillar center: $center = (cell + 0.3 + 0.4 \cdot h_{yz}) \cdot k_{\text{PillarCell}}$ [S1, unofficial].
5.  Calculate pillar height: $height = k_{\text{PillarHalfHeight}} \cdot (0.45 + 0.55 \cdot h_z)$ [S1, unofficial].
6.  Calculate pillar radius with noise variation: $radius = (3.0 + 4.0 \cdot h_y) \cdot (1.0 + 0.35 \cdot \text{noise3}(p \cdot 0.12))$ [S1, unofficial].
7.  Calculate local position relative to pillar base (buried 24 units under ground): $local = (p_x - center_x, p_y - k_{\text{GroundLevel}} + 24.0 - height, p_z - center_y)$ [S1, unofficial].
8.  Calculate flare factor (expanding base): $flare = 1.0 + 1.6 \cdot \exp(-\max(p_y - k_{\text{GroundLevel}} + 24.0, 0.0) \cdot 0.06)$ [S1, unofficial].
9.  Return scaled capped cylinder SDF: $\text{sdCappedCylinder}(local, height, radius \cdot flare) \cdot 0.7$ [S1, unofficial].

**sdCappedCylinder(local, height, radius)**:
Defined as `sdCylinder2` in the source: $\text{sdCylinder2}(p, c) = \text{opIntersection}(\|p_{xz} - c_{xy}\| - c_z, |p_y| - c_y)$, where $c = (center_{xy}, radius, half\_height)$ [S1, unofficial].

**SDF Primitives**:
- `opSmoothUnion(a, b, k)`: $-\frac{\ln(e^{-k a} + e^{-k b})}{k}$ [S1, unofficial].
- `opSmoothSubtraction(a, b, k)`: Not given in the sources. Standard SDF subtraction is $\max(a, -b)$, so the smooth version is typically $-\text{opSmoothUnion}(-a, b, k)$ [G]. The source uses `opSmoothSubtraction(d, cave, 2.5)` [S1, unofficial].
- `smoothstep(edge0, edge1, x)`: Standard GLSL smoothstep [G].
- `frac(x)`: $x - \lfloor x \rfloor$ [G].
- `saturate(x)`: $\max(0.0, \min(1.0, x))$ [G].

**Parameters**

| Parameter | Type | Value | Description |
| :--- | :--- | :--- | :--- |
| $k_{\text{GroundLevel}}$ | float | 8.0 | Base Y-level of the terrain. |
| $k_{\text{ReliefFreq}}$ | float | 0.0065 | Base frequency for main relief FBM. |
| $k_{\text{ReliefAmp}}$ | float | 36.0 | Base amplitude for main relief FBM. |
| $k_{\text{DetailFreq}}$ | float | 0.052 | Frequency for detail FBM layer. |
| $k_{\text{DetailAmp}}$ | float | 6.5 | Amplitude for detail FBM layer. |
| $k_{\text{GrainFreq}}$ | float | 0.31 | Frequency for grain noise layer. |
| $k_{\text{GrainAmp}}$ | float | 0.9 | Amplitude for grain noise layer. |
| $k_{\text{VerticalSquash}}$ | float | 0.75 | Squash factor for Y-axis in noise coords. |
| $k_{\text{WarpFreq}}$ | float | 0.006 | Frequency for domain warping noise. |
| $k_{\text{WarpAmp}}$ | float3 | (24.0, 9.0, 24.0) | Amplitude vector for domain warping. |
| $k_{\text{TerraceHeight}}$ | float | 13.0 | Height of individual terrace steps. |
| $k_{\text{TerraceStrength}}$ | float | 0.7 | Blending strength for terraces. |
| $k_{\text{CanyonFreq}}$ | float | 0.0036 | Frequency for canyon noise. |
| $k_{\text{CanyonWidth}}$ | float | 0.085 | Width threshold for canyon formation. |
| $k_{\text{CanyonDepth}}$ | float | 26.0 | Depth added to SDF for canyons. |
| $k_{\text{PillarCell}}$ | float | 96.0 | Grid cell size for pillar placement. |
| $k_{\text{PillarChance}}$ | float | 0.42 | Probability threshold for pillar spawn. |
| $k_{\text{PillarHalfHeight}}$ | float | 44.0 | Half-height parameter for pillars. |
| $k_{\text{CaveFreq}}$ | float | 0.022 | Frequency for cave tube generation. |
| $k_{\text{CaveRadius}}$ | float | 4.5 | Base radius for cave tubes. |
| $k_{\text{FloorLevel}}$ | float | -30.0 | Level below which floor is carved. |

**Edge Cases and Pitfalls**
- **Precision**: The use of `exp` in `opSmoothUnion` can lead to overflow if $k \cdot a$ or $k \cdot b$ is large and negative [G].
- **Pillar Grid**: Pillars are placed on a grid defined by `kPillarCell` [S1, unofficial]. Neighboring cells are independent; no neighbor lookup is performed, which prevents artifacts at cell boundaries [S1, unofficial].
- **Cave Depth**: The cave adjustment `(1.0 - smoothstep(-62.0, -44.0, p.y)) * 30.0` creates a specific depth band where caves are affected [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def op_smooth_union(a, b, k):
    return -math.log(math.exp(-k * a) + math.exp(-k * b)) / k

def op_smooth_subtraction(a, b, k):
    # Not given in the sources. Standard SDF subtraction is max(a, -b).
    return -op_smooth_union(-a, b, k)

def op_intersection(a, b):
    return max(a, b)

def sd_cylinder2(p, c):
    # c = (center_xy_x, center_xy_y, radius, half_height)
    return op_intersection(math.sqrt((p[0] - c[0])**2 + (p[2] - c[1])**2) - c[2], abs(p[1]) - c[3])

def sd_pillars(p, kPillarCell, kPillarChance, kPillarHalfHeight, kGroundLevel, noise3_fn):
    cell_x = math.floor(p[0] / kPillarCell)
    cell_y = math.floor(p[2] / kPillarCell)
    # pcg3d is a standard 3D hash function [G]
    h = pcg3d(cell_x, 7, cell_y) * (1.0 / 4294967295.0)
    if h[0] > kPillarChance:
        return 1000.0
    center_x = (cell_x + 0.3 + 0.4 * h[1]) * kPillarCell
    center_y = (cell_y + 0.3 + 0.4 * h[2]) * kPillarCell
    height = kPillarHalfHeight * (0.45 + 0.55 * h[2])
    radius = (3.0 + 4.0 * h[1]) * (1.0 + 0.35 * noise3_fn(p))
    local = (p[0] - center_x, p[1] - kGroundLevel + 24.0 - height, p[2] - center_y)
    flare = 1.0 + 1.6 * math.exp(-max(p[1] - kGroundLevel + 24.0, 0.0) * 0.06)
    return sd_cylinder2(local, (center_x, center_y, radius * flare, height / 2.0)) * 0.7

def sd_terrain(p, C, noise3_fn, fbm3_fn):
    wp = (p[0] * C.kWarpFreq, p[1] * C.kWarpFreq, p[2] * C.kWarpFreq)
    warp = (
        fbm3_fn((wp[0] + 3.1, wp[1] + 7.7, wp[2] + 1.3), 2),
        fbm3_fn((wp[0] + 9.2, wp[1] + 1.4, wp[2] + 5.5), 2),
        fbm3_fn((wp[0] + 5.5, wp[1] + 2.2, wp[2] + 8.1), 2)
    )
    q = (p[0] + warp[0] * C.kWarpAmp[0], p[1] + warp[1] * C.kWarpAmp[1], p[2] + warp[2] * C.kWarpAmp[2])

    mask = smoothstep(-0.1, 0.35, fbm3_fn((q[0], 1.7, q[2]) * 0.004, 2))
    ty = q[1] / C.kTerraceHeight
    step_val = C.kTerraceHeight * (math.floor(ty) + smoothstep(0.62, 0.95, frac(ty)))
    q = (q[0], lerp(q[1], step_val, C.kTerraceStrength * mask), q[2])

    s = (1.0, C.kVerticalSquash, 1.0)
    relief = (C.kReliefAmp * fbm3_fn((q[0]*s[0]*C.kReliefFreq, q[1]*s[1]*C.kReliefFreq, q[2]*s[2]*C.kReliefFreq), 3) +
              C.kDetailAmp * fbm3_fn((q[0]*s[0]*C.kDetailFreq, q[1]*s[1]*C.kDetailFreq, q[2]*s[2]*C.kDetailFreq), 2) +
              C.kGrainAmp * noise3_fn((q[0]*C.kGrainFreq, q[1]*C.kGrainFreq, q[2]*C.kGrainFreq)))

    d = q[1] - C.kGroundLevel - relief

    n = fbm3_fn((q[0], 5.5, q[2]) * C.kCanyonFreq, 3)
    canyon = 1.0 - smoothstep(0.0, C.kCanyonWidth, abs(n))
    d += C.kCanyonDepth * canyon * smoothstep(-0.2, 0.3, relief / C.kReliefAmp + 0.2)

    d = op_smooth_union(d, sd_pillars(p, C.kPillarCell, C.kPillarChance, C.kPillarHalfHeight, C.kGroundLevel, noise3_fn), 6.0)

    d -= saturate((C.kFloorLevel - p[1]) / 20.0) * 80.0

    cq = (p[0] * C.kCaveFreq, p[1] * C.kCaveFreq, p[2] * C.kCaveFreq)
    tube = math.sqrt(fbm3_fn((cq[0] + 17.0, cq[1] + 3.0, cq[2] + 29.0), 2)**2 + fbm3_fn((cq[0] + 71.0, cq[1] + 41.0, cq[2] + 5.0), 2)**2) * 45.0
    cave = tube - C.kCaveRadius - 1.6 * noise3_fn(p)
    cave += (1.0 - smoothstep(-62.0, -44.0, p[1])) * 30.0
    d = op_smooth_subtraction(d, cave, 2.5)

    return d

def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def frac(x):
    return x - math.floor(x)

def lerp(a, b, t):
    return a + t * (b - a)

def saturate(x):
    return max(0.0, min(1.0, x))

def pcg3d(x, y, z):
    # Placeholder for a standard 3D PCG hash returning a float3 in [0, 1] [G]
    pass
```

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample. The function evaluates a fixed number of noise octaves (2-3 per call) and basic arithmetic operations. The cost is dominated by the noise function evaluation.
- **Memory Complexity**: $O(1)$. No auxiliary data structures are allocated.
- **Performance**: Suitable for real-time rendering on GPUs (e.g., in compute shaders or fragment shaders for Marching Cubes). The source implementation is part of an infinite grid streaming system using dynamic chunk recycling [S1, unofficial].
- **Strengths**: Generates highly detailed, varied terrain with minimal memory overhead. Combines organic noise with structured geometry (pillars, terraces) for visual interest.
- **Limitations**: The SDF is only approximate due to the smooth unions/subtractions and noise perturbations. Not suitable for precise collision detection requiring exact distances. The "infinite" nature relies on the periodicity or lack of boundary conditions in the noise functions.

## Background
The Procedural Terrain Density Function was developed as part of the "aer" project by tcoppex, specifically for an upgraded Marching Cubes sample (Sample 14) that transitioned from a static single-chunk view to an infinite, real-time procedural world streamed around a free-fly camera [S1, unofficial]. It was introduced in a pull request (PR #40) to the `tcoppex/aer` GitHub repository. The method is designed to work with compute-driven Marching Cubes mesh generation.

## Sources
[S1] [MarchingCubes] Update density function shaders. [MarchingCubes] Update density function shaders., https://github.com/tcoppex/aer/pull/40/commits/ffbf2ed59faa81ebf9a631ac9b1c8a69cd499054, fetched 2026-11-08 (unofficial)
