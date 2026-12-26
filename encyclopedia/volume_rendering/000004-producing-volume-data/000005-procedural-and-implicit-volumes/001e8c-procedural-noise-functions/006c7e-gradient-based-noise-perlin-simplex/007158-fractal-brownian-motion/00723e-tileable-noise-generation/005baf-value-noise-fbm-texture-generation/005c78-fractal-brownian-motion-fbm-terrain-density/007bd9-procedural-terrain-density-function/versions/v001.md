# Procedural Terrain Density Function

Also called: Marching Cubes Density Shader, sdTerrain

## Overview
The Procedural Terrain Density Function is a Signed Distance Function (SDF) designed to generate complex, infinite procedural terrain for real-time Marching Cubes mesh generation. It solves the problem of creating visually rich, varied landscapes—including layered noise relief, terraces, canyons, flared stone pillars, and caves—within a single, continuous density field. Unlike standard Fractal Brownian Motion (FBM) terrain density which primarily sums noise octaves, this method combines domain warping, geometric primitives (pillars), and boolean SDF operations (smooth unions/subtractions) to introduce structural variety and specific geological features [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 3D position vector $p = (x, y, z)$ in world space.
- Output: A scalar signed distance value $d$. Positive values indicate outside the terrain, negative values inside.

**Data Structures**
The method relies on standard floating-point arithmetic and 3D noise functions. No complex data structures are required; all state is derived from the input coordinate $p$ and static constants.

**Noise Functions**
The implementation uses two noise primitives, assumed to be available from the parent articles:
1.  `noise3(v)`: A single-point 3D noise function returning a value in $[-1, 1]$ or $[0, 1]$ (normalized in the code context).
2.  `fbm3(v, octaves)`: A 3D Fractal Brownian Motion function summing `octaves` layers of noise with increasing frequency and decreasing amplitude.

**Step-by-Step Method**

1.  **Domain Warping**:
    Calculate a warp vector to distort the input space.
    $$ w_p = p \cdot k_{\text{WarpFreq}} $$
    Compute three FBM noise values for the X, Y, and Z components of the warp using specific seed offsets:
    $$ w_x = \text{fbm3}(w_p + (3.1, 7.7, 1.3), 2) $$
    $$ w_y = \text{fbm3}(w_p + (9.2, 1.4, 5.5), 2) $$
    $$ w_z = \text{fbm3}(w_p + (5.5, 2.2, 8.1), 2) $$
    $$ w = (w_x, w_y, w_z) $$
    Displace the position:
    $$ q = p + w \cdot k_{\text{WarpAmp}} $$

2.  **Terrace Generation**:
    Create a mask based on horizontal noise to determine where terracing applies:
    $$ m = \text{smoothstep}(-0.1, 0.35, \text{fbm3}((q_x, 1.7, q_z) \cdot 0.004, 2)) $$
    Calculate the stepped Y coordinate:
    $$ t_y = \frac{q_y}{k_{\text{TerraceHeight}}} $$
    $$ t_{\text{step}} = k_{\text{TerraceHeight}} \cdot \left( \lfloor t_y \rfloor + \text{smoothstep}(0.62, 0.95, \text{frac}(t_y)) \right) $$
    Interpolate the Y coordinate:
    $$ q_y = \text{lerp}(q_y, t_{\text{step}}, k_{\text{TerraceStrength}} \cdot m) $$

3.  **Relief Calculation**:
    Apply vertical squash to the noise coordinates to flatten vertical features:
    $$ s = (1.0, k_{\text{VerticalSquash}}, 1.0) $$
    Compute the total relief by summing three noise layers:
    $$ r = k_{\text{ReliefAmp}} \cdot \text{fbm3}(q \cdot s \cdot k_{\text{ReliefFreq}}, 3) + k_{\text{DetailAmp}} \cdot \text{fbm3}(q \cdot s \cdot k_{\text{DetailFreq}}, 2) + k_{\text{GrainAmp}} \cdot \text{noise3}(q \cdot k_{\text{GrainFreq}}) $$

4.  **Base Terrain SDF**:
    Establish the initial distance field relative to the ground level:
    $$ d = q_y - k_{\text{GroundLevel}} - r $$

5.  **Canyon Carving**:
    Generate canyon noise based on horizontal position:
    $$ n = \text{fbm3}((q_x, 5.5, q_z) \cdot k_{\text{CanyonFreq}}, 3) $$
    Calculate canyon influence factor:
    $$ c = 1.0 - \text{smoothstep}(0.0, k_{\text{CanyonWidth}}, |n|) $$
    Apply canyon depth, modulated by the relief height to ensure canyons only form in significant terrain features:
    $$ d += k_{\text{CanyonDepth}} \cdot c \cdot \text{smoothstep}(-0.2, 0.3, \frac{r}{k_{\text{ReliefAmp}}} + 0.2) $$

6.  **Pillar Addition**:
    Compute the SDF for procedural pillars and smooth union with the terrain:
    $$ d = \text{opSmoothUnion}(d, \text{sdPillars}(p), 6.0) $$
    *Note: `sdPillars` is defined below.*

7.  **Floor Carving**:
    Subtract a flat floor volume below a certain level:
    $$ d -= \text{saturate}\left(\frac{k_{\text{FloorLevel}} - p_y}{20.0}\right) \cdot 80.0 $$
    Where $\text{saturate}(x) = \max(0.0, \min(1.0, x))$.

8.  **Cave Carving**:
    Generate tube-like cave structures using 2D FBM mapped to 3D space:
    $$ c_q = p \cdot k_{\text{CaveFreq}} $$
    $$ t_{\text{tube}} = \left\| \left( \text{fbm3}(c_q + (17.0, 3.0, 29.0), 2), \text{fbm3}(c_q + (71.0, 41.0, 5.0), 2) \right) \right\| \cdot 45.0 $$
    Calculate cave SDF with noise perturbation:
    $$ c_{\text{ave}} = t_{\text{tube}} - k_{\text{CaveRadius}} - 1.6 \cdot \text{noise3}(p \cdot 0.11) $$
    Adjust cave radius based on Y-depth (caves widen/shrink at specific depths):
    $$ c_{\text{ave}} += (1.0 - \text{smoothstep}(-62.0, -44.0, p_y)) \cdot 30.0 $$
    Perform smooth subtraction:
    $$ d = \text{opSmoothSubtraction}(d, c_{\text{ave}}, 2.5) $$

**Sub-functions**

**sdPillars(p)**:
1.  Determine grid cell: $cell = \lfloor p_{xz} / k_{\text{PillarCell}} \rfloor$.
2.  Generate pseudo-random height vector $h$ using a PCG3D hash:
    $$ h = \text{pcg3d}(\text{uint3}(\text{int3}(\text{int}(cell_x), 7, \text{int}(cell_y)))) \cdot \frac{1.0}{4294967295.0} $$
3.  If $h_x > k_{\text{PillarChance}}$, return $1000.0$ (no pillar).
4.  Calculate pillar center:
    $$ center = (cell + 0.3 + 0.4 \cdot h_{yz}) \cdot k_{\text{PillarCell}} $$
5.  Calculate pillar height:
    $$ height = k_{\text{PillarHalfHeight}} \cdot (0.45 + 0.55 \cdot h_z) $$
6.  Calculate pillar radius with noise variation:
    $$ radius = (3.0 + 4.0 \cdot h_y) \cdot (1.0 + 0.35 \cdot \text{noise3}(p \cdot 0.12)) $$
7.  Calculate local position relative to pillar base (buried 24 units under ground):
    $$ local = (p_x - center_x, p_y - k_{\text{GroundLevel}} + 24.0 - height, p_z - center_y) $$
8.  Calculate flare factor (expanding base):
    $$ flare = 1.0 + 1.6 \cdot \exp(-\max(p_y - k_{\text{GroundLevel}} + 24.0, 0.0) \cdot 0.06) $$
9.  Return scaled capped cylinder SDF:
    $$ \text{sdCappedCylinder}(local, height, radius \cdot flare) \cdot 0.7 $$

**sdCappedCylinder(local, height, radius)**:
Defined as `sdCylinder2` in the source:
$$ \text{sdCylinder2}(p, c) = \text{opIntersection}(\|p_{xz} - c_{xy}\| - c_z, |p_y| - c_y) $$
Where $c = (center_{xy}, radius, half\_height)$.

**SDF Primitives**:
-   `opSmoothUnion(a, b, k)`: $-\frac{\ln(e^{-k a} + e^{-k b})}{k}$
-   `opSmoothSubtraction(a, b, k)`: Not explicitly defined in the snippet, but logically the inverse of union for subtraction, typically implemented as `opSmoothUnion(a, -b, k)` or similar smooth min/max variants. The source uses `opSmoothSubtraction` with arguments `(d, cave, 2.5)`. Given `opSmoothUnion` is defined, and standard SDF subtraction is `max(a, -b)`, the smooth version is likely `-opSmoothUnion(-a, b, k)` or equivalent. However, the source code snippet does not provide the implementation of `opSmoothSubtraction`. [G] Based on standard SDF practices and the presence of `opSmoothUnion`, `opSmoothSubtraction(a, b, k)` is implemented as `-opSmoothUnion(-a, b, k)`.
-   `smoothstep(edge0, edge1, x)`: Standard GLSL smoothstep.
-   `frac(x)`: $x - \lfloor x \rfloor$.
-   `saturate(x)`: $\max(0.0, \min(1.0, x))$.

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
-   **Precision**: The use of `exp` in `opSmoothUnion` can lead to overflow if $k \cdot a$ or $k \cdot b$ is large and negative. Standard implementations often clamp inputs or use logarithmic sum-exp tricks, but the source uses the direct formula [S1, unofficial].
-   **Pillar Grid**: Pillars are placed on a grid defined by `kPillarCell`. Neighboring cells are independent; no neighbor lookup is performed, which prevents artifacts at cell boundaries but may cause discontinuities if the grid alignment is not considered in the camera path.
-   **Cave Depth**: The cave adjustment `(1.0 - smoothstep(-62.0, -44.0, p.y)) * 30.0` creates a specific depth band where caves are affected. Outside this band, the term is 0 or 30, altering the cave radius significantly.

## Operating characteristics
-   **Time Complexity**: $O(1)$ per sample. The function evaluates a fixed number of noise octaves (2-3 per call) and basic arithmetic operations. The cost is dominated by the noise function evaluation.
-   **Memory Complexity**: $O(1)$. No auxiliary data structures are allocated.
-   **Performance**: Suitable for real-time rendering on GPUs (e.g., in compute shaders or fragment shaders for Marching Cubes). The source implementation is part of an infinite grid streaming system using dynamic chunk recycling [S1, unofficial].
-   **Strengths**: Generates highly detailed, varied terrain with minimal memory overhead. Combines organic noise with structured geometry (pillars, terraces) for visual interest.
-   **Limitations**: The SDF is only approximate due to the smooth unions/subtractions and noise perturbations. Not suitable for precise collision detection requiring exact distances. The "infinite" nature relies on the periodicity or lack of boundary conditions in the noise functions.

## Background
The Procedural Terrain Density Function was developed as part of the "aer" project by tcoppex, specifically for an upgraded Marching Cubes sample (Sample 14) that transitioned from a static single-chunk view to an infinite, real-time procedural world streamed around a free-fly camera. It was introduced in a pull request (PR #40) to the `tcoppex/aer` GitHub repository. The method is designed to work with compute-driven Marching Cubes mesh generation.

## Sources
[S1] [MarchingCubes] Update density function shaders. [MarchingCubes] Update density function shaders., https://github.com/tcoppex/aer/pull/40/commits/ffbf2ed59faa81ebf9a631ac9b1c8a69cd499054, fetched 2026-11-08 (unofficial)
