# Worley Noise

Also called: Cellular Noise, Cellular Worley noise, F1 Noise, Voronoi F1 distance noise, Voronoi Noise, Voronoï F1 distance noise

## Overview
Worley noise is a procedural noise function that generates cellular patterns by computing the distance from a query point to the nearest randomly scattered feature points [S1, S8]. It solves the problem of creating textures with sharp, distinct boundaries and internal detail, such as rock, brick, crater, or skin patterns, which are difficult to achieve with smooth gradient-based noises like Perlin [S2, S10, unofficial]. Unlike its siblings, it relies on spatial proximity to discrete points rather than interpolation of lattice gradients, resulting in faceted, Voronoi-like structures [S2, S10, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A query position $\mathbf{p} = (x, y, z)$ in continuous space [S11, unofficial].
- Output: A scalar noise value, typically the distance to the nearest feature point ($F_1$) or a combination of distances to the three closest feature points [S2, S4, unofficial].

**Data Structures:**
Feature points are organized in a grid of cells to optimize search [S7, unofficial]. The space is divided into integer grid cells [S4, S6, unofficial]. Feature points can be stored in a buffer (e.g., `ComputeBuffer` with stride `sizeof(float) * 3` for 3D) or generated on-the-fly via hashing [S3, S11, unofficial]. A distance array stores distances to the three closest feature points, initialized to infinity [S4, unofficial].

**Algorithm Steps:**
1. **Determine Cell:** Calculate the integer grid cell containing the query point: $(ix, iy, iz) = (\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor)$ and fractional part $(fx, fy, fz) = (x - ix, y - iy, z - iz)$ [S6, unofficial].
2. **Search Neighborhood:** Iterate over the $3 \times 3 \times 3$ neighborhood of cells surrounding the query cell. Offsets $(i, j, k)$ range from $-1$ to $1$ [S5, S6, S11, unofficial]. For periodic tiling, wrap neighbor coordinates using repeat dimensions [S11, unofficial].
3. **Generate/Retrieve Feature Point:** For each neighbor cell $(ix+i, iy+j, iz+k)$, determine the position of its feature point(s) [S11, unofficial]. Hashing method: Generate a pseudo-random feature point within the cell using a hash function [S6, S12, unofficial]. A common approach computes $h = \sin(((ix+i) \cdot 127.1 + (iy+j) \cdot 311.7 + (iz+k) \cdot 74.7) \% 289.0) \cdot 43758.5453$ and $\mathbf{fp}_{local} = h - \lfloor h \rfloor$ [S6, S12, unofficial]. The absolute feature point position is $\mathbf{fp} = (ix+i, iy+j, iz+k) + \mathbf{fp}_{local}$ [S6, S12, unofficial]. Buffer method: Sample the feature point from a texture or buffer using the cell index [S3, S10, unofficial].
4. **Compute Distance:** Calculate the distance from the query point $\mathbf{p}$ to the feature point $\mathbf{fp}$ [S4, S6, unofficial]. Euclidean distance (squared for comparison): $d = (x - fp_x)^2 + (y - fp_y)^2 + (z - fp_z)^2$ [S4, unofficial]. Manhattan distance: $d = |x - fp_x| + |y - fp_y| + |z - fp_z|$ [S4, unofficial]. Chebyshev distance: $d = \max(|x - fp_x|, |y - fp_y|, |z - fp_z|)$ [S4, unofficial]. [S6, unofficial] notes that implementations must avoid typos like `dz * dy` instead of `dz * dz` [S6, unofficial].
5. **Track Closest Points:** Maintain the distances to the three closest feature points found so far [S4, unofficial]. Initialize $F_1 = \infty, F_2 = \infty$ [S6, unofficial]. If $d < F_1$: $F_2 = F_1, F_1 = d$. Else if $d < F_2$: $F_2 = d$ [S6, unofficial].
6. **Combine Distances:** Apply the chosen combination method to produce the final noise value [S4, unofficial]. D0 (F1): Output $F_1$ for standard cellular patterns [S4, unofficial]. D1_D0 (F2 - F1): Output $F_2 - F_1$ to highlight cell edges or create cracked-earth effects [S4, S6, unofficial]. D2_D0: Higher-order combinations [S4, unofficial].
7. **Scale and Clamp:** Multiply by an amplitude parameter and clamp to $[0, 1]$ if necessary [S5, S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def worley_noise(x, y, z):
    """
    Computes Worley noise (F1 distance) for a 3D position.
    x, y, z: Query point coordinates.
    Returns: Distance to the nearest feature point.
    """
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = x - ix, y - iy, z - iz
    
    f1_sq = float('inf')
    f2_sq = float('inf')
    
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                cx, cy, cz = ix + i, iy + j, iz + k
                
                # Hash cell coordinates to pseudo-random offset in [0, 1] per [S6, unofficial]
                hx = (cx * 127.1 + cy * 311.7 + cz * 74.7) % 289.0
                hx = math.sin(hx) * 43758.5453
                rx = hx - math.floor(hx)
                hy = (cx * 269.5 + cy * 183.3 + cz * 246.1) % 289.0
                hy = math.sin(hy) * 43758.5453
                ry = hy - math.floor(hy)
                hz = (cx * 113.5 + cy * 271.9 + cz * 124.6) % 289.0
                hz = math.sin(hz) * 43758.5453
                rz = hz - math.floor(hz)
                
                fp_x, fp_y, fp_z = cx + rx, cy + ry, cz + rz
                
                dx, dy, dz = fp_x - x, fp_y - y, fp_z - z
                dist_sq = dx*dx + dy*dy + dz*dz
                
                if dist_sq < f1_sq:
                    f2_sq = f1_sq
                    f1_sq = dist_sq
                elif dist_sq < f2_sq:
                    f2_sq = dist_sq
                    
    return math.sqrt(f1_sq)
```

**Parameters:**
- **Distance Metric:** Euclidean, Manhattan, or Chebyshev [S4, unofficial].
- **Combination:** D0 (closest), D1_D0 (edges), D2_D0 [S4, unofficial].
- **Amplitude:** Multiplier applied to the final combined distance value [S4, unofficial].
- **Frequency/Scale:** Scaling factor applied to coordinates before sampling [S4, unofficial].
- **Repeat:** Periodicity dimensions for tiling the noise [S11, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Squared distance comparisons avoid square roots but require careful handling if combining with linear distances [S4, unofficial].
- **Boundary Conditions:** Periodic tiling requires correct wrapping of neighbor indices [S11, unofficial]. A bug in some implementations uses the same repeat dimension for Y and Z wrapping [S11, unofficial].
- **Typo:** A known implementation error uses `dz * dy` instead of `dz * dz` in 3D Euclidean distance, which must be corrected to `dz * dz` [S6, unofficial].

## Subtopics

### [Animated Worley Noise Texture Generation](2982-animated-worley-noise-texture-generation.md)
Generates a 2D Worley (Voronoi) noise texture updated per frame via a compute shader to break up smoke silhouettes. It differs from static Worley noise by incorporating a time-based UV offset to create motion, and from 3D procedural volumes by operating on a 2D texture plane, which is then sampled during ray marching.

### [Voronoise](5519-voronoise.md)
Voronoise is a procedural noise function that unifies value noise and Voronoi cellular patterns through a single interpolation parameter. It solves the problem of needing distinct algorithms for continuous noise and cellular textures by providing a smooth transition between the two, controlled by a smoothness parameter. Unlike standard Worley noise which returns only distance metrics, Voronoise returns a scalar value derived from weighted hash contributions, allowing it to mimic value noise at low smoothness and cellular noise at high smoothness.

### Worley Edge Erosion (F2 - F1)
Generates crystalline edge erosion textures for cloud boundary curling by computing the difference between the second nearest neighbor distance (F2) and the nearest neighbor distance (F1) [S6, unofficial]. It initializes $f_1 = 1.0, f_2 = 1.0$, iterates over the $3 \times 3 \times 3$ neighborhood, updates $f_1$ and $f_2$ if a closer point is found, and returns $\max(0.0, \min(1.0, f_2 - f_1))$ [S6, unofficial].

## Operating characteristics
- **Time Complexity:** Constant per sample due to a fixed neighborhood search [S5, S11, S12, unofficial].
- **Memory Usage:** Constant per sample when points are hashed on-the-fly, or proportional to the cell count for precomputed buffers [S3, S11, unofficial].
- **Performance:** GPU implementations using compute shaders are used for parallel evaluation [S3, S7, unofficial].
- **Strengths:** Sharp, distinct cellular patterns; good for rock, brick, crater, and skin textures [S1][S2, unofficial][S8]. Supports periodic tiling [S11, unofficial].
- **Limitations:** Lacks the smooth, organic variation of Perlin noise; can appear artificial if not combined with other noises [S10, unofficial].
- **When to Use:** When sharp boundaries, facets, or cellular structures are desired [S2, S10, unofficial].
- **When Not to Use:** When smooth, continuous displacement is required, as Worley produces sharp facets rather than smooth gradients [S10, unofficial].

## Background
Worley noise was introduced by Steven Worley in 1996 as a "Cellular Texture Basis Function" [S1][S7, unofficial][S8]. It was designed to generate patterns based on distances to randomly scattered feature points, useful for textures like flagstone, skin, rock, and craters [S1, S8]. The implementation is very similar to sparse convolution noise [S1, S8]. It has been widely adopted in procedural generation for games and demoscene productions, often combined with Perlin noise for complex effects [S10, unofficial].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
[S3] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
[S4] Scrawk/Marching-Cubes, https://github.com/Scrawk/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S5] M4trixStrike/WebGL-Volumetric-clouds, https://github.com/M4trixStrike/WebGL-Volumetric-clouds, fetched 2026-10-27 (unofficial)
[S6] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S7] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
[S8] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S9] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
[S10] Procedural Graphics: Noise, Fractals and Mathematical Art, https://www.mattcurrent.org/procedural-graphics-guide/, fetched 2026-10-27 (unofficial)
[S11] sixthsurge/volume-noise-generator, https://github.com/sixthsurge/volume-noise-generator, fetched 2026-10-27 (unofficial)
[S12] Schokolasbotter/volumetric-smoke-raymarching, https://github.com/Schokolasbotter/volumetric-smoke-raymarching, fetched 2026-10-28 (unofficial)
[S13] Procedural Volumetric Clouds · Jan Wedekind, https://www.wedesoft.de/software/2023/05/03/volumetric-clouds/, fetched 2026-10-28 (unofficial)
