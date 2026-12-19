# Worley Noise

Also called: Cellular Noise, Cellular Worley noise, F1 Noise, Voronoi F1 distance noise, Voronoi Noise, Voronoï F1 distance noise

## Overview
Worley noise is a procedural noise function that generates cellular patterns by computing the distance from a query point to the nearest randomly scattered feature points [S1, S8]. It solves the problem of creating textures with sharp, distinct boundaries and internal detail, such as rock, brick, crater, or skin patterns, which are difficult to achieve with smooth gradient-based noises like Perlin [S2, S10, unofficial]. Unlike its siblings, it relies on spatial proximity to discrete points rather than interpolation of lattice gradients, resulting in faceted, Voronoi-like structures [S2, S10, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A query position $\mathbf{p} = (x, y, z)$ in continuous space [S11, unofficial].
- Output: A scalar noise value, typically the distance to the nearest feature point ($F_1$) or a combination of distances to the $n$-nearest points [S2, S4, unofficial].

**Data Structures:**
Feature points are organized in a grid of cells to optimize search. Each cell contains one or more randomly placed feature points [S7, unofficial].
- **Cell Grid:** The space is divided into integer grid cells. The query point's cell is determined by $\lfloor \mathbf{p} \rfloor$ [S4, S6, unofficial].
- **Feature Point Storage:** Feature points can be stored in a buffer (e.g., `ComputeBuffer` with stride `sizeof(float) * 3` for 3D) or generated on-the-fly via hashing [S3, S11, unofficial].
- **Distance Array:** To support combinations like $F_2 - F_1$, an array stores distances to the closest points, initialized to infinity [S4, unofficial].

**Algorithm Steps:**
1. **Determine Cell:** Calculate the integer grid cell containing the query point:
   $$ (ix, iy, iz) = (\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor) $$
   $$ (fx, fy, fz) = (x - ix, y - iy, z - iz) $$
   [S6, unofficial]

2. **Search Neighborhood:** Iterate over the $3 \times 3 \times 3$ neighborhood of cells surrounding the query cell. The offsets $(i, j, k)$ range from $-1$ to $1$ [S5, S6, S11, unofficial].
   - For periodic tiling, wrap the neighbor coordinates using the repeat dimensions [S11, unofficial].

3. **Generate/Retrieve Feature Point:** For each neighbor cell $(ix+i, iy+j, iz+k)$, determine the position of its feature point(s).
   - **Hashing Method:** Generate a pseudo-random feature point within the cell using a hash function. A common approach uses a linear congruential or sine-based hash [S6, S12, unofficial]:
     $$ h = \sin((ix+i) \cdot 127.1 + (iy+j) \cdot 311.7 + (iz+k) \cdot 74.7) \cdot 43758.5453 $$
     $$ \mathbf{fp}_{local} = h - \lfloor h \rfloor $$
     The absolute feature point position is:
     $$ \mathbf{fp} = (ix+i, iy+j, iz+k) + \mathbf{fp}_{local} $$
     [S6, S12, unofficial]
   - **Buffer Method:** If precomputed, sample the feature point from a texture or buffer using the cell index [S3, S10, unofficial].

4. **Compute Distance:** Calculate the distance from the query point $\mathbf{p}$ to the feature point $\mathbf{fp}$.
   - **Euclidean Distance:**
     $$ d = \sqrt{(x - fp_x)^2 + (y - fp_y)^2 + (z - fp_z)^2} $$
     [S4, S6, unofficial]
   - **Manhattan Distance:**
     $$ d = |x - fp_x| + |y - fp_y| + |z - fp_z| $$
     [S4, unofficial]
   - **Chebyshev Distance:**
     $$ d = \max(|x - fp_x|, |y - fp_y|, |z - fp_z|) $$
     [S4, unofficial]
   - *Note:* Some implementations use squared Euclidean distance to avoid square roots, but must be consistent with the combination logic [S4, unofficial].

5. **Track Closest Points:** Maintain the distances to the $n$ closest feature points found so far.
   - Initialize $F_1 = \infty, F_2 = \infty$ [S6, unofficial].
   - If $d < F_1$:
     $$ F_2 = F_1 $$
     $$ F_1 = d $$
   - Else if $d < F_2$:
     $$ F_2 = d $$
   [S6, unofficial]

6. **Combine Distances:** Apply the chosen combination method to produce the final noise value [S4, unofficial].
   - **D0 (F1):** Output $F_1$. Creates standard cellular patterns [S4, unofficial].
   - **D1_D0 (F2 - F1):** Output $F_2 - F_1$. Highlights cell edges/boundaries, creating cracked-earth or crystalline effects [S4, S6, unofficial].
   - **D2_D0:** Output $F_3 - F_1$ or similar higher-order combinations [S4, unofficial].

7. **Scale and Clamp:** Multiply by an amplitude parameter and clamp to $[0, 1]$ if necessary [S5, S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def worley_noise(pos: Vector3, seed: int, num_points_per_cell: int = 1) -> float:
    """
    Computes Worley noise (F1 distance) for a 3D position.
    pos: Query point (x, y, z).
    seed: Integer seed for hash generation.
    num_points_per_cell: Number of feature points per cell (default 1).
    Returns: Distance to the nearest feature point.
    """
    # 1. Determine cell and fractional part
    ix, iy, iz = floor(pos)
    fx, fy, fz = pos - Vector3(ix, iy, iz)
    
    min_dist = float('inf')
    
    # 2. Iterate over 3x3x3 neighborhood
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                # 3. Generate feature point for this neighbor cell
                # Using a simple hash function for reproducibility
                cell_x, cell_y, cell_z = ix + i, iy + j, iz + k
                
                # Hash cell coordinates to a random vector in [0, 1]
                # This mimics the hash logic from [S6, S12, unofficial]
                h = sin(cell_x * 127.1 + cell_y * 311.7 + cell_z * 74.7) * 43758.5453
                rx = h - floor(h)
                
                h = sin(cell_x * 269.5 + cell_y * 183.3 + cell_z * 246.1) * 43758.5453
                ry = h - floor(h)
                
                h = sin(cell_x * 113.5 + cell_y * 271.9 + cell_z * 124.6) * 43758.5453
                rz = h - floor(h)
                
                # Feature point is in the cell, offset by the random vector
                fp = Vector3(cell_x + rx, cell_y + ry, cell_z + rz)
                
                # 4. Compute Euclidean distance
                diff = fp - pos
                dist_sq = diff.x**2 + diff.y**2 + diff.z**2
                dist = sqrt(dist_sq)
                
                # 5. Update minimum distance
                if dist < min_dist:
                    min_dist = dist
                    
    return min_dist
```

**Parameters:**
- **Distance Metric:** Euclidean, Manhattan, or Chebyshev [S4, unofficial]. Euclidean is standard for visual fidelity; Manhattan/Chebyshev are faster [S10, unofficial].
- **Combination:** D0 (closest), D1_D0 (edges), D2_D0 [S4, unofficial].
- **Amplitude:** Multiplier for the final distance [S4, unofficial].
- **Frequency/Scale:** Scaling factor applied to coordinates before sampling [S4, unofficial].
- **Repeat:** Periodicity dimensions for tiling [S11, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Squared distance comparisons avoid square roots but require careful handling if combining with linear distances [S4, unofficial].
- **Boundary Conditions:** Periodic tiling requires correct wrapping of neighbor indices [S11, unofficial]. A bug in some implementations uses the same repeat dimension for Y and Z wrapping [S11, unofficial].
- **Typo:** A known implementation error uses `dz * dy` instead of `dz * dz` in 3D Euclidean distance, which must be corrected [S6, unofficial].

## Subtopics

### [Animated Worley Noise Texture Generation](2982-animated-worley-noise-texture-generation.md)
Generates a 2D Worley (Voronoi) noise texture updated per frame via a compute shader to break up smoke silhouettes. It differs from static Worley noise by incorporating a time-based UV offset to create motion, and from 3D procedural volumes by operating on a 2D texture plane, which is then sampled during ray marching.

### [Voronoise](5519-voronoise.md)
Voronoise is a procedural noise function that unifies value noise and Voronoi cellular patterns through a single interpolation parameter. It solves the problem of needing distinct algorithms for continuous noise and cellular textures by providing a smooth transition between the two, controlled by a smoothness parameter. Unlike standard Worley noise which returns only distance metrics, Voronoise returns a scalar value derived from weighted hash contributions, allowing it to mimic value noise at low smoothness and cellular noise at high smoothness.

### Worley Edge Erosion (F2 - F1)
Generates crystalline edge erosion textures for cloud boundary curling by computing the difference between the second nearest neighbor distance (F2) and the nearest neighbor distance (F1) [S6, unofficial]. It initializes $f_1 = 1.0, f_2 = 1.0$, iterates over the $3 \times 3 \times 3$ neighborhood, updates $f_1$ and $f_2$ if a closer point is found, and returns $\max(0.0, \min(1.0, f_2 - f_1))$ [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, as it always checks a fixed $3 \times 3 \times 3$ (27) or $5 \times 5$ (25) neighborhood [S5, S12, unofficial].
- **Memory Complexity:** $O(1)$ if feature points are hashed on-the-fly; $O(N)$ if precomputed in a buffer/texture, where $N$ is the number of cells [S3, S11, unofficial].
- **Performance:** GPU implementations using compute shaders are highly efficient due to parallel evaluation [S3, S7, unofficial]. Hashing avoids memory bandwidth bottlenecks associated with precomputed buffers [S11, unofficial].
- **Strengths:** Sharp, distinct cellular patterns; good for rock, brick, crater, and skin textures [S1][S2, unofficial][S8]. Supports periodic tiling [S11, unofficial].
- **Limitations:** Lacks the smooth, organic variation of Perlin noise; can appear artificial if not combined with other noises [S10, unofficial].
- **When to Use:** When sharp boundaries, facets, or cellular structures are desired [S2, S10, unofficial].
- **When Not to Use:** When smooth, continuous displacement or gradient-based detail is required [S10, unofficial].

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
