# Value Noise

Also called: Fractal Noise, Grid Noise, Hash-based noise, Linear Value Noise, PRN-based noise, Pseudorandom Noise, Simple Value Noise

## Overview
Value Noise is a procedural noise function that models band-limited white noise by assigning pseudo-random scalar values to integer lattice points and interpolating between them [S1, S2, unofficial][S3]. It solves the problem of generating spatially continuous, deterministic random fields from discrete inputs, serving as the foundational primitive for more complex techniques like Fractal Brownian Motion (FBM) [S1, S4, unofficial]. Unlike its sibling [Simplex Noise](978-simplex-noise.md), which uses a triangular lattice and gradient dot products to achieve isotropy, standard Value Noise uses an axis-aligned grid and scalar interpolation, resulting in visible directionality and anisotropy [S1, unofficial][S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{P}$ with coordinates $(x, y, z)$ (or fewer dimensions) [S1, S2, unofficial][S3].
*   **Output:** A scalar noise value $N(\mathbf{P})$, typically in the range $[0, 1]$ or $[-1, 1]$ depending on the hash function [G].

**Data Structures:**
*   **Hash Function:** A deterministic function mapping integer coordinates to a pseudo-random float [S1, unofficial]. Common implementations use a permutation table or trigonometric functions (e.g., `fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453)`) [S3].
*   **Lattice Points:** The integer coordinates surrounding $\mathbf{P}$ [S1, unofficial]. In 3D, there are 8 corners; in 2D, 4 corners [S1, S2, unofficial].

**Steps:**
1.  **Grid Coordinate Calculation:** Compute the integer lattice coordinates $\mathbf{I} = (\lfloor x \rfloor, \lfloor y \rfloor, \lfloor z \rfloor)$ and the fractional offset $\mathbf{F} = (x - \lfloor x \rfloor, y - \lfloor y \rfloor, z - \lfloor z \rfloor)$ [S1, S2, unofficial][S3].
2.  **Hash Retrieval:** Retrieve the pseudo-random scalar values $H_{ijk}$ for the 8 corners of the unit cube containing $\mathbf{P}$ [S2, unofficial]. The indices are $(I_x+i, I_y+j, I_z+k)$ for $i,j,k \in \{0, 1\}$ [S2, unofficial].
3.  **Smoothing (Fade):** Apply a smoothing function to the fractional coordinates $\mathbf{F}$ to ensure $C^1$ continuity [S3]. The standard smoothstep function is used:
    $$ f(t) = 3t^2 - 2t^3 $$
    Alternatively, the quintic Perlin fade function $f(t) = 6t^5 - 15t^4 + 10t^3$ may be used for higher continuity [G]. The function is applied component-wise to $\mathbf{F}$ [S1, unofficial][S3].
4.  **Interpolation:** Perform trilinear interpolation along the axes using the smoothed fractional coordinates and the hash values $H_{ijk}$ [S1, S2, unofficial][S3].

**Pseudocode (3D):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def value_noise_3d(x, y, z, hash_func):
    # 1. Grid coordinates and fractional parts
    ix = floor(x)
    iy = floor(y)
    iz = floor(z)
    
    fx = x - ix
    fy = y - iy
    fz = z - iz
    
    # 2. Smoothstep (Hermite interpolation)
    # f(t) = 3t^2 - 2t^3
    sx = 3.0 * fx * fx - 2.0 * fx * fx * fx
    sy = 3.0 * fy * fy - 2.0 * fy * fy * fy
    sz = 3.0 * fz * fz - 2.0 * fz * fz * fz
    
    # 3. Retrieve hash values for the 8 corners
    # Indices: (ix+i, iy+j, iz+k)
    h000 = hash_func(ix, iy, iz)
    h100 = hash_func(ix + 1, iy, iz)
    h010 = hash_func(ix, iy + 1, iz)
    h110 = hash_func(ix + 1, iy + 1, iz)
    h001 = hash_func(ix, iy, iz + 1)
    h101 = hash_func(ix + 1, iy, iz + 1)
    h011 = hash_func(ix, iy + 1, iz + 1)
    h111 = hash_func(ix + 1, iy + 1, iz + 1)
    
    # 4. Trilinear Interpolation
    # Interpolate along X axis
    c00 = lerp(h000, h100, sx)
    c10 = lerp(h010, h110, sx)
    c01 = lerp(h001, h101, sx)
    c11 = lerp(h011, h111, sx)
    
    # Interpolate along Y axis
    d0 = lerp(c00, c10, sy)
    d1 = lerp(c01, c11, sy)
    
    # Interpolate along Z axis
    return lerp(d0, d1, sz)

def lerp(a, b, t):
    return a + t * (b - a)
```

**Parameters:**
*   **Persistence:** Controls the amplitude decay of octaves in FBM. Typical value: $0.5$ or $0.25$ [S4, unofficial].
*   **Lacunarity:** Controls the frequency increase of octaves. Typical value: $2.0$. Non-integer values (e.g., $1.93485736$) reduce artifacts [S4, unofficial].
*   **Gain:** Controls amplitude changes between octaves. Typical value: $0.5$. If Gain = $1/\text{Lacunarity}$, it is called "1/f noise" [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Anisotropy:** The axis-aligned grid causes visible directionality (striping) along the axes, making the noise appear unnatural compared to isotropic methods like Simplex Noise [S1, unofficial][S3].
*   **Continuity:** Standard linear interpolation without smoothing results in $C^0$ continuity (visible corners). The smoothstep function is required for $C^1$ continuity [S3].
*   **Periodicity:** Standard value noise is not periodic. Tiling requires specific techniques like [Tiled Value Noise](8293-tiled-value-noise.md) [S1, unofficial].

## Subtopics

### [Derivative FBM (Value Noise)](4943-derivative-fbm-value-noise.md)
Derivative FBM computes the noise value and its analytic spatial derivatives simultaneously during Hermite interpolation. Unlike standard FBM, which sums noise values directly, this method accumulates the gradient magnitude across octaves to modulate each octave's contribution, creating an erosion effect where steep regions contribute less.

### [Tiled Value Noise](8293-tiled-value-noise.md)
Tiled Value Noise is a procedural noise generation method that produces seamless, periodic 3D scalar fields by wrapping the lattice indices of a standard value noise implementation. It solves the problem of visible discontinuities and directional stripe artifacts that occur when standard value noise is tiled or repeated. Unlike standard value noise, which assumes an infinite domain, Tiled Value Noise constrains the signal to a fixed integer period, ensuring that the noise pattern matches perfectly at the boundaries of the tile. It serves as the foundational noise primitive for higher-level techniques such as Fractal Value Noise with Domain Warping, where seamless tiling is required to avoid visible seams in the warped domain [8323-fractal-value-noise-with-domain-warping.md].

### User-constrained Noise
Techniques allowing users to directly specify noise values in the spatial domain, with new random numbers generated to satisfy constraints while preserving noise properties (distribution, non-periodicity, band-pass) [S5]. The process involves specifying coarse-scale values, then generating fine-scale values conditioned on the coarse values (Lewis [Lew87]), or generating new random numbers to satisfy user-specified constraints while maintaining statistical properties (Yoon et al. [YLC04, YL08]) [S5].

### Discrete Noise
A procedural noise function that returns the value of the grid cell containing the input position, resulting in a blocky appearance [S2, unofficial]. It computes integer grid coordinates from the input position and returns the random grid value at that index without interpolation [S2, unofficial].

### Faded Value Noise
A variant of linear value noise that applies Perlin's fade function to the fractional coordinates before interpolation to smooth the result [S2, unofficial]. It computes integer and fractional coordinates, retrieves random values for the 8 corners, and performs linear interpolation using the faded fractional coordinates [S2, unofficial]. The final return value is often normalized (e.g., divided by 2.0) [S2, unofficial].

### Cubic Value Noise
A procedural noise function that uses tricubic interpolation on a 4x4x4 grid of random values [S2, unofficial]. It scales the position, computes integer grid coordinates and fractional coordinates, and calls a tricubic interpolation function to perform the smoothing and interpolation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query point, requiring a fixed number of hash lookups (8 in 3D) and arithmetic operations [G].
*   **Memory Complexity:** $O(1)$ if using a hash function; $O(N)$ if using a permutation table of size $N$ [G].
*   **Performance:** Highly efficient and randomly accessible, allowing for batch or parallel generation without holding intermediate values in memory [S1, unofficial].
*   **Strengths:** Simple to implement, computationally cheap, and serves as a robust base for FBM [G].
*   **Limitations:** Anisotropic (visible grid artifacts), not isotropic, and requires smoothing functions to avoid $C^0$ discontinuities [S1, unofficial][S3].
*   **Scaling:** Not given in the sources.
*   **Measured performance:** Not given in the sources.

## Background
Value Noise was introduced as a simple procedural noise function that models band-limited white noise [S1, unofficial]. It serves as a basis for more sophisticated noise functions, including Perlin Noise [S1, S4, unofficial]. The term "band-limited" is often used interchangeably with "band-pass" in this context, referring to limiting the signal to zero outside a certain frequency interval [S1, unofficial]. It is used in terrain synthesis and texture generation [S1, S4, unofficial].

## Sources
[S1] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
[S2] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S3] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
[S4] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S5] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
