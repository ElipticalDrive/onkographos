# Gradient-based Noise (Perlin/Simplex)


## Overview
Gradient-based noise functions generate smooth, pseudo-random scalar fields by interpolating dot products of gradient vectors assigned to lattice points [S1][S2, unofficial]. Unlike [Value Noise](4008-value-noise.md), which interpolates scalar values directly, gradient noise uses vector gradients to ensure isotropy and eliminate directional artifacts [S1][S3, unofficial]. This family solves the problem of creating continuous, coherent procedural textures for volumetric data (clouds, terrain, smoke) without the repeating patterns or grid-aligned artifacts of simple value noise [S2, unofficial].

## Shared principles
The family shares the following mechanism, terms, and math:

1.  **Gradient Assignment**: Each integer lattice point (vertex) in the domain is assigned a pseudo-random gradient vector $\mathbf{g}$. In 3D, common sets include 12 face diagonals of a cube or 12 axis-aligned vectors [S1][S2, unofficial].
2.  **Dot Product Contribution**: The noise value at a query point $\mathbf{P}$ is derived from the dot product between the gradient vector $\mathbf{g}_i$ at a lattice corner $i$ and the distance vector $\mathbf{d}_i = \mathbf{P} - \mathbf{V}_i$ from that corner to $\mathbf{P}$:
    $$ n_i = \mathbf{g}_i \cdot \mathbf{d}_i $$ [S1][S2, unofficial].
3.  **Smoothing/Fade Function**: To ensure smooth transitions ($C^1$ continuity), the fractional coordinates of $\mathbf{P}$ within the cell are passed through a fade function $f(t)$ before interpolation. The quintic function $f(t) = 6t^5 - 15t^4 + 10t^3$ is standard for Perlin variants, while Simplex uses a different geometric approach [S1][S2, unofficial].
4.  **Interpolation**: The contributions from the cell corners are combined using linear interpolation (`lerp`) along the axes, weighted by the fade values [S1][S2, unofficial].
5.  **Hashing**: Integer coordinates are mapped to gradient indices using a permutation table to avoid modulo operations and ensure uniform distribution [S1][S2, unofficial].

## Subtopics

### [Simplex Noise](978-simplex-noise.md)
Simplex Noise is a gradient-based procedural noise function that replaces the axis-aligned integer cubic lattice of Perlin noise with a simplex grid (triangles in 2D, tetrahedra in 3D) to reduce computational complexity and eliminate directional artifacts. It generates smooth, pseudo-random scalar fields by evaluating contributions from the corners of the simplex cell containing the query point, using a radial falloff kernel and fixed gradient vectors. Unlike [Perlin Noise 2D](4211-perlin-noise-2d.md) which uses a square grid, Simplex Noise uses a skewed triangular/tetrahedral grid, resulting in rounder shapes and fewer visual artifacts.

### [Improved Perlin Noise (4D)](3723-improved-perlin-noise-4d.md)
Improved Perlin Noise (4D) is a procedural noise function that generates smooth, continuous random values by interpolating dot products of gradient vectors at the corners of a 4D hypercube. It extends the 3D Improved Perlin Noise algorithm to four dimensions, primarily to support time-varying texture generation and animation by treating time as the fourth spatial axis. Unlike its 3D sibling, it handles 16 corners and 4D gradient vectors, often optimized for graphics hardware using texture-based lookup tables to avoid branching.

### [Value Noise](4008-value-noise.md)
Value Noise is a procedural noise function that models band-limited white noise by assigning pseudo-random scalar values to integer lattice points and interpolating between them. It solves the problem of generating spatially continuous, deterministic random fields from discrete inputs, serving as the foundational primitive for more complex techniques like Fractal Brownian Motion (FBM). Unlike its sibling [Simplex Noise](978-simplex-noise.md), which uses a triangular lattice and gradient dot products to achieve isotropy, standard Value Noise uses an axis-aligned grid and scalar interpolation, resulting in visible directionality and anisotropy.

### [Perlin Noise 2D](4211-perlin-noise-2d.md)
Perlin Noise 2D is a lattice gradient noise function that generates smooth, pseudo-random scalar values by interpolating dot products of gradient vectors and distance vectors at the corners of the integer lattice cell containing the query point. It solves the problem of creating continuous, coherent procedural textures for volumetric data (such as clouds, terrain, or smoke) without the repeating patterns of simple value noise. It sets itself apart from its sibling [Simplex Noise](978-simplex-noise.md) by using a square grid topology and quintic interpolation, whereas Simplex uses a triangular grid to reduce directional artifacts. It is distinguished from [Improved Perlin Noise (4D)](3723-improved-perlin-noise-4d.md) by operating in two dimensions, resulting in lower computational cost but potentially higher grid-oriented artifacts.

### [Perlin Gradient and Interpolation Functions](5415-perlin-gradient-and-interpolation-functions.md)
This article defines the core mathematical primitives—gradient selection, fading (smoothing), and linear interpolation—used to construct gradient-based noise functions like Perlin noise. It solves the problem of generating continuous scalar fields from discrete lattice points by applying a quintic fade function to ensure smooth transitions, differing from sibling methods primarily in its specific choice of the quintic fade polynomial and the 12-gradient vector set for 3D, whereas Simplex noise uses a different lattice structure and interpolation geometry.

### [Curl Noise](17018-curl-noise.md)
Curl noise is a procedural noise function designed to generate time-varying, incompressible turbulent velocity fields. It solves the problem of creating visually plausible fluid-like motion by constructing a divergence-free vector field from a scalar potential.

### [Modified Noise (Dimension-Reducible)](18938-modified-noise-dimension-reducible.md)
Modified Noise is a gradient-based procedural noise function designed to optimize 3D noise calculation on GPUs by exploiting dimension reducibility. It differs from standard Perlin noise by selecting gradient vectors from the corners of a unit-n cube rather than the edge centers, a geometric constraint required to decompose 3D evaluation into independent 2D noise and 1D gradient lookups. This allows the noise to be stored in 2D textures (or a single 2-channel texture) and computed with minimal texture fetches, making it suitable for real-time volumetric rendering of effects like fire and smoke.

### [Fractal Brownian Motion](22237-fractal-brownian-motion.md)
Fractal Brownian Motion (FBM) is a procedural noise construction that generates self-similar, multi-scale stochastic patterns by summing multiple octaves of a base noise function with increasing frequency and decreasing amplitude. It solves the problem of creating fractal-like noise with many frequencies by combining variations of a single base noise function whose parameters are scaled differently. Unlike its sibling [Simplex Noise](978-simplex-noise.md) or [Value Noise](4008-value-noise.md), which define the local interpolation behavior, FBM defines the spectral summation strategy across scales [22470-tileable-noise-generation.md].

### Gradient Displacement Noise
- **Definition**: Simulates fluid transport by displacing coordinates using per-octave gradient vectors derived from noise [S1].
- **Step**: Loop from $i = 1.0$ to $7.0$. Compute gradient vector `gr` using `gradn` with time-modulated position [S1]. Scale gradient by a matrix generated by `makem2` with time-modulated parameters [S1]. Update position `p` by adding half the gradient [S1]. Accumulate result `rz` using a sinusoidal function of noise at `p`, divided by `z` [S1]. Mix current position `p` with base position `bp` using factor $0.77$ [S1]. Specifically: 1. Compute gradient `gr = gradn(i * p * 0.34 + time * 1.0)` using finite differences of noise [S1]. 2. Rotate gradient using `makem2` [S1]. 3. Displace `p += gr * GRAD_SCALE` [S1]. 4. Accumulate sinusoidal ridged noise [S1]. 5. Mix displaced `p` with base `bp` using `ADVECTION` [S1]. 6. Scale `z`, `p`, and `bp` for next octave [S1].
- **Parameter**: `FLOW_SPEED=0.6`, `BASE_SPEED=1.9`, `ADVECTION=0.77`, `GRAD_SCALE=0.5` [S1].

### Sinusoidal Ridged FBM
- **Definition**: Ridged variant using sine function to create periodic ridges, suitable for lava textures [S1].
- **Code**: `rz += (sin(noise(p) * 7.0) * 0.5 + 0.5) / z;` [S1].

### Hash-based Value Noise
- **Definition**: A simpler 3D noise function using 1D hash interpolation, often called Simplex-like or Value Noise [S2, unofficial].
- **Step**: Define `step = float3(110, 241, 171)` [S2, unofficial]. Compute integer part `i = floor(x)` and fractional part `f = frac(x)` [S2, unofficial]. Compute smooth interpolation weights: `u = f * f * (3.0 - 2.0 * f)` [S2, unofficial]. Perform 3D trilinear interpolation of hash values at the 8 corners of the unit cube using `hash(n + dot(step, float3(x,y,z)))` [S2, unofficial].

### Perlin-Worley Blend
- **Definition**: A hybrid noise technique that blends Perlin and Worley noise using a non-linear step function based on a weight parameter [S3, unofficial].
- **Step**: Calculate the Perlin component using fBm with its specific parameters: `float perlin = fBm(getPerlinNoise, channelConfig.seed, pos, glm::vec3(1.0f), channelConfig.perlinOctaveCount, channelConfig.perlinFrequency, channelConfig.perlinLacunarity, channelConfig.perlinPersistence);` [S3, unofficial]. Calculate the Worley component using fBm and invert it: `float worley = 1.0 - fBm(getWorleyNoise, channelConfig.seed, pos, glm::vec3(1.0f), channelConfig.worleyOctaveCount, channelConfig.worleyFrequency, channelConfig.worleyLacunarity, channelConfig.worleyPersistence);` [S3, unofficial]. Compute the final noise value using a linear step function: `noise = linearStep((1.0f - worley) * channelConfig.worleyWeight, 1.0f, perlin);` [S3, unofficial].
- **Parameter**: `worleyWeight`: A float parameter controlling the blend between Perlin and Worley noise [S3, unofficial].

### Multiplicative Perlin Noise
- **Definition**: A noise model where octaves are shifted to a positive range and multiplied together instead of added, allowing for a larger dynamic range and non-symmetric distribution [S4, unofficial].
- **Step**: Generate each octave's Perlin noise, which has a range of $[-1, 1]$ and a mean of $0$. Add $1$ to each octave's value to shift the range to $[0, 2]$ and the mean to $1$ [S4, unofficial]. Multiply all the shifted octaves together to form the final result [S4, unofficial].
- **Formula**: Expected value is $1$, derived from the product of expected values of independent random variables (each octave mean is $1$) [S4, unofficial].
- **Parameter**: Number of octaves $n$: Determines the theoretical maximum range of $[0, 2^n]$ [S4, unofficial].
- **Pitfall**: The actual upper bound is lower than the theoretical $2^n$ because Perlin noise rarely generates extreme values close to $-1$ or $1$ [S4, unofficial]. Lack of extreme values in Perlin noise results in a lack of true 'empty zones' (values near $0$) in the multiplicative result, impacting transmittance calculations [S4, unofficial].

## Background
Not given in the sources.

## Sources
[S1] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
[S2] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S3] sixthsurge/volume-noise-generator, https://github.com/sixthsurge/volume-noise-generator, fetched 2026-10-27 (unofficial)
[S4] Procedural Multiplicative Perlin Noise Model for Dust Cloud Generation, https://inria.hal.science/hal-05627012v1, fetched 2026-10-26 (unofficial)
