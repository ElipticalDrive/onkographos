# Specific Procedural Patterns and Applications


## Overview
This family encompasses specific procedural algorithms that generate volumetric data or density fields using deterministic mathematical patterns, fractal iterations, or structured noise combinations [G]. It solves the problem of creating recognizable, structured, or constrained volumetric features (such as clouds, fractals, or cartoon-style masks) that require specific spatial behaviors or aesthetic qualities [G]. What sets this family apart from its siblings is the explicit combination of noise primitives with geometric constraints, power functions, or iterative transformations to produce sparse, periodic, or bounded density fields, distinguishing it from pure noise generation or simple heightmap mapping [G].

## Shared principles
The family shares the mechanism, terms, and math defined in [Procedural Noise Functions](1799-procedural-noise-functions.md) [G].

## Subtopics

### [Sine-based procedural voxel generation](2477-sine-based-procedural-voxel-generation.md)
Sine-based procedural voxel generation creates volumetric data by evaluating trigonometric functions over a 3D coordinate space to determine voxel occupancy and color. It solves the problem of generating structured, periodic, or harmonic patterns without storing explicit geometry [G]. Unlike its siblings, which rely on stochastic noise (Cartoon Noise Lattice), fractal iteration (Mandelbulb), or heightmap mapping (Simple Heightmap), this method uses deterministic sine and cosine waves to define density fields and color gradients, ensuring spatial continuity and predictable, repeating patterns. Choose it when periodic, harmonic structures are required without explicit geometry storage.

### [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md)
Spherical Density Ramp with Noise is a procedural volume density function that confines a gas (such as steam or smoke) to a spherical slab region using a spherical distance ramp and an offset table, simulating steam rising from a source. It differs from its siblings by combining turbulence-based density with a spatially varying cosine falloff to create a natural-looking radial gradient, whereas other methods might use simple distance checks or uniform noise. Choose it for simulating radially confined atmospheric phenomena.

### [Mandelbulb Fractal Generation](3327-mandelbulb-fractal-generation.md)
Generates a 3D fractal by iteratively applying a polar coordinate power transformation to a complex 3D point. It differs from its siblings by using continuous polar coordinate exponentiation rather than discrete modulo arithmetic (Menger Sponge) or simple polynomial mappings (Bristorbrot). Choose it for organic, self-similar fractal structures.

### [Volumetric Density Generation](4894-volumetric-density-generation.md)
Generates a patchy volumetric density field from procedural noise by applying a power function and a threshold to create sparse structures. It differs from its parent [Specific Procedural Patterns and Applications](7615-specific-procedural-patterns-and-applications.md) by explicitly combining Fractal Brownian Motion (FBM) with non-linear remapping and hard cutoffs. Choose it for creating sparse, patchy volumetric clouds or fog.

### [Cartoon Noise Lattice Generation](8301-cartoon-noise-lattice-generation.md)
Cartoon Noise Lattice Generation produces independent, tileable noise lattices for cartoon-style cloud rendering by separating noise into four distinct functional groups: macro (outline), body (fill), edge (detail), and flow (disturbance). The method generates multiple specialized lattices with specific frequency constraints to ensure stability and avoid fixed-direction ripple artifacts, building on [Gradient-based Noise (Perlin/Simplex)](3860-gradient-based-noise-perlin-simplex.md). Choose it for stylized, cartoon-like volumetric rendering.

### [Aperiodic Tiling with Edge Matching](10394-aperiodic-tiling-with-edge-matching.md)
A method to avoid repetitivity when mapping pre-shaded texture cells onto a terrain or volume surface by enforcing aperiodic boundary conditions and edge-matching constraints. It differs from standard periodic tiling by correlating twin edges to prevent seams, and from noise-based tiling by relying on pre-computed geometric patterns rather than procedural generation at render time. It builds on [Specific Procedural Patterns and Applications](7615-specific-procedural-patterns-and-applications.md) and contrasts with [Sine-based procedural voxel generation](2477-sine-based-procedural-voxel-generation.md), [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md), [Mandelbulb Fractal Generation](3327-mandelbulb-fractal-generation.md), and [Volumetric Density Generation](4894-volumetric-density-generation.md). Choose it when seamless, non-repeating texture mapping is required without procedural noise generation.

### Cloud Noise Generation
- **definition**: A noise function designed for 3D volumetric clouds that samples a 2D texture slice based on 3D coordinates to generate organic randomness [S1, unofficial].
- **step**: Compute integer part `p` and fractional part `f` of the input 3D coordinate `x` [S1, unofficial]. Compute smooth interpolation factor `u` using the formula `f * f * (3. - 2. * f)` [S1, unofficial]. Calculate 2D UV coordinates by combining `p.xy` with `p.z` scaled by `vec2(37.0, 239.0)` and adding `u.xy` [S1, unofficial]. Sample the `uNoise` texture at `(uv + 0.5) / 256.0` with LOD 0.0, returning the `.yx` components [S1, unofficial]. Mix the two texture components `tex.x` and `tex.y` using `u.z` as the weight, then scale the result to the range [-1, 1] by multiplying by 2.0 and subtracting 1.0 [S1, unofficial].
- **code**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cloud_noise(x):
    p = [int(xi) for xi in x]
    f = [xi - p[i] for i, xi in enumerate(x)]
    u = [fi**2 * (3.0 - 2.0 * fi) for fi in f]
    uv = [p[0] + 37.0 * p[2] + u[0], p[1] + 239.0 * p[2] + u[1]]
    # Standard 2D texture lookup [G]
    tex = sample_texture([(uv[0] + 0.5) / 256.0, (uv[1] + 0.5) / 256.0], 0.0)
    return (tex[0] + (tex[1] - tex[0]) * u[2]) * 2.0 - 1.0
```

### Environment Constraints Generation
- **definition**: Determines initial constraints that define the overall look of the world by projecting a smooth noise function onto the horizontal plane [S2, unofficial].
- **parameter**: Noise function: Simplex noise. Inlandness: 1.0 (inland), 0.5 (coastal), 0.0 (submerged). Temperature: 1.0 (hot), 0.5 (temperate), 0.0 (cold). Lushness: 1.0 (densely packed with flora), 0.0 (barren) [S2, unofficial].

### Pattern-based Procedural Textures
- **definition**: A method to generate procedural textures composed of randomly distributed objects on the GPU [S3].
- **history**: Presented by Lefebvre and Neyret [LN03] [S3].

### Poisson Disk Texture Basis Function
- **definition**: A texture basis function for objects distributed according to a Poisson disk distribution, good for creating textures such as polka dots [S3].
- **history**: Presented by Lagae and Dutré [LD05] [S3].

### Modified Noise Function
- **definition**: Generates 3D noise by hashing the integer part of the z-coordinate using a pseudo-random number generator, then interpolating between two 2D texture samples along the z-axis [S4, unofficial].
- **step**: Compute integer and fractional parts of z: `int_arg = int(pos[2])`, `frac_arg = pos[2] - int_arg` [S4, unofficial]. Hash the integer argument using `mBBS` with modulus 61.0: `hash_val = mBBS([int_arg * 3.0, int_arg * 3.0 + 3.0], 61.0)` [S4, unofficial]. Sample the `nzw` texture at two y-offsets divided by modulus, scale by 2.0 and subtract 1.0 to get `g`: `g = [sample_texture([pos[0], pos[1] + hash_val[0]], 61.0), sample_texture([pos[0], pos[1] + hash_val[1]], 61.0)]` [S4, unofficial]. Return interpolated result: `mix(g[0] + g[1] * frac_arg, g[2] + g[3] * (frac_arg - 1.0), smoothstep(0.0, 1.0, frac_arg))` [S4, unofficial].
- **formula**: `mix(g[0] + g[1] * frac_arg, g[2] + g[3] * (frac_arg - 1.0), smoothstep(0.0, 1.0, frac_arg))` [S4, unofficial].
- **parameter**: modulus: float constant = 61.0; used in `mBBS` and to normalize texture coordinates for the `nzw` noise texture [S4, unofficial].
- **code**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def modified_noise(pos):
    int_arg = int(pos[2])
    frac_arg = pos[2] - int_arg
    
    def mBBS(val, modulus):
        val = [v % modulus for v in val]
        return [v * v % modulus for v in val]
    
    hash_val = mBBS([int_arg * 3.0, int_arg * 3.0 + 3.0], 61.0)
    
    # Standard 2D texture lookup [G]
    g = [
        sample_texture([pos[0], pos[1] + hash_val[0]], 61.0),
        sample_texture([pos[0], pos[1] + hash_val[1]], 61.0)
    ]
    
    def mix(a, b, t):
        return a + (b - a) * t
    def smoothstep(edge0, edge1, x):
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)
        
    return mix(g[0] + g[1] * frac_arg, g[2] + g[3] * (frac_arg - 1.0), smoothstep(0.0, 1.0, frac_arg))
```

## Background
The specific patterns described here originate from various graphics programming communities and academic surveys [G]. The sine-based voxel generation and cloud noise functions are documented in practical raymarching tutorials for real-time rendering [S1, unofficial]. The spherical density ramp is derived from legacy solid texture implementations for simulating steam and smoke [S1, unofficial]. Cartoon noise lattices and aperiodic tiling are techniques developed for stylized rendering and terrain generation to avoid visual repetition [S1, unofficial]. The survey by Lefebvre et al. [S3] categorizes these as object distribution functions and pattern-based procedural textures, while modified noise functions using texture hashing are found in GPU shader repositories [S4, unofficial]. Environment constraints using noise projections are part of procedural world generation systems like DigBuild [S2, unofficial].

## Sources
[S1] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S2] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S3] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S4] yomotsu/VolumetricFire, https://github.com/yomotsu/VolumetricFire, fetched 2026-10-27 (unofficial)
