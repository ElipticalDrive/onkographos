# Specific Procedural Patterns and Applications
## Overview
This family encompasses specific procedural algorithms and application patterns used to generate volumetric density, voxel occupancy, and spatial constraints, extending the base mechanisms of gradient-based noise [G]. It solves the problem of creating distinct visual styles (such as cartoon clouds or fractal solids) and solving specific geometric constraints (such as aperiodic tiling or spatial confinement) that generic noise functions cannot address directly [G]. It differs from its siblings by applying domain-specific transformations—such as polar coordinate power laws, sine-based occupancy masks, or edge-matching tile arrangements—rather than relying solely on value interpolation or fractal Brownian motion composition [G].

## Shared principles

## Subtopics

### [Sine-based procedural voxel generation](2477-sine-based-procedural-voxel-generation.md)
Sine-based procedural voxel generation determines voxel occupancy and material properties by evaluating trigonometric functions against discrete spatial coordinates. It differs from its siblings by using a sine-derived radius and a secondary sine check to create a sparse, periodic lattice of filled voxids, rather than a continuous density field. It is chosen when a discrete, tileable voxel structure with specific color gradients is required. See [Sine-based procedural voxel generation](2477-sine-based-procedural-voxel-generation.md).

### [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md)
Spherical Density Ramp with Noise is a procedural volume density function that confines gas to a slab region using a spherical distance ramp and an offset table, simulating steam rising from a source. It builds on [Procedural Noise Functions](1799-procedural-noise-functions.md) by adding spatial confinement and noise-based variation to prevent the gas from appearing as a solid, uniform column. It differs from its siblings by using a precomputed cosine falloff ramp indexed by a squared-distance-derived scaling factor, rather than simple exponential decay or raw noise evaluation. See [Spherical Density Ramp with Noise](2610-spherical-density-ramp-with-noise.md).

### [Mandelbulb Fractal Generation](3327-mandelbulb-fractal-generation.md)
Generates a 3D fractal by iteratively applying a polar coordinate power transformation to a complex 3D point. It differs from its siblings by using continuous polar power transformations rather than discrete arithmetic or sine-based mappings. It is chosen for generating organic, bulbous fractal structures. See [Mandelbulb Fractal Generation](3327-mandelbulb-fractal-generation.md).

### [Volumetric Density Generation](4894-volumetric-density-generation.md)
Volumetric Density Generation creates a patchy, heterogeneous volumetric density field from procedural noise by applying a power function and a threshold. It solves the problem of generating large-scale atmospheric phenomena or organic volume structures without requiring pre-computed voxel data or external texture maps. It distinguishes itself from its siblings by combining fractal Brownian motion (FBM) noise, value remapping, a power function, and thresholding to produce non-repeating, organic structures. See [Volumetric Density Generation](4894-volumetric-density-generation.md).

### [Cartoon Noise Lattice Generation](8301-cartoon-noise-lattice-generation.md)
Cartoon Noise Lattice Generation produces independent, tileable noise lattices for stylized, cartoon-style clouds. It separates the volume into four distinct groups—macro (outline), body (fill), edge (detail), and flow (disturbance)—to ensure stable, artifact-free rendering. Unlike general-purpose noise functions, this method uses specific frequency constraints to avoid fixed-direction ripple artifacts. See [Cartoon Noise Lattice Generation](8301-cartoon-noise-lattice-generation.md).

### [Aperiodic Tiling with Edge Matching](10394-aperiodic-tiling-with-edge-matching.md)
A method to avoid repetition artifacts when mapping pre-shaded texcells onto terrain or volume surfaces by relying on aperiodic schemes and separate boundary conditions in each direction. It solves periodic tiling seams by arranging a set of edge-matching triangular tiles in a reference texture, ensuring that objects crossing tile boundaries are correctly replicated on "twin" edges. It differs from rotation-based methods by supporting pre-shaded textures where rotation is not feasible. See [Aperiodic Tiling with Edge Matching](10394-aperiodic-tiling-with-edge-matching.md).

### Cloud Noise Generation
#### definition
- [S1, unofficial] A noise function designed for 3D volumetric clouds that samples a 2D texture slice based on 3D coordinates to generate organic randomness.
#### step
- [S1, unofficial] Compute integer part `p` and fractional part `f` of the input 3D coordinate `x`.
- [S1, unofficial] Compute smooth interpolation factor `u` using the formula `f * f * (3. - 2. * f)`.
- [S1, unofficial] Calculate 2D UV coordinates by combining `p.xy` with `p.z` scaled by `vec2(37.0, 239.0)` and adding `u.xy` [S1, unofficial].
- [S1, unofficial] Sample the `uNoise` texture at `(uv + 0.5) / 256.0` with LOD 0.0, returning the `.yx` components [S1, unofficial].
- [S1, unofficial] Mix the two texture components `tex.x` and `tex.y` using `u.z` as the weight, then scale the result to the range [-1, 1] by multiplying by 2.0 and subtracting 1.0 [S1, unofficial].
#### code
- [S1, unofficial] float noise(vec3 x ) {
  vec3 p = floor(x);
  vec3 f = fract(x);
  vec2 u = f * f * (3. - 2. * f);
  vec2 uv = (p.xy + vec2(37.0, 239.0) * p.z) + u.xy; [S1, unofficial]
  vec2 tex = textureLod(uNoise,(uv + 0.5) / 256.0, 0.0).yx; [S1, unofficial]
  return mix( tex.x, tex.y, u.z ) * 2.0 - 1.0; [S1, unofficial]
}

### Environment Constraints Generation
#### definition
- [S2, unofficial] Determines initial constraints that define the overall look of the world by projecting a smooth noise function onto the horizontal plane.
#### parameter
- [S2, unofficial] Noise function: Simplex noise.
- [S2, unofficial] Inlandness: 1.0 (inland), 0.5 (coastal), 0.0 (submerged).
- [S2, unofficial] Temperature: 1.0 (hot), 0.5 (temperate), 0.0 (cold).
- [S2, unofficial] Lushness: 1.0 (densely packed with flora), 0.0 (barren).

### Pattern-based Procedural Textures
#### definition
- [S3] A method to generate procedural textures composed of randomly distributed objects on the GPU.
#### history
- [S3] Presented by Lefebvre and Neyret [LN03].

### Poisson Disk Texture Basis Function
#### definition
- [S3] A texture basis function for objects distributed according to a Poisson disk distribution, good for creating textures such as polka dots.
#### history
- [S3] Presented by Lagae and Dutré [LD05].

### Modified Noise Function
#### definition
- [S4, unofficial] Generates 3D noise by hashing the integer part of the z-coordinate using a pseudo-random number generator, then interpolating between two 2D texture samples along the z-axis.
#### step
- [S4, unofficial] Compute integer and fractional parts of z: `float intArg = floor( pos.z ); float fracArg = fract( pos.z );`
- [S4, unofficial] Hash the integer argument using `mBBS` with modulus 61.0: `vec2 hash = mBBS( intArg * 3.0 + vec2( 0, 3 ), modulus );`
- [S4, unofficial] Sample the `nzw` texture at two y-offsets divided by modulus, scale by 2.0 and subtract 1.0 to get `g` (vec4): `vec4 g = vec4( texture2D( nzw, vec2( pos.x, pos.y + hash.x ) / modulus ).xy, texture2D( nzw, vec2( pos.x, pos.y + hash.y ) / modulus ).xy ) * 2.0 - 1.0;`
- [S4, unofficial] Return interpolated result: `mix( g.x + g.y * fracArg, g.z + g.w * ( fracArg - 1.0 ), smoothstep( 0.0, 1.0, fracArg ) );`
#### formula
- [S4, unofficial] mix(g.x + g.y * fracArg, g.z + g.w * (fracArg - 1.0), smoothstep(0.0, 1.0, fracArg))
#### parameter
- [S4, unofficial] modulus: float constant = 61.0; used in `mBBS` and to normalize texture coordinates for the `nzw` noise texture.

## Background
The specific patterns within this family originate from various sources in real-time rendering and procedural generation research [G]. The sine-based voxel generation and cloud noise functions are documented in practical raymarching tutorials [S1, unofficial]. Spherical density ramps and cartoon noise lattices are derived from specific engine implementations for volumetric effects [S1, unofficial]. Environment constraints generation is part of the DigBuild engine's world generation pipeline [S2, unofficial]. Pattern-based procedural textures and Poisson disk basis functions were presented in academic surveys of procedural noise [S3]. The modified noise function using Blum Blum Shub hashing is found in open-source volumetric fire implementations [S4, unofficial].

## Sources
[S1] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S2] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S3] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S4] yomotsu/VolumetricFire, https://github.com/yomotsu/VolumetricFire, fetched 2026-10-27 (unofficial)
