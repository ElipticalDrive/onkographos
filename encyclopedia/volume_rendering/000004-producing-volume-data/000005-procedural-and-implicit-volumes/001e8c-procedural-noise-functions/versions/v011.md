# Procedural Noise Functions


## Overview
Procedural noise functions generate continuous, pseudo-random scalar fields by evaluating mathematical functions at query points in 3D space, solving the problem of creating complex, organic, or stylized volumetric structures without requiring large storage for voxel grids [G]. They set themselves apart from sibling methods like [Chunk Generation with Base Terrain](1110-chunk-generation-with-base-terrain.md) and [Implicit Field Composition](2652-implicit-field-composition.md) by synthesizing the spatial density values themselves directly, rather than warping existing data or composing geometric primitives [G].

## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].

## Subtopics

### [Local Cloud Flow with FlowMap](2258-local-cloud-flow-with-flowmap.md)
Simulates small-scale, coherent cloud movement by advecting procedural noise textures using a pre-computed flow direction field. It solves the problem of static, "boiling" noise patterns in volumetric clouds by introducing spatially varying motion without the global coherence constraints of large-scale wind systems. Choose it when local spatial flow maps are preferred over global time-varying wind vectors.

### [Vortex Flow Function](2538-vortex-flow-function.md)
Generates gas animation by moving a sample point through a solid noise space along a helical path, optionally modified by noise for randomness. It simulates swirling gas motion by rotating points around a cylinder axis based on distance from the center and frame number. Choose it for helical or angular momentum-based gas flow simulations.

### [Spot Noise](2959-spot-noise.md)
An explicit form of sparse convolution noise where a uniform distribution of impulses is convolved with an arbitrary kernel, achieving direct spectral control. Unlike gradient-based noises, it matches the noise spectrum to the chosen kernel's spectrum. Choose it for texture mapping on parametric surfaces, texture synthesis over curved surfaces, or local control by variation of the spot.

### [Gradient-based Noise (Perlin/Simplex)](3860-gradient-based-noise-perlin-simplex.md)
Generates smooth, pseudo-random scalar fields by interpolating dot products of gradient vectors assigned to lattice points. Unlike value noise, it uses vector gradients to ensure isotropy and eliminate directional artifacts. Choose it for creating continuous, coherent procedural textures for volumetric data (clouds, terrain, smoke) without repeating patterns or grid-aligned artifacts.

### [Noise Layer Evaluation](7076-noise-layer-evaluation.md)
Evaluates a single procedural noise layer for volume or terrain shading, supporting multiple noise primitives, positional distortion, power scaling, and inversion. Choose it when modular layer composition and parameterized noise evaluation are required.

### [Data Structures and Implementation](7153-data-structures-and-implementation.md)
Covers the storage, generation, and management of procedural noise data structures used in volume rendering. It addresses the problem of efficiently providing high-frequency detail or base fields to shaders without excessive memory bandwidth or CPU overhead. Choose it when focusing on the mechanics of data creation (CPU/GPU generation, texture formats, struct layouts) rather than mathematical definitions.

### [Specific Procedural Patterns and Applications](7615-specific-procedural-patterns-and-applications.md)
Encompasses specific procedural algorithms and application patterns used to generate volumetric density, voxel occupancy, and spatial constraints. It solves the problem of creating distinct visual styles (such as cartoon clouds or fractal solids) and solving specific geometric constraints that generic noise functions cannot address directly. Choose it when domain-specific transformations like polar coordinate power laws or edge-matching tile arrangements are needed.

### [TGorillaVolumetricNoise](7663-tgorillavolumetricnoise.md)
Generates a 3D texture using fractal Brownian motion (FBM) Perlin noise and renders it as a physically based emission-absorption medium. It solves the problem of creating believable, fly-through clouds, smoke, or fog without requiring external data files or custom shader code. Choose it when baking a smooth density gradient into voxel data while applying opacity via render-time Beer-Lambert blend is desired.

### [Noise-based Density Generation](16925-noise-based-density-generation.md)
Generates volumetric density fields by evaluating procedural noise functions at query points in 3D space. It differs from methods that warp existing data or add statistical variance by directly synthesizing the spatial density values themselves. Choose it for creating complex, organic, or stylized volumetric structures without large voxel grid storage.

### [Amplitude Distribution Estimation](16966-amplitude-distribution-estimation.md)
Evaluates the statistical quality of a procedural noise function by constructing a histogram of sampled noise values and comparing it to a reference Gaussian curve. Choose it within optimization procedures to verify that noise generators produce values with the correct statistical spread.

### [Post-Process Noise Clamping & Exponentiation](16984-post-process-noise-clamping-exponentiation.md)
A two-step texture preprocessing technique applied to generated noise data to shrink its dynamic range and control edge hardness, producing cloud-like alpha distributions suitable for volume rendering. Choose it when offline preprocessing of 2D noise textures is needed to create sparse clouds with hard edges or dense skies with smooth transitions.

### [Noise Redistribution Function](18499-noise-redistribution-function.md)
Controls a single noise layer by applying a piecewise-defined mapping function to the noise result, altering its value distribution from the typical Gaussian-like shape to an arbitrary distribution. Choose it when procedural noise must match the statistical distribution of reference data without changing the underlying spatial frequency or pattern.

### [Chunk Noise Generation](21429-chunk-noise-generation.md)
Computes a 3D density field using layered Perlin noise with surface constraints, executed in parallel jobs. It differs from standard gradient-based noise by incorporating a 2D surface noise check to constrain the 3D volume generation to specific height-based regions. Choose it for terrain-like or cloud-like density masks generated in parallel.

### Noise Coordinate Systems
- **Definition**: Tying noise functions to a coordinate system for geometric primitives, requiring smooth and quick transformations in and out of the local space [S1, unofficial].
- **Steps**:
    - For a sphere: Use object space as the noise coordinate space [S1, unofficial]. Transformations are simple matrix multiplications [S1, unofficial].
    - For a curve/spline: Use a coordinate system deforming with the spline [S1, unofficial]. Range is [0,1] along the spline and [-1,1] along the two radius axes [S1, unofficial]. Basis vectors are Tangent (T), Normal (N), and Cross(N, T) [S1, unofficial].
    - For a surface patch: Range is [0,1] along each surface dimension and [-1,1] along the normal [S1, unofficial]. Basis vectors are dP/du, dP/dv, and Normal (N) [S1, unofficial].
- **Pitfall**: Transformations for curves and surfaces are costly compared to spheres, especially for surfaces composed of arbitrary parametric primitives requiring search [S1, unofficial].

### Ellipsoidal Union Cloud Model
- **Definition**: A procedural density function for cloud geometry defined by the union of ellipsoids with Perlin noise perturbation, replacing meteorological simulations for test rendering [S2, book].
- **Steps**:
    - Define density as the maximum of several ellipsoidal functions with different parameters to create a union of ellipsoidal clouds [S2, book].
    - Add Ken Perlin's 3D noise function to roughen and randomize the edges of the cloud density [S2, book].
    - If the resulting volume function is negative, set opacity $k_t = 0$ (complete transparency) [S2, book].
- **Formula**: Ellipsoidal density function: $d = a \frac{(X - X_0)^2}{b^2} + \frac{(Y - Y_0)^2}{c^2} + \frac{(Z - Z_0)^2}{c^2}$ (Note: Source text garbled, likely standard ellipsoid equation form) [S2, book].

### Differentiable Poisson Noise Approximation
- **Definition**: Adds a differentiable Gaussian approximation of Poisson (shot) noise to transmission or tau values. It operates in the photon-count domain to preserve differentiability via a straight-through estimator [S3, unofficial].
- **Steps**:
    - If self.i0 is None, return input unchanged [S3, unofficial]. Otherwise, if self.return_tau is True, compute expected counts as i0 * exp(-x) [S3, unofficial].
    - Compute standard deviation as sqrt(expected_counts) [S3, unofficial]. Add Gaussian noise: noisy_counts = expected_counts + std * torch.randn_like(x) [S3, unofficial]. Clamp noisy counts to at least 1.0 [S3, unofficial].
    - Convert noisy counts back to tau: noisy_tau = -log(noisy_counts / i0) [S3, unofficial]. Return x + (noisy_tau - x).detach() to allow gradients to flow through x (straight-through estimator) [S3, unofficial].
    - If self.return_tau is False (transmission mode), clamp input x to min 1e-8 [S3, unofficial]. Compute std as sqrt(transmission / i0) [S3, unofficial]. Add Gaussian noise: noisy_transmission = transmission + std * epsilon [S3, unofficial]. Clamp result to [0, 1] [S3, unofficial].
- **Parameter**:
    - i0: Photon count parameter. If None, no noise is added [S3, unofficial].
    - return_tau: Boolean flag. If True, input is treated as tau (log space); if False, input is treated as transmission [0, 1] [S3, unofficial].

### Geometry Distortion
- **Definition**: A hybrid rendering technique that distorts a cloud map using a blurred Gaussian filter and a two-channel fractal/noise texture sampled via a billboard quad, positioned midway between particle systems and volumetric rendering [S4].
- **Steps**:
    - Draw a complex cloud mesh using megaparticles [S4].
    - Apply a lighting algorithm (Phong or Gouraud shading) to the geometry [S4].
    - Blur the cloud map using a Gaussian filter [S4].
    - Place a quad at the center of every cloud and billboard it with respect to the camera, covering the entire cloud [S4].
    - Render the quad to distort the cloud map and sample a two-channel fractal/noise texture to obtain a distortion offset [S4].
    - Sample the blurred cloud map using the obtained texture coordinates and the distance from the quad to the camera [S4].
    - Optionally apply a radial blur to soften the resulting image [S4].
    - Merge the render target to the back buffer [S4].
- **Pitfall**: Lacks accurate realism and is difficult to adapt for arbitrary-shaped clouds; only suitable for cumulus shapes [S4].

### Solid Noise Deformation
- **Definition**: A technique to introduce pseudo-random deformations of pores by adding a solid noise function to model parameters [S5].
- **Steps**:
    - Select a solid noise function (e.g., Gardner noise) [S5].
    - Add the noise function values to scale p, frequency q, and basic pore function F_p [S5].

### Hybrid Cloud Noise Generation
- **Steps**:
    - Rasterize a point collection [S6, unofficial].
    - Use the 'cloud noise' node with its noise mask feature [S6, unofficial].
    - Create two noises: one with 'abs noise' on and low roughness, and one with 'abs noise' off and high roughness sparse-convolution noises [S6, unofficial].

### 3D Noise Spherical Sampling
- **Steps**:
    - Sample the 3D noise density at all coordinates on the surface of a sphere [S7, unofficial].
    - Use the sampled values to generate a seamless, non-stretched 2D noise map for the sphere, which can then drive height and color maps for a planet mesh [S7, unofficial].

### Standard Perlin Noise Generation
- **Definition**: Generates a 2D noise map using Unity's built-in Perlin noise function, scaled by a given factor [S8, unofficial].
- **Steps**:
    - Initialize a 2D float array `noiseMap` of size `mapWidth` x `mapHeight` [S8, unofficial].
    - Iterate through each cell (x, y) in the map [S8, unofficial]. Calculate sample coordinates: `sampleX = x / scale`, `sampleY = y / scale` [S8, unofficial].
    - Sample the Perlin noise at `(sampleX, sampleY)` using `Mathf.PerlinNoise` and store the result in `noiseMap[x, y]` [S8, unofficial].
- **Parameter**:
    - scale: The scaling factor for the noise coordinates. If `scale <= 0`, it is clamped to `0.0001f` to prevent division by zero [S8, unofficial].

## Background
Procedural noise functions originated in the early days of computer graphics to generate natural-looking textures and volumes without manual artist input [G]. Early methods, such as Gardner's use of pseudo-fractal trigonometric series for ellipsoidal clouds, laid the groundwork for combining geometric primitives with stochastic functions [S2, book]. Later, Ken Perlin's noise function was adopted to roughen and randomize cloud density edges [S2, book].

## Sources
[S1] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S2] Efficient Light Propagation for Multiple Anisotropic Volume Scattering, https://doi.org/10.1007/978-3-642-87825-1_7, fetched 2026-10-26 (book)
[S3] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S4] Efficient Algorithms for Real-Time GPU Volumetric Cloud Rendering with Enhanced Geometry, https://doi.org/10.3390/sym10040125, fetched 2026-10-26
[S5] Procedural function-based modelling of volumetric microstructures, https://doi.org/10.1016/j.gmod.2011.03.001, fetched 2026-10-26
[S6] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
[S7] how to make 3d terrain using voxels and perlin noise, https://stackoverflow.com/questions/24705511/how-to-make-3d-terrain-using-voxels-and-perlin-noise, fetched 2026-10-27 (unofficial)
[S8] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S9] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
