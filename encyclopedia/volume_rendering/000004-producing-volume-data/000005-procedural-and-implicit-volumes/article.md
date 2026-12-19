# Procedural and implicit volumes


## Overview
Procedural and implicit volumes generate volumetric data algorithmically using mathematical functions, noise fields, or geometric primitives rather than relying on scanned physical data, pre-simulated grids, or explicit mesh topology [S1][S2, unofficial][S3][S4, unofficial]. This family solves the problem of creating complex, organic, or physically plausible volume structures (such as clouds, terrain, and smoke) with low memory footprints [S1][S2, unofficial][S3][S4, unofficial]. It sets itself apart from [Voxelization](12-voxelization.md) by avoiding the discretization of existing geometry into dense grids, and from [Acquisition](14-acquisition.md) by generating data from scratch rather than capturing it from the real world.

## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].

## Subtopics

### [Chunk Generation with Base Terrain](1110-chunk-generation-with-base-terrain.md)
Automatically populates voxel data for a new chunk upon creation, typically initializing the volume with a simple geometric primitive such as a flat platform. It differs from [Procedural Noise Functions](1799-procedural-noise-functions.md) by not relying on stochastic scalar fields for the base structure, and from [Implicit Field Composition](2652-implicit-field-composition.md) by explicitly discretizing the space into a dense voxel grid rather than evaluating a continuous field on the fly.

### [Procedural Noise Functions](1799-procedural-noise-functions.md)
Generates continuous, pseudo-random scalar fields by evaluating mathematical functions at query points in 3D space, solving the problem of creating organic, non-repeating volumetric structures without storing large voxel grids. This family is distinguished from [Value Noise](4008-value-noise.md) by its use of gradient vectors or explicit impulse distributions to ensure isotropy and eliminate directional artifacts, and from [Example-based Synthesis of Three-dimensional Clouds from Photographs](12802-example-based-synthesis-of-three-dimensional-clouds-from-pho.md) by its deterministic, analytical generation rather than data-driven reconstruction.

### [Implicit Field Composition](2652-implicit-field-composition.md)
Constructs a single scalar field by combining multiple primitive fields (such as terrain, spheres, and cuboids) using Boolean-like operations (max, min, negation). It solves the problem of defining complex, continuous geometry without discrete topological data by evaluating analytical filter functions at arbitrary points in space. It sets itself apart from explicit surface definitions by allowing smooth morphing and organic blending of shapes through analytical composition.

### [Weather & Cloud Parameterization](3617-weather-cloud-parameterization.md)
Defines the global physical, visual, and rendering constraints for volumetric cloud systems, serving as the configuration layer that drives procedural density generation and raymarching integration. It solves the problem of decoupling high-level artistic and physical state (such as cloud type, layer bounds, wind, and lighting) from the low-level implementation details of noise sampling or radiative transfer. It differs from its siblings by providing the unified data structures and validation rules required to instantiate a cloud layer, rather than implementing the density calculation itself.

### [Cloud Mesh Generation](4822-cloud-mesh-generation.md)
Converts volumetric cloud data or procedural noise fields into explicit triangle meshes for rendering. It solves the problem of rendering complex, organic cloud shapes in real-time by decimating high-resolution density fields into manageable geometric primitives. The method varies significantly depending on the source data (procedural noise vs. volumetric assets) and the target application (real-time engine vs. dataset generation).

### [Procedural Density Calculation](12666-procedural-density-calculation.md)
Generates volumetric density fields algorithmically using noise functions and shape modulation rather than relying on scanned physical data or pre-simulated grids. It solves the problem of creating complex, testable, or artistic volume data without external assets. It differs from sibling methods like [Height Fog](14108-height-fog.md) by computing density through procedural noise and shape modulation inside functions like `calculateCloudDensity`, whereas height fog typically generates density based on altitude functions. It differs from [Extinction Coefficient Computation](20230-extinction-coefficient-computation.md) by deriving opacity from stochastic field evaluation rather than explicit physical geometry or atomic cross-sections.

### [Example-based Synthesis of Three-dimensional Clouds from Photographs](12802-example-based-synthesis-of-three-dimensional-clouds-from-pho.md)
Synthesizes a three-dimensional cloud volume $V$ storing extinction coefficients $\sigma_t$ such that its rendered image resembles an input photograph $I_{ph}$, using an example volume database $V_{ex}$ created by physically-based fluid simulation. It differs from purely procedural methods by optimizing the volume density to match photographic statistics and structural patterns found in a database of physically-based cloud simulations, rather than relying solely on noise functions or parametric weather models.

### [Cloud Fragment Shader (3D Noise Volume Rendering)](16861-cloud-fragment-shader-3d-noise-volume-rendering.md)
A GPU-based technique for rendering volumetric clouds on a dome geometry by sampling a 3D noise volume texture. It computes density and color blending within the fragment shader to produce dynamic, drifting cloud formations. It differs from its parent [Procedural Noise Functions](1799-procedural-noise-functions.md) by operating on pre-computed 3D texture lookups rather than evaluating analytical noise functions per-fragment, and from its sibling [Alpha-Blended Cloud Rendering with Occlusion](20773-alpha-blended-cloud-rendering-with-occlusion.md) by lacking depth-aware occlusion mixing and multi-layer instancing, relying instead on simple alpha blending with the background sky.

### [Horizon Zero Dawn Volumetric Cloud System](20865-horizon-zero-dawn-volumetric-cloud-system.md)
A real-time procedural method for generating realistic, evolving cloudscapes by combining Perlin noise with Worley noise offsets, stored in compressed 3D and 2D textures. It solves the limitations of previous asset-based approaches (billboards, sky domes) which failed to support inter-cloud shadowing, temporal evolution, and overhead cloud movement while incurring high memory usage and overdraw. Unlike standard fractal Brownian motion (fBm) which lacks large governing shapes, this system uses "Perlin-Worley" noise to create packed, billowy, cauliflower-like structures that imply motion and evolution.

### Sierpinski Procedural Volume Configuration
Uses one unique brick of size $81^3$ and naturally chooses $N=3$ to rely on one unique instantiation for all non-empty children [S2, unofficial]. The resolution is potentially infinite, but floating point precision limits zoom to $2^{19}$, capping maximum virtual resolution at $8.4M^3$ [S2, unofficial]. Performance often reaches 90 Hz, and usually stays around 60 Hz [S2, unofficial].

### Procedural Cloud Volume
Generates 3D density and lighting fields in a compute shader using procedural noise, then displays the cloud volume via volume ray marching [S3].

### Cloud Dome Rendering
Defines the 3D noise texture either by loading a pre-computed 3D DDS file or computing it at runtime [S4, unofficial]. Instantiation uses constructors such as `new dtCore::CloudDome(octaves, cutoff, frequency, amplitude, persistence, density, radius, segments)` or `new dtCore::CloudDome(radius, segments, <filename>)` [S4, unofficial]. Noise parameters include octaves, cutoff, frequency, amplitude, persistence, and density, with a fixed 3D noise texture size of $128 \times 128 \times 128$ [S4, unofficial]. Dome geometry parameters are radius and segments (circumference segments) [S4, unofficial]. Post-construction uniform variable setters include `setScale()`, `setExponent()`, `setCutoff()`, `setSpeedX()`, `setSpeedY()`, `setBias()`, and `setCloudColor()` [S4, unofficial]. Pre-computed texture loading is faster at runtime but requires an external DDS file, whereas runtime computation avoids file dependencies [S4, unofficial]. It requires a capable graphics card and OpenGL drivers that support GLSL [S4, unofficial].

## Background
Procedural noise was first introduced by K. Perlin in 1985 with the image of a marble vase [S1]. Since then, it has seen widespread use in research and industry for procedural texturing, including clouds, waves, tornadoes, rocket trails, heat ripples, and incidental motion of animated characters [S1]. It is widely used in film production and video games, and is currently implemented in every major 3D computer graphics software package, such as Autodesk 3ds Max, Maya, Blender, and Pixar’s RenderMan [S1]. Noise is formally defined as a stationary and normal random process, where control of the power spectrum is provided either directly or through the summation of independent scaled instances of band-limited noise [S1]. Perlin and Hoffert defined noise as an approximation to white noise band-limited to a single octave [S1]. Noise is characterized by its power spectrum, which specifies the magnitude (squared) of each frequency and ignores the phase, and is the Fourier transform of the autocorrelation function [S1]. A stationary random function is one whose statistics are invariant to a shift in the origin of the coordinate system, and isotropic if invariant to rotation [S1]. Most existing noise functions model or approximately model only the first- and second-order moments, rather than attempting to model the full $n$th order probability density function (pdf) [S1]. In this respect, noise functions are distinguished from texture synthesis algorithms that closely reproduce example textures and thus necessarily reproduce their full statistics [S1].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S3] Part4 Chapter16 Fluid Simulation Demo, https://github.com/Razria93/Graphics_Study_Archive/issues/33, fetched 2026-10-26
[S4] DTIC ADA427539: Simulating Clouds with Procedural Texturing Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
