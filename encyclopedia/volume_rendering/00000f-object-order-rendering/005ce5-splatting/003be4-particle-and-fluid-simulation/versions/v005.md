# Particle and Fluid Simulation
## Overview
Particle and Fluid Simulation methods render volumetric phenomena by decomposing the medium into discrete, time-evolving primitives (particles) that are projected and composited, rather than sampling a continuous scalar field [G]. It differs from continuous volume rendering by explicitly managing particle lifecycles, physics-based advection, and discrete emission sources, relying on object-order rasterization or screen-space accumulation to approximate continuous density [S1, S2, S3][S4, unofficial].

## Shared principles
This family builds on the shared splatting principles of the parent article [Splatting](23-splatting.md). All methods decompose the medium into discrete primitives, transform them to screen space, and composite them using alpha blending or additive accumulation [G].

## Subtopics

### [Particle Splatting for Density Field Construction](3916-particle-splatting-for-density-field-construction.md)
Constructs a volumetric density field on the CPU by projecting discrete simulation particles into a 3D grid, enabling subsequent volume rendering or ray marching. It differs from [Image-Space Particle Splatting for Density Field Construction](10567-image-space-particle-splatting-for-density-field-constructio.md) by operating in object space (CPU grid) rather than image space, which allows for efficient spatial skipping but may introduce geometric smoothing artifacts at low resolutions.

### [Billboards and particles](9045-billboards-and-particles.md)
Billboards and particles are a low-cost technique for approximating participating media effects or static geometry (such as forests) by rendering 2D semi-transparent textures that always face the camera. Unlike volume-based splatting methods which compute density integration, this method relies on pre-defined textures placed at static locations or animated particles that move according to rules, making it suitable for real-time industrial simulators where performance is prioritized over physical accuracy. It is distinct from Gaussian splatting or ray-marching as it does not reconstruct a continuous medium but rather composites discrete, camera-facing quads.

### [Particle Advection and Rendering](14051-particle-advection-and-rendering.md)
Particle Advection and Rendering visualizes movement in time-dependent vector fields by emitting discrete particles from user-defined probe volumes and advecting them through the data. It differs from static streamline rendering by explicitly handling temporal evolution, replacing dead particles with new ones to maintain a consistent visual representation of unsteady flows.

### [Screen-Space Fluid Rendering Pipeline](14414-screen-space-fluid-rendering-pipeline.md)
The Screen-Space Fluid Rendering Pipeline is a real-time technique for visualizing particle-based fluid simulations (e.g., SPH) by converting discrete particle data into a continuous fluid volume appearance using depth and thickness buffers, thereby avoiding expensive ray tracing. It distinguishes itself from ray-casting methods by operating entirely in screen space, allowing it to render millions of particles at interactive frame rates, though it sacrifices physical accuracy in refraction and reflection.

### [Particle-Based Fire](14658-particle-based-fire.md)
Particle-based fire is a real-time rendering technique that decomposes fire into a set of discrete graphical primitives (particles) regulated by an emitter system. It solves the problem of rendering fuzzy, emissive phenomena efficiently on modern GPU hardware, serving as the standard alternative to prohibitively expensive volumetric rendering. It builds on [Particle and Fluid Simulation](9118-particle-and-fluid-simulation.md) and is distinguished from its siblings by its reliance on discrete particle physics and splatting rather than continuous volume fields or screen-space approximations.

### [Particle System Renderer](15684-particle-system-renderer.md)
The Particle System Renderer (PSR) is a general-purpose, object-order rendering system that converts discrete, time-evolving particles into rasterized images by managing explicit particle lifecycles and projecting them onto a defined viewport. It solves the visualization problem for Radar Cross Section (RCS) data and other discrete distributions by procedurally generating particles from centroids and accumulating their contributions via a CPU-based linked-list architecture. Unlike [Billboards and particles](9045-billboards-and-particles.md) which rely on fixed 2D quads, or [Screen-Space Fluid Rendering Pipeline](14414-screen-space-fluid-rendering-pipeline.md) which uses GPU-accelerated screen-space techniques, PSR explicitly tracks spawn/die states and supports procedural centroid-based generation on the CPU [G].

### [Particle Systems](20144-particle-systems.md)
Particle systems model natural phenomena by generating thousands of discrete particles to simulate change over time, rather than displaying the entire volumetric dataset. Unlike volume or surface generation techniques that render all data, this method represents objects as clouds of primitive particles occupying their volumes, allowing for the simulation of dynamic effects like advection and diffusion.

### Particle-based Foam Rendering
*   **Definition:** Rendering of spray, foam, and bubble particles advected by fluid, using modified additive splatting with specific kernels and intensities [S1]. A post-processing step to enhance fluid realism by synthesizing spray, foam, and bubble particles [S1].
*   **Steps:** Splat particles into foam intensity image using modified additive splatting. Use different kernels for different particle types [S1]. Apply a curve to the foam intensity image to scale it into [0, 1] and compose it with rendering [S1]. Generate fluid-air mixtures at the crest of the wave [S1]. Generate fluid-air mixtures in the impact zone [S1].
*   **Parameters:** Foam particle intensity: Larger overall intensity to increase visibility [S1]. Spray particle intensity: Smaller intensity to make them less prominent [S1]. Bubble particle kernel: Hollow circle structure for convincing underwater appearance [S1]. Kernel radius: Typically 2 pixels, scaled based on particle depth in view [S1].

### Fluid Rendering with Refraction
*   **Definition:** Renders dynamic particle-based fluids using ellipsoids splatting, modeling reflection via PBR and refraction via thickness-dependent diffuse color using Beer's Law [S1].
*   **Steps:** Generate spherical fluid Gaussian kernels at each fluid particle [S1]. Set initial covariance $A_p$ by particle radius [S1]. Set normal $n_p$ to the surface normal of the nearest surface fluid particle from PBF simulation [S1]. Compute fluid thickness $\tau$ from modified splatting pipeline using additive blending instead of alpha blending [S1]. Shade deformed Gaussian kernels with material $\{d_p, s_p, \rho_p\}$ using Eq. (4) and splat into image $c_{bg}$ [S1]. Re-engineer nearly-soft shadows into the system [S1]. Combine $c_{bg}$ (solids/background) and $c_{fluid}$ (fluids) to achieve final rendering result [S1].
*   **Formula:** $d_p = e^{-k\tau_p} c_{bg_p}$. Where $d_p$ is the refraction color, $k$ is absorption coefficient, $\tau_p$ is fluid thickness at pixel $p$, and $c_{bg_p}$ is the background color [S1].
*   **Parameters:** $s_p = 1$ (specular material intensity for fluids) [S1]. $\rho_p = 0.05$ (roughness for fluids) [S1].

### Particle Map
*   **Definition:** A method using particle systems to model gaseous volumes, managing particles and illumination fields via a median k-dtree called a particle map, allowing inhomogeneous anisotropically scattering media and time evolution via fluid dynamics [S2].
*   **Steps:** Use a median k-dtree (particle map) to manage particles and their associated illumination field, storing information for associative searches [S2]. When a scattering event occurs, store related information in the particle map instead of a photon map [S2]. Distribute incident energy among particles near the point of interaction [S2]. Store only the energy that would be scattered into the viewing direction, sacrificing viewpoint independence to avoid the prohibitive cost of storing incident direction for nearby particles [S2]. Solve the integral transport equation and source radiance using particle maps via nearest neighbor queries [S2].

### Hybrid Particle-Grid Water
*   **Steps:** Combine particle simulation with grid velocity projection [S3]. After grid projection and particle step, sort particles by cell index [S3]. Create density, velocity, and signed-distance field (SDF) using weighted contribution of adjacent particles [S3]. Toggle rendering between density volume display and SDF raycasting display [S3].

### Camera-Following Particle System
*   **Steps:** Per-archetype weather particles spawn in a camera-following box, fall/drift, and wrap. Examples: Mars red dust storm, Titan methane drizzle, Io ash embers (additive), icy-body snow/crystals, faint Earth motes [S4, unofficial]. Airless regolith bodies get none. Count scales with a quality budget [S4, unofficial].

## Background
Particle-based rendering has evolved from simple billboard techniques for static geometry to complex, physics-driven simulations for dynamic fluids and gases [G]. Early methods focused on low-cost approximations using 2D textures facing the camera [G]. With the advent of GPU computing, techniques like SPH (Smoothed Particle Hydrodynamics) and PBF (Position-Based Fluids) enabled real-time simulation of complex fluid dynamics, which were then rendered using screen-space accumulation or splatting techniques to approximate continuous volumes [S1, S3]. The integration of these methods with modern rendering pipelines, such as 3D Gaussian Splatting, has further refined the visual quality of particle-based fluids, allowing for physically accurate reflection and refraction effects [S1].

## Sources
[S1] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] Part4 Chapter16 Fluid Simulation Demo, https://github.com/Razria93/Graphics_Study_Archive/issues/33, fetched 2026-10-26
[S4] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
