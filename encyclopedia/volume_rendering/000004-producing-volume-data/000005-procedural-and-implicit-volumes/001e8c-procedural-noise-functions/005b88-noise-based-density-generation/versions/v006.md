# Noise-based Density Generation
## Overview
This family encompasses techniques for generating volumetric density fields by evaluating procedural noise functions at query points in 3D space [G]. It solves the problem of creating complex, organic, or stylized volumetric structures without requiring large storage for voxel grids [G]. It differs from sibling methods like [Procedural Volume Rendering with Noise Perturbation](1370-procedural-volume-rendering-with-noise-perturbation.md), which warps existing data, and [Noise Application](18254-noise-application.md), which adds statistical variance to measurements, by directly synthesizing the spatial density values themselves [G].
## Shared principles
This family builds on the [Procedural Noise Functions](1799-procedural-noise-functions.md) shared principles [G].
## Subtopics

### [Procedural Volume Rendering with Noise Perturbation](1370-procedural-volume-rendering-with-noise-perturbation.md)
**What it is:** Enhances coarse, low-resolution macrostructure volumes at render time by introducing high-frequency microstructure details without increasing the underlying voxel resolution. It achieves this by perturbing either the texture coordinates used to sample the volume data or the optical properties evaluated during shading, using a small 3D procedural noise volume.
**What sets it apart:** Unlike sibling methods that generate density directly from noise functions (e.g., [Perlin-Worley Noise for Cloud Density](7139-perlin-worley-noise-for-cloud-density.md)), this method warps an existing dataset or its appearance, allowing a coarse model to appear equivalent to a dataset with at least one hundred times the resolution.
**When to choose it:** Not given in the sources [G].

### [Noise-based 2D Fire](2697-noise-based-2d-fire.md)
**What it is:** Generates a procedural fire texture by combining Voronoi and Perlin noise fields to create organic, turbulent structures. It produces visually convincing fire patterns without the computational cost of full fluid dynamics simulations.
**What sets it apart:** Not given in the sources [G].
**When to choose it:** Not given in the sources [G].

### [Perlin-Worley Noise for Cloud Density](7139-perlin-worley-noise-for-cloud-density.md)
**What it is:** Generates the base density field for volumetric clouds by combining Perlin noise (for overall shape and connectedness) with Worley noise (for billowiness and cellular structure). It is implemented as a 3D texture generated on the CPU and sampled on the GPU.
**What sets it apart:** Differs from simple Perlin noise approaches by using Worley noise to modulate the Perlin output, creating more realistic, fluffy cloud edges, and from pure Worley approaches by retaining the smooth, connected structures of Perlin noise.
**When to choose it:** Not given in the sources [G].

### [Cartoon Cloud Density Generation](8309-cartoon-cloud-density-generation.md)
**What it is:** Is a procedural method for generating stylized, cartoon-style cloud densities by combining independent multi-octave noise sets with geometric envelopes and vertical profiles. It solves the problem of creating volumetric clouds that exhibit a distinct "blocky" or stylized aesthetic consistent with voxel-based or low-poly game art, while maintaining continuous density fields to avoid rendering artifacts.
**What sets it apart:** Differs from its sibling [Perlin-Worley Noise for Cloud Density](7139-perlin-worley-noise-for-cloud-density.md) by explicitly separating macro structure, body puffs, edge details, and flow into independent noise lattices, and by applying a final quantization step to create discrete cartoon shading levels.
**When to choose it:** Not given in the sources [G].

### [Line-Based Pipe Volume Generation](16974-line-based-pipe-volume-generation.md)
**What it is:** Generates a 3D volume density field along predefined line paths using OpenSimplex noise to create pipe-like cave structures, which are later meshed via marching cubes.
**What sets it apart:** Differs from general noise-based density generation by anchoring the procedural noise to specific geometric line segments rather than evaluating noise over a uniform grid or volume independently of geometry.
**When to choose it:** Not given in the sources [G].

### [Voxel Noise/Checkerboard Application](17946-voxel-noise-checkerboard-application.md)
**What it is:** Generates a deterministic, binary 3D checkerboard pattern by evaluating the parity of the sum of integer grid coordinates derived from a scaled input position. It serves as a high-frequency, low-cost procedural density or material mask, providing sharp, discontinuous transitions between cells.
**What sets it apart:** Unlike smooth gradient noise methods, this approach relies on discrete integer arithmetic to switch between two states.
**When to choose it:** Not given in the sources [G].

### [Noise Application](18254-noise-application.md)
**What it is:** Simulates realistic detector noise in projection data by modeling photon counting statistics as a Poisson distribution, or by adding Gaussian noise. It solves the problem of generating synthetic data that reflects the statistical limitations of physical X-ray detectors, which is essential for training robust reconstruction algorithms.
**What sets it apart:** Unlike procedural density generation which creates spatial texture, this method operates on the measurement domain (projections) or point cloud geometry to introduce statistical variance.
**When to choose it:** Not given in the sources [G].

### Geometry-Aware Noise Injection
**Definition:** A noise injection method that ensures multi-view consistency by assigning Gaussian noise to mesh vertices and rasterizing it, avoiding the view-inconsistency of 2D pixel-space noise [S1, unofficial].
**Steps:** For each feature layer at resolution $N^2$, extract the underlying geometry using marching cubes based on the predicted density [S1, unofficial]. Set the volume resolution to $N^3$ accordingly [S1, unofficial]. Assign independent Gaussian noise at each vertex of the extracted mesh [S1, unofficial]. Render the noise map via rasterization from the same viewpoint [S1, unofficial]. Inject the resulting noise to each layer before non-linear activation [S1, unofficial].
**Pitfalls:** This process requires a proper density function, so standard per-pixel noise is kept during training, and geometry-aware noise is only applied at inference time [S1, unofficial]. Compared to models without noise injection, it captures more stochastic details but is slower due to multi-scale marching-cube and rasterization, and quality is constrained by learned geometry [S1, unofficial].
**When to choose it:** Not given in the sources [G].

### Chunk Explosion Density Update
**Definition:** A parallel job that updates noise density values within a spherical region (explosion) in a chunk's noise map [S2, unofficial].
**Steps:** Execute job: map index to `pos = float3(index / (size * size), index / size % size, index % size)`; if `math.distance(pos, explosionOrigin) < explosionRange`, set `noiseMap[index] = newDensity` [S2, unofficial].
**Pitfalls:** Not given in the sources [G].
**When to choose it:** Not given in the sources [G].

## Background
Recent developments include geometry-aware noise injection for neural radiance fields (NeRFs) to improve multi-view consistency [S1, unofficial]. The specific application of these noise functions to volumetric density generation, particularly for clouds and organic structures, evolved in the 2000s and 2010s, with notable implementations like Perlin-Worley hybrids for cloud modeling [G]. Not given in the sources for earlier history [G].

## Sources
[S1] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S2] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
