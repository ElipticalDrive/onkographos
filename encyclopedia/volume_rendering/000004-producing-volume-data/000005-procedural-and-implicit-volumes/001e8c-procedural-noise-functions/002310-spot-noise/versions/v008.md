# Spot Noise

Also called: Impulse convolution noise, Sp. convo. noise, Sparse Convolution Noise

## Overview
Spot noise is a procedural noise method introduced by van Wijk in 1991 to generate stochastic textures for visualizing scalar and vector fields over surfaces [S1, S4, S5]. It is an explicit form of sparse convolution noise where a uniform distribution of impulses is convolved with an arbitrary kernel [S3, unofficial][S4]. Unlike gradient-based noises like Perlin or Simplex, which rely on lattice interpolation, spot noise achieves direct spectral control by matching the noise spectrum to the chosen kernel's spectrum [S1, S4, S5]. It is particularly suited for texture mapping on parametric surfaces, texture synthesis over curved surfaces as an alternative to solid noise, and local control by variation of the spot [S1, S4].

## How it works
**Inputs:**
*   Query point $\mathbf{P}$ in 2D or 3D space [G].
*   Kernel function $k(\mathbf{x})$ with a defined radius $R$ [S1].
*   Poisson impulse density $\lambda$ (average number of impulses per unit volume/area) [G].

**Outputs:**
*   Scalar noise value $N(\mathbf{P})$ [S1].

**Data Structures:**
*   **Virtual Grid:** A grid where cell size equals the kernel radius $R$ [S1]. This grid is not stored explicitly but computed on the fly to accelerate neighbor lookup [G].
*   **Impulse Buffer:** A list of impulses $(\mathbf{x}_i, a_i)$ generated for the relevant grid cells [G].

**Steps:**
1.  **Grid Lookup:** Determine the grid cell containing $\mathbf{P}$ [G]. Identify the cell and its immediate neighbors (in 2D: 3x3; in 3D: 3x3x3) [G].
2.  **Impulse Generation:** For each relevant grid cell, generate Poisson impulses [S1].
    *   Use the grid cell coordinates $(c_x, c_y, c_z)$ to seed a pseudo-random number generator (PRNG) [S1, S4, S5].
    *   Generate impulses with random positions $\mathbf{x}_i$ uniformly distributed within the cell and random uncorrelated intensities $a_i$ [S1, S4, S5].
3.  **Kernel Splatting:** Initialize $N(\mathbf{P}) = 0$ [G].
4.  **Contribution Summation:** For each impulse $(\mathbf{x}_i, a_i)$ generated in step 2:
    *   Calculate the distance vector $\mathbf{d}_i = \mathbf{P} - \mathbf{x}_i$ [G].
    *   If $|\mathbf{d}_i| \le R$, add the weighted kernel contribution:
        $$ N(\mathbf{P}) \leftarrow N(\mathbf{P}) + a_i \cdot k(\mathbf{d}_i) $$
    *   [G] If the kernel is separable or has compact support, this check can be optimized.
5.  **Return:** The accumulated value $N(\mathbf{P})$ [G].

**Kernel Construction (Optional):**
To achieve a specific power spectrum, the kernel $k$ can be constructed via Fourier spectral synthesis [S1, S4, S5]:
1.  Generate white random noise in the frequency domain [S1].
2.  Filter with the desired spectral profile [S1].
3.  Inverse Fourier transform to the spatial domain [S1].
4.  Multiply by a spatial window to produce the kernel $k$ [S1, S4, S5].

**Parameters:**
*   **Kernel Radius ($R$):** Determines the support of the kernel and the virtual grid cell size [S1, S5].
*   **Impulse Density ($\lambda$):** Controls the frequency of impulses. Higher density reduces visible kernel structures but increases computation [S1, S4, S5].

**Edge Cases and Pitfalls:**
*   **Kernel Valleys:** Kernels constructed via spectral filtering often do not monotonically decay from the origin. At low impulse densities, "valleys" in the kernel become visible as structures, violating the "structureless" definition of noise [S5].
*   **Performance:** Spot noise is generally slower than a single octave of Perlin noise due to the overhead of generating impulses and splatting kernels [S1, S4, S5].
*   **Non-periodicity:** The method is non-periodic by default, which is beneficial for surface noise but requires careful handling for tiled textures [S5].

## Subtopics

### [Worley Noise](1726-worley-noise.md)
Worley noise is a procedural noise function that generates cellular patterns by computing the distance from a query point to the nearest randomly scattered feature points. It solves the problem of creating textures with sharp, distinct boundaries and internal detail, such as rock, brick, crater, or skin patterns, which are difficult to achieve with smooth gradient-based noises like Perlin. Unlike its siblings, it relies on spatial proximity to discrete points rather than interpolation of lattice gradients, resulting in faceted, Voronoi-like structures.

### [Locally Controlled Spot Noise](4599-locally-controlled-spot-noise.md)
Locally Controlled Spot Noise (LCSN) is a procedural noise method that generates structured patterns by convolving a non-uniform distribution of impulses with a kernel composed of multiple ellipsoidal Gaussian functions. It extends standard Spot Noise by allowing spatial control over impulse density and kernel orientation/scale via underlying data fields, enabling the synthesis of fuzzy surface details. Unlike standard Spot Noise which uses a uniform impulse distribution, LCSN rejects impulses based on a local density factor, making it suitable for authoring textures where feature density varies across the domain.

### [Gabor Noise](16982-gabor-noise.md)
Gabor noise is a procedural noise function that generates band-limited, anisotropic or isotropic patterns by convolving a sparse set of random impulses with a Gabor kernel. It solves the problem of visible kernel structures common in general sparse convolution noise at low densities, while providing explicit spectral control over orientation, frequency, and bandwidth. Unlike its sibling [Locally Controlled Spot Noise](4599-locally-controlled-spot-noise.md), which allows spatial variation of kernel parameters, standard Gabor noise typically uses fixed or globally varied parameters to define a specific power spectrum.

### [Random Spots Noise](18072-random-spots-noise.md)
Random Spots Noise is a procedural noise function that generates random spots within a 3D grid cell, supporting multiple shapes (step, linear, quadratic) and jitter. It solves the problem of generating organic, spot-like structures for volume rendering by evaluating a 3x3x3 neighborhood of grid cells and applying a shape function to each spot's distance. Unlike its sibling [Worley Noise](1726-worley-noise.md), which explicitly computes geometric distances to scattered feature points to create distinct cell boundaries, Random Spots Noise generates spots within grid cells using deterministic seeds, creating isolated spot intensities. It builds on [Spot Noise](2959-spot-noise.md) by defining a specific sparse convolution kernel where impulses are placed deterministically within grid cells.

### GPU Sparse Convolution Noise (Point Rendering)
A GPU implementation based on point rendering (splatting) of sparse convolution noise with a cubic kernel [S4]. Presented by Frisvad and Wyvill [FW07]. This variant leverages graphics hardware to accelerate the splatting process, addressing the performance limitations of CPU-based implementations [S4]. [GPU Sparse Convolution Noise](1727-gpu-sparse-convolution-noise-point-rendering.md)

## Operating characteristics
*   **Time Complexity:** Evaluation is $O(1)$ per point on average, assuming a fixed kernel radius and impulse density, but the constant factor is higher than Perlin noise due to impulse generation and splatting overhead [S1, S4, S5].
*   **Memory Complexity:** $O(1)$ storage requirements, as impulses are generated on the fly using a seeded PRNG based on grid coordinates [S5].
*   **Performance:** Generally slower than a single octave of Perlin noise [S1, S4, S5]. Speed can be improved via GPU splatting [S4].
*   **Strengths:** Direct spectral control via kernel choice; non-periodic; minimal storage; supports surface noise and setup-free surface noise [S1, S4, S5].
*   **Limitations:** Kernels may exhibit visible structures (valleys) at low densities; slower than gradient-based noises; requires careful kernel design to avoid artifacts [S1, S4, S5].
*   **When to Use:** When specific spectral properties are required, or for surface noise on parametric surfaces where solid noise is problematic [S1, S4, S5].
*   **When Not to Use:** When performance is critical and spectral control is not required; when a "structureless" appearance is mandatory at low densities without high impulse counts [S1, S4, S5].

## Background
Spot noise was introduced by J.J. van Wijk in 1991 as a method for generating stochastic textures for the visualization of scalar and vector fields over surfaces [S1, S4, S5]. It is an explicit form of sparse convolution noise, a framework introduced by Lewis between 1984 and 1991 [S1, S4, S5]. Van Wijk's work highlighted concepts such as texture mapping on parametric surfaces, texture synthesis over curved surfaces as an alternative to solid noise, and local control by variation of the spot [S1, S4, S5]. The method has been extended by Gabor noise (Lagae et al., 2009) and Locally Controlled Spot Noise, and implemented on GPUs by Frisvad and Wyvill (2007) [S1, S4, S5].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S3] Volumetric Spot Noise for Procedural 3D Shell Texture Synthesis, https://hal.science/hal-02413269v1, fetched 2026-10-26 (unofficial)
[S4] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S5] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
