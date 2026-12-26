# Distance to Hypertextures

Also called: Detail via thickness, Fractal noise deformation, Hypertexture, Hypertexture 3D, Hypertexture noise

## Overview
Distance to Hypertextures adds procedural detail to a surface object by treating it as having a finite thickness (a 'fuzzy' region) rather than a zero-thickness boundary [S1, unofficial]. It uses a characteristic function to define the object's interior, exterior, and transition zone [S1, unofficial]. The technique evaluates procedural texture synthesis within a volumetric region around the object rather than only on the surface [S2, unofficial]. This method enables sphere tracing with distance bounds by deforming implicit surfaces via procedural noise added to the function's range instead of the domain [S3].

## How it works
**Inputs:**
- $\vec{x}$: Point in $\mathbb{R}^3$ [S1, unofficial].
- $D(\vec{x})$: Signed distance function to a simple proxy surface [S1, unofficial].
- $E$: Thickness of the hypertexture layer [S1, unofficial].
- $a, b$: Noise amplitude and frequency parameters [S1, unofficial].
- $\varepsilon$: Smoothing threshold parameter [S1, unofficial].
- $\alpha$: Spectral exponent for fractal noise [S3].
- $n$: Number of octaves for band-limited noise [S3].

**Outputs:**
- $\text{density}(\vec{x}) \in [0, 1]$: The value of the characteristic function [S1, unofficial].

**Data Structures:**
- $\Gamma(i,j,k)$: Array of random unit vectors for solid noise generation [S3].
- $f(\vec{x})$: Cubic Gaussian approximation kernel for soft objects [S3].

**Steps:**

1. **Define Proxy Distance:** Compute the distance $D(\vec{x})$ from $\vec{x}$ to the base proxy surface. For a sphere of radius $R$, $D(\vec{x}) = \|\vec{x}\| - R$ [S1, unofficial].

2. **Generate Band-Limited Solid Noise:** Compute the base noise function $\text{noise}(\mathbf{x})$ using band-limited solid noise interpolation [S3]:
   $$ \text{noise}(\mathbf{x}) = \sum_{i=-1}^{1} \sum_{j=-1}^{1} \sum_{k=-1}^{1} \Gamma(i,j,k) \cdot f(\mathbf{x} - (i,j,k)) $$
   where $f$ is the cubic Gaussian approximation [S3].

3. **Generate Fractal Noise:** Compute the fractal noise $\text{noise}_\alpha(\mathbf{x})$ by summing scaled octaves [S3]:
   $$ \text{noise}_\alpha(\mathbf{x}) = \sum_{i=0}^{n} \frac{\text{noise}(2^i \mathbf{x})}{2^{i\alpha}} $$
   Note: For $1/f$ noise ($\alpha=1$), the function is not Lipschitz if unbounded; it must be band-limited to a finite $n$ to remain Lipschitz for sphere tracing [S3].

4. **Compute Density:** Evaluate the characteristic function using the smoothing step function $\chi$ [S1, unofficial]:
   $$ \text{density}(\vec{x}) = \chi\left( -\frac{D(\vec{x})}{E} + a \cdot \text{noise}(b \cdot \vec{x}) \right) $$
   where $\chi(x) = \text{smoothStep}(0.5 - \varepsilon, 0.5 + \varepsilon)$ [S1, unofficial].

5. **Interpret Result:**
   - If $\text{density}(\vec{x}) = 0$, $\vec{x}$ is outside the object [S1, unofficial].
   - If $\text{density}(\vec{x}) = 1$, $\vec{x}$ is strictly inside [S1, unofficial].
   - If $0 < \text{density}(\vec{x}) < 1$, $\vec{x}$ is in the fuzzy transition zone where hypertexture detail is visible [S1, unofficial].

**Parameters:**
- $E$: Thickness of the hypertexture layer [S1, unofficial].
- $a, b$: Noise amplitude and frequency [S1, unofficial].
- $\varepsilon$: Smoothing threshold [S1, unofficial].
- $\alpha$: Spectral exponent. $\alpha=0$ is white noise, $\alpha=1$ is $1/f$ noise, $\alpha=2$ is Brownian motion [S3].
- $n$: Number of octaves. Must be finite for Lipschitz continuity in $1/f$ noise [S3].

**Edge Cases and Pitfalls:**
- **Lipschitz Continuity:** Unbounded $1/f$ noise is not Lipschitz. It must be band-limited to a finite number of octaves $n$ to ensure the Lipschitz constant exists, which is required for safe sphere tracing [S3].
- **Computational Cost:** High computational cost due to noise evaluation. Optimization involves predicting if adding a noise octave will push the point outside the hypertexture thickness, allowing premature termination of calculations [S1, unofficial].
- **Lipschitz Constants:** For $1/f$ noise, $Lip_{1/f} = 3$ [S3]. For Brownian motion ($\alpha=2$), $Lip_{B} = 3(2^{1-n} - 1) \approx 6$ [S3]. The composition Lipschitz constant is $Lip_{noise} = Lip_f \cdot Lip_\Gamma = \frac{3}{2} \cdot 2 = 3$ [S3].

## Subtopics

### On-the-Fly Distance Field & Hypertexture Lookup
A variant where the distance field is derived from the mesh on the fly on the GPU, and the surface vicinity is used for hypertexture lookups [S4, unofficial]. It uses 20 octaves of Perlin noise for shading and complex materials [S4, unofficial]. For cloud simulation with multiple scattering, 5 octaves of Perlin noise were used [S4, unofficial]. Due to complex GPU computations, frame rates can be around 20 FPS for a $1024^3$ volume [S4, unofficial].

## Operating characteristics
- **Time Complexity:** High. The method is computationally expensive due to the evaluation of fractal noise over multiple octaves [S1, unofficial].
- **Memory Complexity:** Not given in the sources as a general formula. The referenced implementation used a 4 MB node pool and a 430 MB brick pool [S4, unofficial].
- **Performance:** In on-the-fly GPU implementations, frame rates can be around 20 FPS for a $1024^3$ volume [S4, unofficial].
- **Strengths:** Adds high-frequency procedural detail without increasing geometric complexity; allows for sphere tracing with distance bounds [S2, unofficial][S3].
- **Limitations:** High computational cost; requires careful handling of Lipschitz constants for stable ray marching [S1, unofficial][S3].

## Background
The concept of hypertextures was proposed by Perlin [PH89] [S2, unofficial]. It was inspired by methods for adding relief to surfaces without increasing geometry cost, using procedural texture synthesis evaluated within a volumetric region around the object [S2, unofficial]. The method has been used in various rendering contexts, including cloud simulation with multiple scattering [S4, unofficial]. In that specific application, 5 octaves of Perlin noise were used, whereas general shading and complex materials utilized 20 octaves [S4, unofficial].

## Sources
[S1] GigaVoxels, librairie et kit de développement sur GPU pour l'exploration temps-réel et visuellement réaliste d'immenses scènes détaillées à base de SVO, https://hal.science/hal-00766682v1, fetched 2026-10-26 (unofficial)
[S2] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S3] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S4] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
