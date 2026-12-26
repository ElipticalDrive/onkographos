# Voxel Shading via Convolution

Also called: Gaussian Lobe Convolution, Voxel Convolution, Voxel Shading for Indirect Illumination

## Overview
Voxel Shading via Convolution computes indirect illumination for a voxel by accounting for variations in embedded directions, scalar attributes, and the span of the accumulating view cone [S1, S2]. It sets itself apart from sibling methods by explicitly modeling the statistical distribution of surface normals and view directions as Gaussian lobes, allowing the BRDF, Normal Distribution Function (NDF), and view cone span to be convolved analytically rather than sampled discretely [S1, S2].

## How it works
**Inputs:**
- Voxel data containing the averaged normal vector $\mathbf{N}$ and its length $|\mathbf{N}|$ [S1, S2].
- The view cone parameters, specifically the aperture angle $\psi$ [S1, S2].
- A BRDF model, specifically the Phong BRDF decomposed into diffuse and specular components [S1, S2].

**Outputs:**
- The shaded color (radiance) for the voxel, accounting for indirect illumination [S1, S2].

**Data Structures:**
- **Voxel Normal Storage:** Each voxel stores an averaged normal vector $\mathbf{N}$ [S1, S2]. The magnitude $|\mathbf{N}|$ represents the coherence of the normals within the voxel volume [S1, S2].
- **View Cone:** Defined by its origin and aperture $\psi$ [S1, S2].

**Method Steps:**

1.  **Decompose BRDF into Gaussian Lobes:**
    The Phong BRDF is decomposed into two components: a large diffuse lobe and a specular lobe [S1, S2]. Both BRDF lobes are expressed as Gaussian lobes [S1, S2].

2.  **Compute the Normal Distribution Function (NDF):**
    The NDF is derived from the length of the averaged normal vector $|\mathbf{N}|$ stored in the voxel [S1, S2]. The variance $\sigma_n^2$ of the normal distribution is computed using the approach proposed by [Tok05] [S1, S2]. The source text provides the formula as:
    $$ \sigma_n^2 = 1 - \frac{|N|}{|N|} $$
    Note: The source text contains a typographical error, as $|N|/|N|$ equals 1, resulting in $\sigma_n^2 = 0$ [S1, S2]. Implementations typically interpret this as $\sigma_n^2 = 1 - |\mathbf{N}|^2$ [G].

3.  **Fit Distribution to View Cone:**
    The distribution of directions from a filtered voxel towards the origin of a view cone is assumed identical to the distribution of directions from the cone origin towards the voxel [S1, S2]. This distribution is represented by a Gaussian lobe with standard deviation $\sigma_v$:
    $$ \sigma_v = \cos(\psi) $$
    where $\psi$ is the view cone's aperture [S1, S2].

4.  **Convolve Components:**
    The final shading accounts for variations in embedded directions and scalar attributes, as well as the span of the accumulating cone, by convolving the BRDF lobes, the NDF, and the view cone span [S1, S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def compute_voxel_shading_params(voxel_normal, cone_aperture, brdf_diffuse_sigma, brdf_specular_sigma):
    # Step 1: Compute NDF variance from averaged normal length
    # Source formula: sigma_n^2 = 1 - |N| / |N| [S1, S2]
    # Note: Source contains a typo; |N|/|N| = 1. Standard interpretation is 1 - |N|^2 [G]
    norm_length = norm(voxel_normal)
    sigma_n_sq = 1.0 - norm_length * norm_length
    if sigma_n_sq < 0.0:
        sigma_n_sq = 0.0

    # Step 2: Fit view cone distribution
    # sigma_v = cos(psi) [S1, S2]
    sigma_v_sq = math.cos(cone_aperture) ** 2

    # Step 3: Convolve BRDF, NDF, and View Cone
    # Convolution of independent Gaussian distributions sums their variances [G]
    # Diffuse contribution variance
    diffuse_var = brdf_diffuse_sigma ** 2 + sigma_n_sq + sigma_v_sq
    # Specular contribution variance
    specular_var = brdf_specular_sigma ** 2 + sigma_n_sq + sigma_v_sq

    # Step 4: Integrate convolved lobes to compute radiance
    # The exact integration formula is not provided in the sources [S1, S2]
    # return integrate_gaussian_lobe(diffuse_var, specular_var, ...)
    return {
        "diffuse_sigma": math.sqrt(diffuse_var),
        "specular_sigma": math.sqrt(specular_var)
    }
```

**Edge Cases and Pitfalls:**
- **Source Formula Ambiguity:** The formula $\sigma_n^2 = 1 - \frac{|N|}{|N|}$ is mathematically degenerate (always 0 for non-zero $N$) [S1, S2]. Implementers must rely on the context of [Tok05] to interpret this as $\sigma_n^2 = 1 - |\mathbf{N}|^2$ [G].
- **View Cone Aperture Bounds:** The cosine function in $\sigma_v = \cos(\psi)$ assumes $\psi$ is in radians and within $[0, \pi/2]$ [G]. Values outside this range require clamping to prevent negative or complex standard deviations [G].

## Operating characteristics
- **Time Complexity:** The convolution of Gaussian lobes is computed analytically in constant time relative to the number of samples, as the product or convolution of Gaussians is closed-form [G].
- **Memory Complexity:** Requires storing the averaged normal vector $\mathbf{N}$ in each voxel [S1, S2].
- **Strengths:** Handles glossy reflections via the specular lobe convolution [S1, S2].
- **Limitations:** Relies on the Gaussian approximation, which may not accurately represent sharp features or highly anisotropic distributions [G].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Voxel Shading via Convolution was introduced in the context of Interactive Indirect Illumination Using Voxel Cone Tracing [S1, S2]. It builds on the work of [Fou92] and [HSRG07] regarding the convolution of lobe shapes for shading [S1, S2]. The NDF computation is based on the approach by [Tok05] [S1, S2]. The method is part of the broader Voxel Cone Tracing pipeline, specifically addressing the shading step by convolving BRDF, NDF, and view cone span to account for variations in embedded directions and scalar attributes [S1, S2].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S2] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
