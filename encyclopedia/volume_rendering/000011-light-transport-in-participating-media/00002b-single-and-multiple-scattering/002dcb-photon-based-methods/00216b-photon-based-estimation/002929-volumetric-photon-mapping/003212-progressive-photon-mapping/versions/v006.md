# Progressive Photon Mapping

Also called: Multipass Photon Mapping, PPM

## Overview
Progressive Photon Mapping (PPM) is a volume rendering technique for participating media that produces unbiased renderings by iteratively refining radiance estimates through multiple passes [S2, unofficial]. It distinguishes itself from standard photon mapping by continuously reducing both variance (noise) and bias (expected error) as the number of passes increases, allowing the solution of the full radiative transfer equation without simplifications like single-scattering assumptions [S2, unofficial].

## How it works
**Numbered Steps:**
1. Initialize an accumulated radiance buffer to zero [G].
2. For each pass $i$ from $1$ to $N$:
   a. Emit photons into the volume and store interactions in an independent photon map specific to pass $i$ [S1][S2, unofficial].
   b. Perform radiance estimation at shading points using the current pass's photon map [S2, unofficial].
   c. Accumulate the radiance estimate into the global buffer [S2, unofficial].
3. After $N$ passes, compute the final radiance by averaging the accumulated estimates across all passes [S2, unofficial].

**Formulas:**
Let $\bar{\epsilon}_N$ be the average error over $N$ passes [S2, unofficial]. Convergence requires:
$$ Var[\bar{\epsilon}_N] \to 0 \quad \text{and} \quad E[\bar{\epsilon}_N] \to 0 \quad \text{as} \quad N \to \infty $$
The variance and expected value of the average error are:
$$ Var[\bar{\epsilon}_N] = \frac{1}{N^2} \sum_{i=1}^{N} Var[\epsilon_i] $$
$$ E[\bar{\epsilon}_N] = \frac{1}{N} \sum_{i=1}^{N} E[\epsilon_i] $$
where $\epsilon_i$ represents the error of radiance estimation in pass $i$ [S2, unofficial].

**Parameters:**
- $N$: Total number of passes [G].
- $R_i$: Kernel radius used for radiance estimation in pass $i$ [G].

**Edge Cases and Pitfalls:**
- There is a trade-off between noise and bias in the radiance estimation [S2, unofficial].
- The emission term is usually not solved using photon mapping [S2, unofficial].
- Precision issues may arise if the kernel radius becomes too small relative to the voxel size or photon density [G].
- The main idea is to increase the variance in each step such that it averages to zero, which allows decreasing the radius $R_i$ used for radiance estimates, thereby reducing the expected error (bias) [S2, unofficial].

## Subtopics

### [Progressive Photon Beam Mapping](7795-progressive-photon-beam-mapping.md)
Progressive Photon Beam Mapping is a volumetric light transport method that eliminates the memory limitations of traditional photon mapping by replacing the single huge volumetric photon map with many small, iteratively generated photon maps. It builds on [Progressive Photon Mapping](6672-progressive-photon-mapping.md) by applying a multipass strategy where each small photon map is used to update shading point contributions and then discarded, thereby improving practicality for participating media.

## Operating characteristics
- **Convergence:** Produces unbiased results, but convergence requires the number of passes $N$ to approach infinity [S2, unofficial].
- **Strengths:** Handles complex illumination and multiple scattering without simplifications [S2, unofficial].
- **Limitations:** High computational cost due to multiple passes; trade-off between noise and bias requires careful tuning of radius decay [S2, unofficial].

## Background
Progressive Photon Mapping was proposed by Hachisuka et al. in 2008 [HOJ08] and later reformulated by Knaus et al. in 2011 [KZ11] [S2, unofficial]. It inherits properties from standard photon mapping by Jensen (1996) [Jen96] and is capable of rendering complex illumination in participating media [S2, unofficial].

## Sources
[S1] Real-time volume rendering for three-dimensional fetal ultrasound using volumetric photon mapping., https://doi.org/10.1186/s42492-024-00177-4, fetched 2026-10-26
[S2] A Comparison of Volumetric Illumination Methods by Considering their Underlying Mathematical Models, https://ep.liu.se/ecp/094/005/ecp13094005.pdf, fetched 2026-10-28 (unofficial)
