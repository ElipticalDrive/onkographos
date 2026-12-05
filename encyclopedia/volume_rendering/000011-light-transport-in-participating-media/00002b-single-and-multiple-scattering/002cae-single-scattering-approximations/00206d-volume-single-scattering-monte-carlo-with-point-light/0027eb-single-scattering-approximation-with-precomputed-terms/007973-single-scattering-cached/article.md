# Single-Scattering Cached

Also called: SSC, Single-Scattering with cached photon map

## Overview
Single-Scattering Cached (SSC) is a real-time volumetric rendering optimization for stationary light sources that eliminates the runtime cost of shadow ray integration by precalculating and discretizing the shadow term within a voxel grid [S1]. It builds on [Single Scattering Approximation with Precomputed Terms](4188-single-scattering-approximation-with-precomputed-terms.md) by storing the integral value of the shadow ray directly in the data structure, allowing rendering to proceed without casting shadow rays [S1]. Unlike [Single Scattering Estimation for Self-Shadowing](4744-single-scattering-estimation-for-self-shadowing.md), which may compute shadowing dynamically or with different approximations, SSC trades spatial resolution for significant computational speedup by caching the result of the single-scattering shadow integral [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric cloud dataset stored in OpenVDB format, a stationary directional light source, and camera parameters.
*   **Output:** A rendered frame with single-scattering illumination.

**Data Structures:**
The method uses an OpenVDB tree structure to store both density and precalculated shadow integrals [S1].
*   **Structure:** Hierarchical grid.
    *   Root: Max $(2^5)^3 = 32^3$ branches.
    *   Branch: Max $(2^4)^3 = 16^3$ leaves.
    *   Leaf: Max $(2^3)^3 = 8^3$ voxels.
*   **Storage:** Each voxel stores the cloud density and the precalculated integral sum of the shadow ray [S1].
*   **Optimization:** Areas where cloud density is zero are excluded from the structure to save memory [S1].
*   **Memory Impact:** The theoretical memory requirement doubles to store the integral sum parallel with density data. In practice, due to unfavorable padding of the leaf cell array in the hierarchical structure, the final data size is significantly higher. For the tested dataset, the final resolution cloud data size was 239 Megabytes compared to the original 62 Megabytes [S1].

**Algorithm Steps:**
1.  **Precalculation (Offline/Pre-render):**
    For each voxel in the grid, compute the single-scattering shadow integral along the direction of the stationary light source. Store this integral value discretized in the space of the single voxel [S1]. This step replaces the need for runtime shadow ray traversal.

2.  **Rendering (Per Frame):**
    1.  Cast a primary ray from the camera into the scene.
    2.  March along the primary ray, sampling the voxel grid.
    3.  For each sample point, retrieve the precalculated shadow integral value from the corresponding voxel [S1].
    4.  Compute the radiance contribution using the retrieved shadow value and the local density.
    5.  Accumulate color and opacity (alpha) until the alpha limit (e.g., 95%) is reached or the ray exits the volume [S1].

**Formulas:**
The specific radiance formula is not explicitly provided in the source text for SSC, but it relies on the precalculated integral value $I_{shadow}$ stored in the voxel. The source provides a general single-scattering coefficient modification formula used in the broader context of the paper (Eq. 6), which may be relevant to the weighting of inputs, though SSC specifically replaces the integral calculation with the lookup:
$$ l_b(tx_{ss}) = e^{-tx_{ss}} + s e^{-\frac{10}{5}} + 2s e^{-\frac{50}{5}} $$
*Note: The source states that for SSC, "no shadow ray is used because its results have been precalculated and discretized within a single voxel" [S1].*

**Parameters:**
*   **Quality Settings:** "High Quality" and "High Performance" settings exist. High Performance settings involve an increased primary ray length, which reduces detail [S1].
*   **Alpha Limit:** Sampling stops when accumulated alpha exceeds 95% [S1].

**Edge Cases and Pitfalls:**
*   **Density Multiplier:** Frame generation time is inversely proportional to the cloud density multiplier [S1]. Thinner clouds (lower density) result in slower performance because the optimization samples the denser structure with the primary ray only to the point where it is profitable; exceeding the alpha limit stops sampling, but lower density requires longer rays to accumulate sufficient alpha, increasing cost [S1].
*   **Detail Loss:** High performance settings (longer primary rays) cause a visible reduction in detail and significant darkening of directly illuminated areas in dense clouds [S1].
*   **Memory Padding:** The hierarchical structure's leaf cell array padding causes memory usage to exceed the theoretical 2x increase [S1].

## Subtopics

### Single-Scattering Brute Force
Single-Scattering Brute Force (SSBF) is an algorithm implementing single scattering without precalculation support, using brute force ray marching [S1]. It casts actual shadow rays at runtime, unlike SSC [S1]. A pitfall of SSBF is that a longer shadow ray reduces the detail of determining the brightness of a given cloud fragment [S1]. Performance-wise, SSBF has longer single frame render times with lower density multipliers compared to SSC. High performance settings in SSBF show visible reduction in detail and increased noise [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Frame generation time is inversely proportional to the cloud density multiplier [S1].
*   **Memory:** Theoretical memory requirement is doubled to store the integral sum parallel with density data. Practical memory is higher due to leaf cell array padding [S1].

**Measured Performance:**
Performance data from [S1] for a single frame generation:

| Density Multiplier | SSBF High Quality (ms) | SSBF High Perf (ms) | SSC High Quality (ms) | SSC High Perf (ms) |
| :--- | :--- | :--- | :--- | :--- |
| 1620 | 9.90 | 2.08 | 4.24 | 1.18 |
| 12.96 | 22.93 | 3.25 | 6.23 | 1.42 |

**Scaling:**
Slow performance is observed for each algorithm when rendering thinner clouds (lower density multipliers) [S1].

**Strengths and Limitations:**
*   **Strengths:** Eliminates the need for shadow rays during rendering, reducing computational complexity [S1]. High quality images are very similar to SSBF [S1].
*   **Limitations:** Trade-off of resolution for speed; limited spatial resolution for the shadow term due to discretization in a single voxel [S1]. High performance settings reduce detail and darken illuminated areas [S1].

**When to Use:**
Use for real-time rendering of volumetric clouds with stationary light sources where performance is critical and some loss of shadow detail is acceptable.

**When Not to Use:**
Do not use for dynamic light sources (shadow map/integral must be recalculated) or when high-fidelity shadow detail is required without performance penalties.

## Background
The method was introduced by M. Bajkowski and D. Szajerman in the paper "Single-Scattering and Multi-Scattering in Real-time Volumetric Rendering" presented at the International Conference on Computational Science (ICCS) in 2024 [S1]. The work is part of a series of optimizations for real-time volumetric cloud rendering, building upon single-scattering approximations and photon map techniques.

## Sources
[S1] Single-Scattering and Multi-Scattering in Real-time ..., https://www.iccs-meeting.org/archive/iccs2024/papers/148360159.pdf, fetched 2026-10-29
