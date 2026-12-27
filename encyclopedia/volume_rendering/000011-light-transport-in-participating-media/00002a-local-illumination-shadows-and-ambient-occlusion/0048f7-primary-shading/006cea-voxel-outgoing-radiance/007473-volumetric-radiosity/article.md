# Volumetric Radiosity

Also called: ラジオシティ

## Overview
Volumetric radiosity calculates global illumination in participating media by treating voxels as discrete elements in a radiosity calculation on pairs of elements, computed on a voxel-by-voxel basis [S1, unofficial]. It generalizes the concept of global illumination by treating light as energy exchange between discrete elements rather than wavelength [S2, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources.

**Data Structures:**
*   **Voxel Grid:** A 3D array where each voxel acts as a discrete element in the radiosity calculation [S1, unofficial].
*   **Form Factor Matrix:** Represents the geometric relationship between pairs of elements; its size becomes huge, leading to significant memory requirements [S2, unofficial].

**Steps:**
1.  **Discretization:** Divide the volume into a grid of voxels, treating each as a discrete element [S1, unofficial].
2.  **Form Factor Calculation:** Compute the geometric relationship between pairs of elements [S1, unofficial].
3.  **System Solution:** Solve the resulting linear system to determine the energy exchange for each voxel [S2, unofficial].
4.  **Shading:** Calculate the diffuse outgoing radiance of each voxel `v` as seen from the side of face normal `n`, using the computed cached irradiance [Parent]. Emission is added omnidirectionally [Parent].

**Formulas:** Not given in the sources.

**Parameters:**
*   **Voxel Resolution:** Determines the granularity of the discretization [S1, unofficial].
*   **Material Assumption:** The method assumes perfect diffuse reflection [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Scene Scale:** The method becomes impractical for large scenes due to the huge matrix size and the time required to solve it [S2, unofficial].
*   **Material Limitations:** The method assumes perfect diffuse reflection and is not suitable for specular reflections, refraction, or complex materials [S2, unofficial].
*   **Real-time Performance:** The high computational load makes it unsuitable for real-time applications [S2, unofficial].

# Pseudocode not given in the sources.

## Operating characteristics
*   **Time Complexity:** High. Solving the radiosity equation involves a large linear system that is computationally intensive [S2, unofficial].
*   **Memory Complexity:** High. The form factor matrix size becomes huge [S2, unofficial].
*   **Strengths:** High accuracy for diffuse inter-reflections in indoor spaces; foundational for global illumination concepts [S2, unofficial].
*   **Limitations:** Assumes perfect diffuse reflection; unsuitable for specular/refractive materials; impractical for large scenes; not suitable for real-time applications [S2, unofficial].
*   **When to Use:** Architectural visualization and indoor lighting research where high accuracy for diffuse surfaces is required [S2, unofficial].
*   **When Not to Use:** Real-time rendering, scenes with specular/refractive materials, and large-scale scenes [S2, unofficial].

## Background
Volumetric radiosity was developed in the 1980s by Michael Cohen and Donald Greenberg at Carnegie Mellon University for architectural visualization [S2, unofficial]. It was one of the first methods to generalize the concept of global illumination by discretizing inter-reflections of light energy as exchange between discrete elements [S2, unofficial]. It laid the foundation for later path tracing research [S2, unofficial].

## Sources
[S1] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
