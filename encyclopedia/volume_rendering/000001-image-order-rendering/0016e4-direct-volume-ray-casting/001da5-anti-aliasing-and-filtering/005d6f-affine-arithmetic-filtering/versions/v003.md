# Affine Arithmetic Filtering
Also called: Affine Arithmetic for Shader Averaging, Heidrich et al. filtering
## Overview
Affine Arithmetic Filtering builds on [Anti-Aliasing and Filtering](1574-anti-aliasing-and-filtering.md) and computes the average value of a procedural shader over a finite area while providing a rigorous mathematical error bound [S1, S2]. It distinguishes itself from sibling anti-aliasing techniques by operating directly on procedural shader representations using affine arithmetic rather than discrete sampling or rasterization coverage [S1, S2].
## How it works
**Inputs and Outputs:**
*   **Input:** A procedural shader function $f(\mathbf{x})$ and a finite spatial area (e.g., pixel footprint) over which to compute the average [S1, S2].
*   **Output:** The averaged shader value over the area and its associated error bound [S1, S2].
**Data Structures:** Not given in the sources.
**Steps:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Not given in the sources.
## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths and Limitations:** Provides a rigorous error bound for procedural shader averaging [S1, S2].
*   **When to use:** When filtering procedural textures and an analytical expression of the noise variance is available [S1, S2].
*   **When not:** Not given in the sources.
## Background
Affine Arithmetic Filtering was presented by Heidrich et al. in [HSS98] [S1, S2]. It is part of the broader investigation into general methods for filtering procedural textures [S1, S2].
## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
