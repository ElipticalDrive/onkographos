# Automatic Shader Level-of-Detail

Also called: Automatic Shader LOD

## Overview
Automatic Shader Level-of-Detail is a method for automatic shader level-of-detail using an automatic system for shader simplification [S1, S2]. It solves the problem of maintaining target frame rates for procedural textures by dynamically adjusting shader complexity [S1, S2]. It sets itself apart from manual LOD techniques by automating the simplification process, building on [Time-critical level-of-detail selection](9455-time-critical-level-of-detail-selection.md).

## How it works
Inputs and outputs: Not given in the sources.
Data structures: Not given in the sources.
Numbered steps: Not given in the sources.
Formulas: Not given in the sources.
Parameters: Not given in the sources.
Edge cases and pitfalls: Not given in the sources.
Pseudocode: Not given in the sources.

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance: Not given in the sources.
Scaling: Not given in the sources.
Strengths and limitations: Not given in the sources.
When to use it and when not: Not given in the sources.

## Background
Origin: The method was presented by Olano et al. in [OKS03] [S1, S2].
History and development: It is part of a broader investigation into filtering procedural textures, which also includes earlier work by Heidrich et al. on using affine arithmetic to obtain an average value of a procedural shader with an error bound over a finite area [S1, S2].
Where it is used: Not given in the sources.

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
