# Dynamic Representation
Also called: Basis & Coefficients motion, Polynomial motion
## Overview
Builds on [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md), Dynamic Representation methods parameterize volumetric data evolution over time to reduce memory and bandwidth compared to storing discrete temporal sequences [G]. The family comprises two variants compared in recent Gaussian Splatting compression frameworks: polynomial motion and basis & coefficients motion [S1]. Polynomial motion uses time-varying opacity, while basis & coefficients motion uses time-invariant opacity [S1]. Polynomial motion achieves better rendering quality with fewer parameters (3.6M vs 11M) [S1].
## Shared principles
## Subtopics

### Polynomial Motion
Models volume evolution using polynomial functions to parameterize time-varying opacity [S1]. It is chosen when higher rendering quality and lower parameter count are prioritized [S1]. It sets itself apart from the basis & coefficients variant by using time-varying opacity and achieving better quality with fewer parameters (3.6M vs 11M) [S1].

### Basis & Coefficients Motion
Represents volume evolution using a fixed set of spatial basis functions with time-invariant coefficients [S1]. It is chosen when spatial structure stability is prioritized over parameter count minimization [G]. It differs from polynomial motion by maintaining time-invariant opacity and requiring more parameters (11M) [S1].

## Background
The concept has been revisited in modern Gaussian Splatting compression frameworks to balance rendering quality and parameter count for time-varying datasets [S1]. Early volumetric approaches typically stored discrete temporal frames, which proved inefficient for large datasets [G].
## Sources
[S1] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
