# Spherically Symmetric Filters


## Overview
Spherically symmetric filters are a family of interpolation kernels used in direct volume ray casting that depend only on the distance from the origin, providing isotropic reconstruction properties [S1]. They differ from their parent [Windowed Sinc Interpolation](18705-windowed-sinc-interpolation.md) by replacing separable axis-aligned kernels with radially symmetric functions, which eliminates directional artifacts but may introduce sample-frequency ripple [S1].

## Shared principles
The fundamental mechanism of this family is radial symmetry [S1]. A filter $h$ is defined such that its value depends solely on the Euclidean distance $r$ from the center $(0,0,0)$:

$$h(x, y, z) = h_r(\sqrt{x^2 + y^2 + z^2})$$

where $h_r$ is the radial profile function [S1]. This ensures that the interpolation kernel is invariant under rotation, offering isotropy that separable filters lack [S1]. The primary trade-off is that achieving adequate rejection of sample-frequency ripple with reasonable computational cost is difficult; while isotropy is advantageous for very high-quality reconstruction, these filters tend to produce sample-frequency ripple [S1].

## Subtopics

### Windowed 3-Sinc Filter
The windowed 3-sinc filter is the spherically symmetric equivalent of the separable windowed sinc [S1]. It is defined as the inverse Fourier transform of a function that is one inside a unit sphere and zero outside [S1]. This distinguishes it from the separable sinc, which is the product of three 1D sinc functions [S1]. The radial profile $h_r$ for a filter with radius $r_m$ is given by [S1]:

$$h_r(r_m)(r) = [\alpha < 1] (1 + \cos(\pi \alpha)) (\sin \alpha - \alpha \cos \alpha) / \alpha^3$$

where $\alpha = r/r_m$ and $[\alpha < 1]$ is an indicator function that is 1 if $\alpha < 1$ and 0 otherwise [S1]. This filter is chosen when isotropic reconstruction quality is prioritized over computational efficiency or ripple suppression [S1].

## Background
Spherically symmetric filters were investigated in the context of evaluating reconstruction filters for volume rendering [S1]. The specific windowed 3-sinc variant and its mathematical derivation are described in [S1]. The analysis highlights that while spherical surfaces offer isotropic properties, they make it impossible to adequately reject sample-frequency ripple with filters of any reasonable cost compared to axis-aligned planes [S1].

## Sources
[S1] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
