# Separable Gaussian and Cosine Bell Filters

Also called: Cosine Bell, Cosine Bell Filter, Raised Cosine Filter

## Overview
This family provides separable and spherically symmetric reconstruction filters for splatting, primarily used in volume rendering [S1]. It is distinguished from its parent [Raised Cosine Splatting](9916-raised-cosine-splatting.md) by offering specific functional forms (Gaussian and Cosine Bell) that allow for efficient 1D separable implementation or exact spherical symmetry, rather than relying on a single radial basis function with a covariance correction [G].

## Shared principles
The core mechanism involves evaluating a filter function $h$ based on the distance of a sample point from the splat center [G]. The family is divided into two structural categories:
1. **Separable Filters**: These are defined by a 1D function $h_s(x)$ applied independently along each axis [S1]. The 3D filter value is the product of the 1D values: $h(x, y, z) = h_s(x) h_s(y) h_s(z)$ [S1]. This allows for $O(N)$ complexity per splat relative to footprint size, rather than $O(N^3)$ for a naive 3D evaluation [G].
2. **Spherically Symmetric Filters**: These depend only on the radial distance $r = \sqrt{x^2 + y^2 + z^2}$ from the origin: $h(x, y, z) = h_r(r)$ [S1].

All filters in this family are windowed, meaning they have finite support defined by a radius $x_m$ (or $r_m$) [S1]. Outside this radius, the filter value is zero [S1]. The support is enforced using the Iverson bracket notation $[condition]$, which evaluates to 1 if the condition is true and 0 otherwise [S1].

## Subtopics

### Truncated Gaussian Filter
A separable filter often used in splatting algorithms for volume rendering [S1]. It is defined by a standard deviation $\sigma$ and a truncation radius $x_m$ [S1]. The formula is:
$$h_s(x_m, \sigma)(x) = [|x| < x_m] e^{-x^2/2\sigma^2}$$ [S1].
It provides smooth, bell-shaped weighting [G]. The truncation radius $x_m$ must be chosen relative to $\sigma$ to balance accuracy and performance [G].

### Cosine Bell Filter
A separable filter widely used as a window in 1D signal processing and usable as a reconstruction filter [S1]. The formula is:
$$h_s(x_m)(x) = [|x| < x_m] (1 + \cos(\pi x/x_m))$$
where $x_m$ is the radius [S1].
**Comparison**: Cubic filters generally perform better for similar cost and are more flexible [S1]. However, the Cosine Bell filter with radius 1.5 is an exception; it produces images similar to a B-spline but at a lower cost, with a Smoothness metric of 0.88 and Postaliasing of 0.002 [S1]. It introduces slight local gradient variations, which may not be apparent in many rendering contexts [S1].

### Rotated Cosine Bell Filter
A spherically symmetric filter where the radial function $h_r$ is identical to the separable cosine bell's 1D function $h_s$ [S1]. The formula is:
$$h(x, y, z) = h_r(\sqrt{x^2 + y^2 + z^2})$$
where $h_r(r) = h_s(r)$ from the Cosine Bell definition [S1]. This ensures isotropic falloff, unlike the separable version which has axis-aligned artifacts [G].

## Background
Origin: [S1] An Evaluation of Reconstruction Filters for Volume Rendering (1994) [S1]. The Cosine Bell filter is noted as being widely used as a window in one-dimensional signal processing [S1]. The Truncated Gaussian is noted as often used in splatting algorithms for volume rendering [S1]. The evaluation compares these against B-splines, Catmull-Rom splines, and windowed sinc filters, concluding that cubics are generally superior for general-purpose reconstruction, with the Cosine Bell (radius 1.5) being a notable low-cost alternative for B-spline-like results [S1].

## Sources
[S1] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
