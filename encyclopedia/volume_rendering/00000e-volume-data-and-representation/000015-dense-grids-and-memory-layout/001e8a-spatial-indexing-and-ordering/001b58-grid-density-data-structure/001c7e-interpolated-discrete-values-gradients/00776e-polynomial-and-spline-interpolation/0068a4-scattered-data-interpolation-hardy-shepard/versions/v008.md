# Scattered Data Interpolation (Hardy/Shepard)


## Overview
Scattered Data Interpolation estimates volume values at regular grid points from irregularly spaced sample data, solving the problem of resampling unstructured point clouds into dense volumetric grids without predefined connectivity [S1, unofficial]. It differs from sibling methods like [Trilinear and Linear Sampling](23763-trilinear-and-linear-sampling.md) by not requiring a structured grid for the input data, and from [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md) by using distance-based basis functions rather than polynomial segments [G].

## Shared principles
This family builds on the shared principles of [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md), which map a continuous query point $\mathbf{p}$ to a discrete support set and compute the interpolated value as a weighted sum of basis functions [G].

## Subtopics

### [Shepard Local Interpolation](19992-shepard-local-interpolation.md)
Shepard Local Interpolation estimates volume values at regular grid points by computing a weighted average of nearby sample points, where weights are determined by the inverse of the squared Euclidean distance. It restricts the support set to the $k$ nearest neighbors found via a spatial index. It differs from its sibling [Hardy Global Interpolation](19995-hardy-global-interpolation.md) by limiting the influence of distant points, which reduces computational cost and prevents global artifacts, at the expense of potential discontinuities at the boundary of the neighbor support set. Choose it when computational efficiency and local smoothness are prioritized over global $C^\infty$ continuity.

### [Hardy Global Interpolation](19995-hardy-global-interpolation.md)
Hardy Global Interpolation is a scattered data approximation scheme used to smoothly interpolate values at data sites when the sites are randomly distributed and no connectivity information is known. It estimates function values at query points, such as vertices of a target grid, by solving a linear system for global coefficients derived from a set of source data points. Unlike local methods like [Shepard Local Interpolation](19992-shepard-local-interpolation.md), it does not restrict evaluation to a local stencil, instead computing a dense global basis. Choose it when global $C^\infty$ smoothness is required and the dataset size $N$ is small enough to permit $O(N^3)$ setup complexity.

### Hardy Local Interpolation
#### definition
A scattered data interpolation method using Hardy's multiquadric function, using a K-D tree to find k nearest neighbors and solving a local linear system for coefficients [S1, unofficial].
#### step
- Initialize `ret` with zeros and copy sample point data to corresponding grid positions [S1, unofficial].
- For each point in the volume grid, query the K-D tree for the k nearest neighbors (`inds`) [S1, unofficial].
- Retrieve the k nearest neighbors into `vals` [S1, unofficial].
- Calculate local coefficients `c` by calling `self.C(R, vals)` [S1, unofficial].
- For each neighbor `i` in `vals`, calculate `val = R + distance2(vals[i], point)` and set `ret[point]` to `c[i] * math.pow(val, power)` [S1, unofficial]. Note: This loop overwrites `ret[point]` for each `i`, so only the last neighbor's contribution is stored.

## Background
Not given in the sources.

## Sources
[S1] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
