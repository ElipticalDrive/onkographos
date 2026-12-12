# Second Derivative Computation

## Overview
Second Derivative Computation computes the second-order spatial derivatives of a scalar or vector field stored in a discrete grid, providing measures of local curvature, concavity, and acceleration [G]. It sets itself apart from first-order gradient methods by operating on the rate of change of the gradient itself [G].

## Shared principles
All methods in this family operate on a discrete grid representation of a continuous function $f(\mathbf{x})$ [G]. The core mechanism involves applying finite difference stencils to approximate the partial derivatives $\frac{\partial^2 f}{\partial x_i \partial x_j}$ [G]. Stencil application approximates the second derivative by a weighted sum of voxel values at specific relative offsets [G]. Boundary handling requires neighbors outside the active domain, with zero-padding being the standard assumption [G]. Normalization scales discrete results by $1/\Delta x^2$ for physical voxel spacing $\Delta x$ [G]. Noise sensitivity arises because second derivatives amplify high-frequency components [G].

## Subtopics

### [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md)
Computes the mean curvature $\kappa = \nabla \cdot (\nabla f / |\nabla f|)$ at every active voxel using a single BoxStencil pass, avoiding intermediate gradient or Hessian grids. It sets itself apart from sibling methods by computing the divergence of the normalized gradient directly in one pass rather than composing separate gradient and Laplacian grids.

### [Divergence Grid Computation](3151-divergence-grid-computation.md)
Computes the divergence $\nabla \cdot \mathbf{F}$ of a vector field grid at every active voxel using central differences. It is distinct from sibling methods like [Laplacian Grid Computation](3160-laplacian-grid-computation.md) because it operates on a vector field rather than a scalar field, summing the partial derivatives of each component along its respective axis. It is primarily used in fluid simulation to enforce incompressibility constraints via projection steps.

### [Laplacian Grid Computation](3160-laplacian-grid-computation.md)
Laplacian Grid Computation transforms a scalar field $f(x,y,z)$ into a new scalar field $\nabla^2 f$ by applying the Laplace operator, defined as the divergence of the gradient. This operation highlights boundaries and suppresses homogeneous interiors, as areas with constant gradient changes yield a constant divergence value, while boundaries are differentiated from noise. It sets itself apart from sibling methods like [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md) by providing a pure second-derivative magnitude without directional normalization, and from [Divergence Grid Computation](3151-divergence-grid-computation.md) by operating on a scalar field's gradient rather than a vector field directly [G].

### [Depth and Image Gradient Regularization](6439-depth-and-image-gradient-regularization.md)
Depth and Image Gradient Regularization is a regularization loss term that weights second-order depth derivatives by exponential image gradients. It computes second-order finite differences for a depth map and first-order magnitude differences for a corresponding image, then combines them into a weighted loss. Builds on [Second Derivative Computation](6353-second-derivative-computation.md) [G].

### [Laplacian Grid Computation via Finite Differences](8252-laplacian-grid-computation-via-finite-differences.md)
This method computes the discrete Laplacian of a grid field by applying forward finite difference operators followed by their transposes. Unlike standard stencils that pad boundaries with zeros, this approach constructs the operator as $D^T D$, which implicitly enforces zero-gradient boundary conditions [G]. It supports optional weighting via a matrix or scalar parameter.

### [Eikonal Omega Term Computation](13240-eikonal-omega-term-computation.md)
Computes the Eikonal constraint term involving second-order derivatives of the hash grid encoding, supporting two backpropagation implementations: double backprop and second-order dOmega.

### [Second-order Grid Sampler](13559-second-order-grid-sampler.md)
The Second-order Grid Sampler computes the Hessian matrix of a Signed Distance Field (SDF) with respect to 3D query coordinates and feature grid parameters within neural feature grid optimization. It solves the problem of obtaining second-order derivatives (regularization terms) for SDFs defined by trilinearly interpolated feature grids, a task for which standard automatic differentiation frameworks do not support double back-propagation through the grid sampling operation. It sets itself apart from sibling methods by deriving exact analytical Hessian blocks for the trilinear interpolation kernel itself.

### B-spline Derivative Approximation
When evaluated at integral sample locations, the first derivative of the cubic B-spline is exactly equivalent to the central difference mask $[-0.5 \ 0 \ 0.5]$ [S1, unofficial]. When evaluated at integral sample locations, the second derivative of the cubic B-spline is exactly equivalent to the central difference mask $[1 \ -2 \ 1]$ [S1, unofficial]. The cubic B-spline is the unique cubic filter which is second-order accurate, meaning it reconstructs quadratic polynomials exactly [S1, unofficial].

## Background
The specific equivalence between B-spline derivatives and standard central difference masks at integer coordinates was highlighted in the context of diffusion tensor field visualization, noting that derivative reconstruction can be preferable to value reconstruction for certain analyses [S1, unofficial].

## Sources
[S1] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
