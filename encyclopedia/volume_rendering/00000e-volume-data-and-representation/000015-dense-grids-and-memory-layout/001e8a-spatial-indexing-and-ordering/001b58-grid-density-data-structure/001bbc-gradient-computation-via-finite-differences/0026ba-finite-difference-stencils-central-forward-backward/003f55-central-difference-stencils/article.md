# Central Difference Stencils

Also called: Central Finite Differences, Central Difference Gradient

## Overview
Central difference stencils approximate the partial derivative of a scalar field at a voxel center by computing the difference between field values at symmetric neighbors, divided by twice the step size [G]. This method provides second-order accuracy ($O(h^2)$) and is the standard baseline for gradient estimation in volume rendering when analytical gradients are unavailable [G]. It differs from forward and backward differences by being centered on the query point, which eliminates first-order truncation error bias, and from higher-order stencils by using only immediate neighbors [G].

## Shared principles
This family shares the gradient approximation mechanism, general form, and boundary handling strategies described in [Finite Difference Stencils (Central/Forward/Backward)](3858-finite-difference-stencils-central-forward-backward.md).

## Subtopics

### [Jacobian Estimation via Central Differences](2650-jacobian-estimation-via-central-differences.md)
This method estimates the 3×3 Jacobian matrix of a vector-valued deformation field by computing central finite differences of the field's component functions. It provides the local linear transformation at a specific point, which is required for coordinate transformations between computational and physical space. It differs from raw gradient estimation by outputting a full matrix rather than a vector, and from analytical differentiation by relying on numerical approximation of the field function.

### Clamped Central Differences
#### definition
- [S1] A variant of central differencing for gradient computation that clamps offset positions to the current region to avoid additional ray traversals.
#### step
- [S1] Compute six additional basis reconstruction samples at positions offset from the current sample by a distance proportional to the region's sample rate.
- [S1] Clamp the offset positions to the current region before evaluating them.
#### pitfall
- [S1] Gradients are not necessarily continuous at level boundaries because the offset size can change.
#### comparison
- [S1] Accurate central differencing requires tracing 6 additional rays per sample via infinitesimal rays to find containing regions, which is expensive. Clamped version removes ray traversals but reduces quality [S1].

### Curl Grid Computation
#### definition
- [S2, unofficial] Computes the curl $\nabla \times \mathbf{F}$ at every active voxel of a vector grid using central differences.
#### step
- [S2, unofficial] Initialize a GradStencil with the grid tree.
- [S2, unofficial] Iterate over all active voxels $(c, \_)$ in the grid tree.
- [S2, unofficial] Move the stencil to the current coordinate $c$.
- [S2, unofficial] Compute the x, y, and z components of the curl using the formulas and store the tuple $(c_x, c_y, c_z)$ in a dictionary keyed by coordinate.
- [S2, unofficial] Build the result grid using the computed data, a background value of zero vector $(0,0,0)$, and the original grid's voxel size.
#### formula
- [S2, unofficial] $curl_x = (v[4][3] - v[5][3] - v[6][2] + v[7][2]) \times 0.5$
- [S2, unofficial] $curl_y = (v[6][1] - v[7][1] - v[2][3] + v[3][3]) \times 0.5$
- [S2, unofficial] $curl_z = (v[2][2] - v[3][2] - v[4][1] + v[5][1]) \times 0.5$
#### parameter
- [S2, unofficial] half: The scalar multiplier 0.5, representing $1/(2 \times \text{voxel\_size})$ in index space.

### Hessian-Vector Product via Central Differences
#### definition
- [S3] An approximation of the Hessian-vector product $H(\theta)\mathbf{v}$ that avoids computing the full Hessian matrix.
- [S3] Estimation of the Hessian-vector product $D_{HVP} = \nabla^2 \mathbf{v} = \partial^2 / \partial\tau_i \partial\tau \cdot \partial/\partial\tau$, which is the directional gradient of the gradient, resulting in an n-dimensional vector.
#### step
- [S3] Evaluate the first-order gradient estimator at positions shifted from the current solution along the direction $\mathbf{v}$ by $\pm \epsilon$.
#### formula
- [S3] Approximation using central differences: $H(\theta)\mathbf{v} \approx \lim_{\epsilon \to 0} \frac{g(\theta + \epsilon \mathbf{v}) - g(\theta - \epsilon \mathbf{v})}{2\epsilon}$.
- [S3] The smooth HVP kernel is estimated using directional central differences of the gradient estimator: $D_{HVP} \kappa(\tau) = \frac{D_G \kappa(\tau - \epsilon \mathbf{v}) - D_G \kappa(\tau + \epsilon \mathbf{v})}{2\epsilon}$.
#### complexity
- [S3] Time complexity: $O(n)$ function evaluations without IS, $O(n)$ with IS, $O(1)$ with Aggregate IS. Space complexity for Aggregate IS is $O(n)$ [S3].

## Background
Central differences are a fundamental numerical analysis technique derived from the Taylor series expansion [G]. In the context of volume rendering and graphics, they are widely used for computing surface normals from implicit fields or density gradients when analytical derivatives are not available [G]. The method is standard in differentiable rendering pipelines for gradient-based optimization, as seen in Jacobian estimation for deformable volumes [S1][S2, unofficial] and Hessian-vector products for second-order optimization [S3]. The specific application of clamping offsets in AMR (Adaptive Mesh Refinement) data structures was introduced to mitigate the performance cost of ray traversal for gradient computation in structured AMR data [S1].

## Sources
[S1] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
[S2] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S3] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
