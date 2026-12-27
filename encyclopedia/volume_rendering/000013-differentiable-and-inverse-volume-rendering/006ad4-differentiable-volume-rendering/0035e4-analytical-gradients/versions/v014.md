# Analytical Gradients

## Overview
Analytical gradients compute exact derivatives of the volume rendering integral with respect to scene parameters (density, geometry, transfer functions) by differentiating the rendering equation term-by-term, rather than relying on reverse-mode automatic differentiation through the entire computational graph [G]. This approach solves the problem of high memory consumption and computational overhead associated with backpropagating through long ray-marching loops [G]. It sets itself apart from [Automatic Differentiation (Reverse/Adjoint Mode)](7151-automatic-differentiation-reverse-adjoint-mode.md) by reducing memory usage to $O(n)$ and from [Differentiable Volume Rendering via Box Splines](2449-differentiable-volume-rendering-via-box-splines.md) by operating on standard emission-absorption models with explicit step-wise differentiation rather than basis function smoothness [G].

## Shared principles
All methods in this family rely on the differentiability of the forward rendering operator and the propagation of gradients through the integration steps [G]. The core mechanism is the evaluation of the volume rendering equation and the computation of gradients with respect to scene parameters (density, geometry, transfer functions, camera poses) [G].

The standard emission-absorption model computes the color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ as:

$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$

where $\sigma_i$ is the density, $\delta_i$ is the step size, $\mathbf{c}_i$ is the color, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance [G].

Differentiation strategies fall into three main categories [G]:
1. **Reverse-Mode Automatic Differentiation (AD):** Standard backpropagation through the computational graph. This requires storing $O(kn)$ intermediate states (where $n$ is pixels and $k$ is samples), leading to high memory usage [G].
2. **Adjoint Method:** Computes gradients by propagating adjoint variables backward through the rendering algorithm, evaluating the chain rule from output to input. This has computational complexity largely constant in the number of parameters, making it preferable for optimizing many parameters like the transfer function [G].
3. **Analytic Inversion / Explicit Gradients:** Uses a-priori knowledge of the DVR operations to invert the order of operations or derive closed-form gradients, reducing memory consumption to $O(n)$ by avoiding the storage of intermediate results [G].

## Subtopics

### [Differentiable Depth Rendering](1332-differentiable-depth-rendering.md)
Computes exact gradients of rendered depth values with respect to implicit function parameters by applying the Implicit Function Theorem (IFT). It solves the problem of backpropagating through discrete surface intersection algorithms such as bisection or sphere tracing, which are non-differentiable due to discrete branching and termination logic. Unlike sibling methods that backpropagate through the entire tracing loop or approximate gradients by ignoring high-order terms, this method uses a surrogate expression for the backward pass that yields exact derivatives while allowing the forward pass to remain robust and non-differentiable.

### [Differentiable Volume Rendering via Box Splines](2449-differentiable-volume-rendering-via-box-splines.md)
Computes the forward projection of a volume defined by box splines and its analytical gradients with respect to ray parameters (origin $\mathbf{t}$ and direction $\mathbf{n}$) and volume data coefficients. It solves the differentiable X-ray transform (XRT) for uniform 2D and 3D grids with interpolation orders 0, 1, and 2. Unlike standard differentiable renderers that rely on finite differences or implicit automatic differentiation through the entire ray-marching loop, this method explicitly computes ray-traced geometry gradients using specific adjoint functions for ray anchors and directions, while using the standard adjoint transform for volume coefficients.

### [Differentiable Volume Rendering with Analytical Gradients](5983-differentiable-volume-rendering-with-analytical-gradients.md)
A rendering technique that computes radiance and its analytical derivatives with respect to volume density directly, avoiding the overhead of propagating gradients through long computational graphs inherent in automatic differentiation. It solves the problem of inefficient optimization for dynamic volumetric densities, such as in fluid reconstruction, by providing a closed-form gradient calculation. Unlike [Differentiable Volume Rendering via Box Splines](2449-differentiable-volume-rendering-via-box-splines.md), which relies on basis function smoothness, this method operates on the standard emission-absorption model with explicit step-wise differentiation.

### [Analytical Derivative of Rendering (Mesh)](6761-analytical-derivative-of-rendering-mesh.md)
Computes exact gradients of the output image with respect to input parameters (shape, camera, material, lighting) by analytically differentiating the differentiable steps of the rendering pipeline, excluding the discrete triangle selection step. It solves the problem of non-differentiable standard rasterization by providing closed-form derivatives for projection, interpolation, and shading, enabling gradient-based optimization for visible geometry. Unlike [Differentiable Volume Rendering with Analytical Gradients](5983-differentiable-volume-rendering-with-analytical-gradients.md) which handles continuous volumetric integrals, this method operates on discrete polygonal surfaces, and unlike [Implicit Surface Differentiable Rendering](10720-implicit-surface-differentiable-rendering.md) which relies on signed distance fields, it explicitly manipulates vertex positions and barycentric coordinates. Its primary limitation is that it yields zero gradients for occluded or background triangles, as the discrete selection of a single triangle per pixel breaks differentiability with respect to non-selected geometry.

### [Reynolds Transport Theorem for Differentiable Rendering](6839-reynolds-transport-theorem-for-differentiable-rendering.md)
Computes the gradient of a rendered image with respect to scene parameters by decomposing the derivative of the path integral into an interior term and a boundary term. This method solves the problem of non-differentiable discontinuities caused by geometric changes (e.g., object motion, deformation) and visibility occlusions, which standard reverse-mode automatic differentiation cannot handle analytically. It sets itself apart from rasterization-based approximations (like OpenDR or Kato et al.) by providing a principled, exact mathematical formulation that supports transparent surfaces and complex light transport without relying on sigmoid approximations or finite differences.

### [Implicit Surface Differentiable Rendering](10720-implicit-surface-differentiable-rendering.md)
Renders implicit surfaces defined as isocontours of a scalar field $f_\theta: \mathbb{R}^3 \to \mathbb{R}$ by parameterizing the surface geometry via the Marching Cubes algorithm. It solves the problem of differentiating through discrete topological changes inherent in mesh extraction, allowing gradients to flow from the rendered image back to the implicit function parameters $\theta$ without storing or differentiating the full mesh topology. Unlike explicit mesh-based differentiable rendering, which requires handling non-differentiable visibility changes and complex topology updates, this approach isolates the non-differentiable sampling logic in a separate function, enabling stable gradient computation where the surface derivative is well-defined.

### [Differentiable Signed Distance Function Rendering](19496-differentiable-signed-distance-function-rendering.md)
Represents 3D objects as a signed distance function and differentiates the rendering integral with respect to scene parameters to enable gradient-based optimization. It retains a sharp surface representation for forward rendering while addressing the non-differentiable nature of visibility discontinuities inherent in ray-marching SDFs [G]. Unlike mesh-based differentiable rendering, it avoids explicit triangle rasterization, and unlike pure volume rendering, it leverages the geometric continuity of the distance field [G].

### [Gradient Calculation](22049-gradient-calculation.md)
Computes the vector of partial derivatives of a scalar field, identifying the direction of the greatest rate of decrease of the field's value. In volume rendering, it is primarily used for shading to determine surface normals and lighting interactions. It operates directly on the raw data field to derive geometric properties for the forward rendering pass, distinct from differentiable rendering gradients that compute loss derivatives with respect to scene parameters [G].

### Grey-box Differentials
A technique where differentials are computed for a composition $z = f(g(x))$ by using analytic gradients for the inner function $g$ (white box) and sampled gradients for the outer function $f$ (black box) [S1]. First-order gradients are computed as $\nabla_z (z = f(g(x))) = (\nabla_x g(x))^T \cdot \nabla_y f(y=g(x))$ [S1]. Second-order gradients are approximated as $\nabla^2_z f(g(x)) \approx (\nabla_x g(x))^T \cdot \nabla^2_y f(g(x)) \cdot \nabla_x g(x)$ [S1]. Analytic gradients are used for large components (e.g., neural networks), while sampled gradients handle physical rendering parameters (lights, cameras, objects) [S1].

## Background
The concept of analytical gradients in differentiable rendering emerged from the need to optimize memory usage and computational efficiency when backpropagating through complex rendering pipelines [G]. While reverse-mode automatic differentiation became standard with frameworks like PyTorch and TensorFlow, its $O(kn)$ memory complexity for ray marching became a bottleneck for high-resolution rendering [G]. The explicit derivation of gradients for the volume rendering equation, particularly for density and transmittance, was formalized to enable efficient optimization of dynamic volumetric data [G]. The Reynolds Transport Theorem approach was developed to handle geometric discontinuities analytically, providing a rigorous foundation for differentiable rendering with moving objects [G]. Grey-box differentials were introduced to hybridize analytic and sampled gradients, leveraging analytic derivatives for large neural networks and sampled gradients for physical parameters [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
