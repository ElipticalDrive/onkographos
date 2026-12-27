# Custom Gradient Calculation

Also called: Explicit Gradient Computation, Manual Backward Pass, Proposed Gradient Calculation

## Overview
Custom Gradient Calculation is a method for differentiable rendering that explicitly computes gradients for geometry and material parameters, bypassing the automatic differentiation engine [S1]. It solves the problem of excessive memory consumption and computational overhead inherent in storing forward-pass operations for auto-differentiation [S1].

## How it works
The method replaces the standard auto-differentiation backward pass with a hand-derived gradient computation for specific parameter sets [S1].

**Inputs and Outputs:**
*   **Inputs:** The rendered image, scalar loss value, geometry parameters (central points, scalings, rotations), and material parameters [S1].
*   **Outputs:** Gradients with respect to geometry parameters (central points, scalings, rotations) and material parameters [S1].

**Data Structures:**
*   Geometry parameters: Structured arrays or tensors holding central points ($\mathbf{c}$), scalings ($\mathbf{s}$), and rotations ($\mathbf{R}$) [S1].
*   Material parameters: Tensors holding color, opacity, or other radiance field coefficients [G].

**Steps:**
1.  **Compute Geometry Gradients:** Explicitly calculate the gradient of the loss $\mathcal{L}$ with respect to the geometry parameters [S1].
2.  **Compute Material Gradients:** Explicitly calculate the gradient of the loss with respect to material parameters [S1].
3.  **Propagate Gradients:** Accumulate these computed gradients into the parameter buffers without recording forward-pass operations [S1].

**Formulas:**
The gradients $\nabla_{\theta} \mathcal{L}$ for the parameter set $\theta$ are computed explicitly rather than via auto-differentiation [S1].

**Parameters:**
*   Time step ($\Delta t$): A time step of 32 was used in the cited implementation to manage memory constraints for auto-diff, whereas the default is 64 [S1].

**Edge Cases and Pitfalls:**
*   **Divergence:** Removing the custom gradient calculation for geometry parameters and relying solely on gradients from the differentiable tile rasterizer causes the optimization to diverge [S1].
*   **Memory Limits:** Auto-differentiation requires storing all forward-pass operations, which can cause out-of-memory errors for scenes with $\sim 89K$ primitives unless the time step is significantly reduced [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def custom_backward(loss, rendered_image, geometry_params, material_params):
    # 1. Compute gradients for geometry parameters (central points, scalings, rotations) and material parameters explicitly [S1].
    # The exact analytical derivatives are derived from the rendering equation and primitive representation [G].
    grad_central_points = compute_analytical_gradient(geometry_params, rendered_image, loss)
    grad_scalings = compute_analytical_gradient(geometry_params, rendered_image, loss)
    grad_rotations = compute_analytical_gradient(geometry_params, rendered_image, loss)
    grad_materials = compute_analytical_gradient(material_params, rendered_image, loss)

    # 2. Propagate gradients without recording forward-pass operations [S1].
    geometry_params.grad_central_points = grad_central_points
    geometry_params.grad_scalings = grad_scalings
    geometry_params.grad_rotations = grad_rotations
    material_params.grad_materials = grad_materials

    return geometry_params, material_params

def compute_analytical_gradient(params, rendered_image, loss):
    # Derivative computation is not given in the sources [G].
    # Returns a gradient tensor of the same shape as params.
    return params.grad
```

## Subtopics

### Explicit Pullback Interface for Differentiable Rasterization
An explicit interface for calculating derivatives of the rasterization function with respect to its arguments, avoiding automatic differentiation overhead by providing a custom pullback function [S2, unofficial]. It differs from automatic differentiation (e.g., Zygote) by providing a hand-written, explicit pullback function, which can be more efficient or stable [S2, unofficial].
*   **Definition:** Provides a `raster_pullback!` function that computes the sensitivity of a scalar loss quantity to the input arguments of the rasterizer [S2, unofficial].
*   **Steps:**
    1.  Compute the sensitivity of the scalar loss to the raster output ($ds\_dout$) [S2, unofficial].
    2.  Call `raster_pullback!(ds_dout, raster_args...)` where `raster_args` are the arguments passed to the forward `raster` call (e.g., points, rotation, translation) [S2, unofficial].
    3.  The function returns `ds_din`, a struct containing the sensitivity of the scalar quantity to each input argument [S2, unofficial].
*   **Parameters:**
    *   `ds_dout`: The gradient of the loss with respect to the raster output image, typically computed manually or via autodiff [S2, unofficial].
    *   `ds_din`: The output struct containing gradients for points, rotation, and translation [S2, unofficial].
*   **When to choose:** When using a differentiable rasterization library that supports custom pullbacks and you need to optimize geometry parameters (points, rotation, translation) without the memory overhead of auto-diff [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The full backward pass takes 0.26s for a scene with $\sim 89K$ primitives, compared to 2.34s for auto-differentiation [S1]. This reduces computation time to approximately one-tenth [S1].
*   **Memory Complexity:** The memory footprint is reduced by 28.25 GB by eliminating the need to store forward-pass operations [S1].
*   **Scaling:** Auto-differentiation scales poorly with scene complexity due to memory constraints, often requiring reduced time steps or batch sizes [S1]. Custom gradient calculation allows for larger scenes or higher resolution without these memory bottlenecks [S1].
*   **Strengths:** Significant reduction in memory usage and computation time; enables optimization of scenes that would otherwise be too large for auto-diff [S1].
*   **Limitations:** Requires manual derivation and implementation of gradients for each primitive type and parameter set; maintenance burden increases with scene complexity [G].
*   **When to use:** When memory footprint is a critical constraint, or when optimization diverges using standard auto-diff gradients for geometry parameters [S1].
*   **When not to use:** For simple scenes where memory is not a bottleneck, or when the cost of implementing custom gradients outweighs the performance benefits [G].

## Background
The method was proposed in the context of differentiable light transport with Gaussian surfels for efficient relighting and geometry reconstruction [S1]. It addresses the limitations of PyTorch auto-differentiation in large-scale differentiable rendering tasks [S1]. The explicit pullback interface for differentiable rasterization is part of the `DiffPointRasterisation.jl` package [S2, unofficial].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
[S2] microscopic-image-analysis/DiffPointRasterisation.jl, https://github.com/microscopic-image-analysis/DiffPointRasterisation.jl, fetched 2026-11-02 (unofficial)
