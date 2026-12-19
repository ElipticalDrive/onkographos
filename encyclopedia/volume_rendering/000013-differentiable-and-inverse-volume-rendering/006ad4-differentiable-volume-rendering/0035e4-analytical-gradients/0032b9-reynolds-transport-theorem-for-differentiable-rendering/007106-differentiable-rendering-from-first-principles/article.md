# Differentiable Rendering from First Principles

Also called: Gradient-based Inverse Rendering

## Overview
Differentiable rendering computes the gradient of a scalar loss of a synthesized image with respect to scene parameters (e.g., camera pose, light intensity, vertex positions), enabling gradient descent to find scene parameters that render to observed images or to train neural networks with rendering losses [S1]. Unlike previous work that approximated image formation models or gradients, this method derives correct derivatives from first principles, handling discontinuities caused by occlusion and object boundaries without approximation [S1].

## How it works
**Inputs and Outputs**
The method takes scene parameters $p$ (geometry, lighting, camera pose), pixel position $\mathbf{x}$, reconstruction filter kernel $k$, and pixel filter support domain $D$ as inputs, and outputs the gradient of the pixel color $I_x$ with respect to $p$, denoted $\frac{dI_x}{dp}$ [S1].

**Data Structures**
Scene parameters $p$ are stored as a vector or set of variables defining the scene state [G]. The pixel filter support $D$ is a 2D domain over which the reconstruction filter is non-zero, typically a square or circle centered at $\mathbf{x}$ [G]. The reconstruction filter $k(\mathbf{x}')$ is a function defining the weighting of samples within $D$ [G].

**Mathematical Formulation**
The pixel color $I_x$ at 2-D position $\mathbf{x}$ is defined by the antialiasing integral [S1]:
$$I_x = \iint_D k(\mathbf{x}') f(\mathbf{x} + \mathbf{x}'; p) d\mathbf{x}' \quad (1)$$
where $k(\mathbf{x}')$ is the reconstruction filter kernel, $f(\mathbf{x}; p)$ is the color of the 3-D scene at location $\mathbf{x}$ with scene parameter $p$, and $D$ is the pixel filter support [S1].

**Derivation and Steps**
Naive differentiation fails because swapping the derivative operator $\frac{d}{dp}$ inside the integral results in Dirac delta signals at discontinuities (object boundaries/occlusion) [S1]. Area sampling (e.g., rasterization center sampling) has zero probability of hitting these infinitesimal edges, leading to incorrect gradients [S1]. To compute $\frac{dI_x}{dp}$ correctly, the derivative integral is evaluated in two parts:
1. **Interior Term:** Standard area sampling over the continuous regions of the pixel filter support $D$ to compute the integral of the derivative of the scene color $\frac{\partial f}{\partial p}$ [S1].
2. **Boundary Term:** Explicit sampling of the derivative integral at the discontinuities (edges) using Monte Carlo or quadrature to account for the Dirac delta contributions from boundary movements [S1].
The final gradient is the sum of the interior and boundary contributions, providing a consistent and unbiased estimator [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def compute_gradient_pixel(p, D_center, D_radius, k_fn, num_interior, num_boundary):
    # Step 1: Interior Term (Standard Area Sampling)
    interior_gradient = 0.0
    for _ in range(num_interior):
        # Sample a point uniformly within the pixel filter support D
        dx = (2.0 * random.random() - 1.0) * D_radius
        dy = (2.0 * random.random() - 1.0) * D_radius
        x_prime = (dx, dy)
        # Evaluate the derivative of the scene color with respect to p at continuous regions
        # The exact evaluation depends on the scene representation (e.g., triangle mesh, volume) [G]
        color_deriv = 0.0 # Scene-specific derivative evaluation not provided in sources
        # Weight by the reconstruction filter kernel
        weight = k_fn(x_prime)
        interior_gradient += weight * color_deriv
    interior_gradient /= num_interior

    # Step 2: Boundary Term (Explicit Sampling of Discontinuities)
    boundary_gradient = 0.0
    for _ in range(num_boundary):
        # Sample locations along the edges/boundaries within the pixel filter support
        theta = 2.0 * math.pi * random.random()
        edge_location = (D_radius * math.cos(theta), D_radius * math.sin(theta))
        # Evaluate the derivative of the boundary position with respect to p (boundary velocity)
        # The exact evaluation depends on how scene parameters move the geometry [G]
        boundary_velocity = 0.0 # Scene-specific boundary velocity evaluation not provided in sources
        weight = k_fn(edge_location)
        boundary_gradient += weight * boundary_velocity
    boundary_gradient /= num_boundary

    # Step 3: Combine
    dI_x_dp = interior_gradient + boundary_gradient
    return dI_x_dp
```

**Parameters and Typical Values**
*   **Number of Samples:** Not given in the sources [S1].
*   **Reconstruction Filter:** Not given in the sources [S1].

**Edge Cases and Pitfalls**
*   **Naive Differentiation:** Swapping the derivative operator inside the integral without accounting for boundary terms leads to incorrect gradients [S1].
*   **Zero Probability of Hitting Edges:** Area sampling has zero probability of hitting infinitesimal edges, so explicit boundary sampling is required [S1].
*   **Discontinuities:** The method must handle all types of discontinuities, including occlusion, shadow boundaries, and object boundaries [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Provides correct, unbiased gradients for differentiable rendering, handling discontinuities without approximation [S1]. Naturally generalizes to soft shadow, global illumination, and other rendering phenomena involving integrals [S1].
*   **Limitations:** Requires explicit handling of boundaries, which adds computational overhead proportional to the number of edges intersecting the pixel filter support [S1].
*   **When to Use:** When accurate gradients are required for inverse rendering or training neural networks with rendering losses, especially in scenes with significant occlusion or moving boundaries [S1].

## Background
The method was introduced in the context of differentiable visual computing, emphasizing the need to derive correct derivatives from first principles rather than approximating image formation models [S1]. It builds on the signal processing observation that a pixel is a point sample associated with a reconstruction filter for reconstructing the underlying 2-D signal, allowing calculus to be applied to derive gradients [S1]. The approach has been implemented in the GPU differentiable renderer 'redner' [S1].

## Sources
[S1] Differentiable Visual Computing: Challenges and Opportunities, https://doi.org/10.1109/mcg.2022.3149550, fetched 2026-10-28
