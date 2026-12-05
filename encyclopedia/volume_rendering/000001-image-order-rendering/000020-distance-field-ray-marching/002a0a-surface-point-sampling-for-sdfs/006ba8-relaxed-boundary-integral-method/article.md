# Relaxed Boundary Integral Method

Also called: Differentiable SDF Rendering via Boundary Relaxation

## Overview
The Relaxed Boundary Integral Method computes the gradient of rendered images with respect to scene parameters by approximating the boundary integral term in the differentiable rendering equation [S1]. It solves the problem of accurately estimating derivatives for rays that graze the surface (silhouette rays), where standard ray marching fails due to discontinuous visibility changes [S1]. It sets itself apart from sibling methods by relaxing the strict surface intersection condition ($\text{SDF}=0$) to a band ($0 < \text{SDF} < \epsilon$), yielding more uniform samples around the silhouette compared to relaxing the directional derivative condition, which produces tangential intersections sensitive to curvature [S1].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\boldsymbol{\omega}$, Signed Distance Field (SDF) function $S(\mathbf{x})$, SDF threshold $\epsilon$, maximum ray depth [S1].
**Outputs:** Radiance contribution $L$, gradient of radiance w.r.t. scene parameters $\frac{\partial L}{\partial \theta}$ [S1].

**Data Structures:**
*   **Ray State:** $\mathbf{x}$ (current position, $\mathbb{R}^3$), $t$ (distance along ray, float), $S_{\text{val}}$ (SDF value at $\mathbf{x}$, float), $S'_{\text{val}}$ (directional derivative at $\mathbf{x}$, float) [G].
*   **Boundary Normal:** $\mathbf{n}(\mathbf{x}) = \frac{\nabla S(\mathbf{x})}{\|\nabla S(\mathbf{x})\|}$ (outward-pointing unit tangent vector perpendicular to the boundary) [S1].
*   **Scalar Normal Velocity:** $v_\perp(\mathbf{x}) = \langle \mathbf{v}(\mathbf{x}), \mathbf{n}(\mathbf{x}) \rangle$, where $\mathbf{v}(\mathbf{x}) = \frac{\partial \mathbf{x}}{\partial \theta}$ is the velocity of the point with respect to the parameter $\theta$ [S1].

**Parameters:**
*   $\epsilon$: SDF threshold defining the width of the relaxed boundary band. Typical value: $0.002$ [S1].
*   $N_{\text{iter}}$: Number of bisection iterations. Typical value: $12$ [S1].

**Steps:**
1.  **Sphere Tracing with Derivative Tracking:** Perform sphere tracing along the ray. At each step $i$, compute $S(\mathbf{x}_i)$ and the directional derivative $S'(\mathbf{x}_i) = \langle \nabla S(\mathbf{x}_i), \boldsymbol{\omega} \rangle$ [S1].
2.  **Local Minimum Detection:** Check if the directional derivative changes sign from negative to positive between step $i-1$ and $i$ ($S'_{i-1} < 0$ and $S'_i > 0$). This indicates a local minimum of the SDF along the ray has been passed [S1].
3.  **Initial Guess Selection:** Among all steps where a local minimum was detected, select the step with the smallest SDF value $S(\mathbf{x}_i)$ as the initial guess $\mathbf{x}_{\text{init}}$ for the relaxed silhouette point [S1].
4.  **Refinement via Bisection:** Refine $\mathbf{x}_{\text{init}}$ to find the relaxed silhouette point $\mathbf{y}^*$ using the bisection method for $N_{\text{iter}}$ iterations [S1].
5.  **Boundary Integral Approximation:** If a valid relaxed silhouette point $\mathbf{y}^*$ exists on the ray segment, compute the boundary term contribution using the approximation $I_A = \frac{1}{\epsilon} \int_{S^2} v_\perp(\mathbf{y}^*) \Delta f(\boldsymbol{\omega}) \mathbb{1}_A(\boldsymbol{\omega}) d\sigma(\boldsymbol{\omega})$, which extends the domain from the lower-dimensional boundary to the entire unit sphere $S^2$ [S1].
6.  **Gradient Estimation:** Add the boundary term to the gradient estimate if $\mathbf{y}^*$ exists. For shadow rays, one side of the visibility boundary is always occluded, so shading evaluation at $\mathbf{y}^*$ is skipped [S1]. The interior integral is estimated using automatic differentiation, while the ray intersection derivatives are computed analytically after sphere tracing [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def relaxed_boundary_integral(ray_origin, ray_direction, sdf_func, grad_sdf_func, theta, epsilon=0.002, max_steps=128, bisection_iters=12):
    x = ray_origin
    t = 0.0
    prev_sdf_prime = None
    best_x_init = None
    best_sdf_val = float('inf')

    # Step 1 & 2: Sphere tracing with derivative tracking
    for i in range(max_steps):
        sdf_val = sdf_func(x)
        grad = grad_sdf_func(x)
        sdf_prime = grad[0]*ray_direction[0] + grad[1]*ray_direction[1] + grad[2]*ray_direction[2]

        # Step 2: Local minimum detection
        if prev_sdf_prime is not None and prev_sdf_prime < 0 and sdf_prime > 0:
            # Step 3: Initial guess selection
            if sdf_val < best_sdf_val:
                best_sdf_val = sdf_val
                best_x_init = x

        step_size = max(sdf_val, 1e-4)
        t += step_size
        x = (ray_origin[0] + t * ray_direction[0],
             ray_origin[1] + t * ray_direction[1],
             ray_origin[2] + t * ray_direction[2])
        prev_sdf_prime = sdf_prime

        if sdf_val < 1e-4:
            break

    # Step 4: Refinement via bisection
    x_star = None
    if best_x_init is not None:
        t_low = t - step_size
        t_high = t
        x_low = (ray_origin[0] + t_low * ray_direction[0],
                 ray_origin[1] + t_low * ray_direction[1],
                 ray_origin[2] + t_low * ray_direction[2])
        x_high = (ray_origin[0] + t_high * ray_direction[0],
                  ray_origin[1] + t_high * ray_direction[1],
                  ray_origin[2] + t_high * ray_direction[2])
        sdf_low = sdf_func(x_low)
        sdf_high = sdf_func(x_high)

        for _ in range(bisection_iters):
            t_mid = (t_low + t_high) / 2.0
            x_mid = (ray_origin[0] + t_mid * ray_direction[0],
                     ray_origin[1] + t_mid * ray_direction[1],
                     ray_origin[2] + t_mid * ray_direction[2])
            sdf_mid = sdf_func(x_mid)

            if sdf_mid > epsilon:
                t_high = t_mid
                sdf_high = sdf_mid
            else:
                t_low = t_mid
                sdf_low = sdf_mid

        x_star = (ray_origin[0] + ((t_low + t_high) / 2.0) * ray_direction[0],
                  ray_origin[1] + ((t_low + t_high) / 2.0) * ray_direction[1],
                  ray_origin[2] + ((t_low + t_high) / 2.0) * ray_direction[2])

    # Step 5 & 6: Boundary integral approximation and gradient estimation
    boundary_term = 0.0
    if x_star is not None:
        grad_star = grad_sdf_func(x_star)
        n_star = (grad_star[0]/norm(grad_star),
                  grad_star[1]/norm(grad_star),
                  grad_star[2]/norm(grad_star))
        # Velocity v(x) = dx/dtheta; for a translation parameter along x, v = (1, 0, 0) [G]
        v_theta = (1.0, 0.0, 0.0)
        v_perp = v_theta[0]*n_star[0] + v_theta[1]*n_star[1] + v_theta[2]*n_star[2]
        
        # The exact discrete boundary term addition depends on the specific radiance estimator.
        # The source provides the continuous integral approximation I_A but does not specify
        # the exact discrete code for adding it to the gradient accumulator. [Comment: Source does not give discrete boundary term assembly]
        boundary_term = v_perp / epsilon

    return boundary_term, x_star
```

**Subtopics:**
*   [Near-Surface Point Sampling](2910-near-surface-point-sampling.md): Samples points near the surface without relying on SDF gradients. Choose when SDF is unavailable or noisy.
*   [Surfel Parameterization from Mesh Sampling](4501-surfel-parameterization-from-mesh-sampling.md): Uses mesh geometry for sampling. Choose for explicit mesh representations.
*   [SDF-guided Sampling](7324-sdf-guided-sampling.md): Uses SDF values to guide sampling density. Choose for adaptive sampling strategies.
*   [Bidirectional Projective Sampling](8824-bidirectional-projective-sampling.md): Samples from both camera and light. Choose for complex lighting scenarios.
*   [Explicit Sampling for Point Cloud Extraction](9293-explicit-sampling-for-point-cloud-extraction.md): Extracts points directly from SDF. Choose for point cloud generation.
*   [Multi-view Feature Consistency via Linear Interpolation](10227-multi-view-feature-consistency-via-linear-interpolation.md): Ensures consistency across views. Choose for multi-view reconstruction.
*   [NeuS Sampler](18461-neus-sampler.md): Specific sampler for NeuS networks. Choose when using NeuS.

## Operating characteristics
*   **Time Complexity:** Dominated by sphere tracing and the bisection refinement [S1]. The bisection adds a constant overhead (12 iterations) per ray that grazes the surface [S1].
*   **Memory Complexity:** Low, requiring only storage for the ray state and a few temporary variables [G].
*   **Measured Performance:** Achieves higher PSNR than SDF Convolution, SDF Reparameterization, and Mesh Projective Sampling under different area light sizes, using a 512x512 resolution and 1024 spp direct integrator on an NVIDIA RTX 3090 [S1].
*   **Strengths:** More uniform samples around the silhouette compared to relaxing the directional derivative condition. Less sensitive to curvature [S1].
*   **Limitations:** Requires computing the directional derivative during sphere tracing. The choice of $\epsilon$ affects the accuracy and stability [S1].
*   **When to use:** When differentiable rendering of SDFs is required, especially for silhouette derivatives [S1].
*   **When not to use:** When SDF gradients are expensive to compute or unavailable [G].

## Background
The method was introduced in "A Simple Approach to Differentiable Rendering of SDFs" [S1]. It is implemented in the Mitsuba3 Python package with CUDA and LLVM backends [S1]. It is used for forward derivatives of rendered images w.r.t. translation parameters and inverse rendering tasks [S1]. The method addresses the difficulty of sampling silhouette points by relaxing the SDF condition to a band $0 < \text{SDF} < \epsilon$, which produces rays that graze the surface with no intersection, leading to more uniform samples [S1].

## Sources
[S1] A Simple Approach to Differentiable Rendering of SDFs, https://doi.org/10.1145/3680528.3687573, fetched 2026-10-26
