# Inverse Rendering with Adjoint Derivatives

Also called: Adjoint-based Inverse Rendering

## Overview
Inverse Rendering with Adjoint Derivatives estimates scene optical properties (position, scale, rotation, cross-section, spherical harmonic coefficients) from images using gradient-based optimization with adjoint derivatives of the forward pass [S1, unofficial]. It propagates gradients through physical interactions (e.g., refractive interfaces or volumetric scattering) where detached gradients fail, such as optimizing lens heightfields for caustic patterns [S2, unofficial].

## How it works
The method minimizes a loss function $\mathcal{L}$ between a rendered image $I_{\text{render}}$ and a target image $I_{\text{target}}$ using gradient-based optimization. While the parent family defines an L2 loss, this method explicitly uses L1 error and D-SSIM plus regularization terms [S1, unofficial]. The core mechanism computes the gradient $\nabla_\theta \mathcal{L}$ by backpropagating through the differentiable forward renderer using the adjoint formulation [S2, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Target image $I_{\text{target}}$, initial parameter set $\theta_0$ (e.g., primitive geometries, optical coefficients, or lens heightfield), and a differentiable forward renderer [S1, unofficial][S2, unofficial].
*   **Outputs:** Optimized parameters $\theta^*$ that minimize $\mathcal{L}$ [S1, unofficial].

**Data Structures:**
Volumetric implementations use closed-form analytical solutions for ray-primitive intersections and transmission to eliminate sampling noise [S1, unofficial]. Geometric implementations represent surfaces as heightfield meshes [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize $\theta_0$. For volumetric scenes, start with a small number of primitives and gradually generate new ones to add detail [S1, unofficial]. For geometric scenes, initialize the geometry (e.g., a flat lens heightfield) [S2, unofficial].
2.  **Forward Pass:** Render the current scene using the differentiable forward renderer to produce $I_{\text{render}}$ [S1, unofficial][S2, unofficial].
3.  **Loss Computation:** Calculate $\mathcal{L}$ using L1 error and D-SSIM, plus regularization for anisotropy and small primitive density [S1, unofficial].
4.  **Adjoint Gradient Computation:** Compute $\nabla_\theta \mathcal{L}$ via adjoint derivatives, propagating gradients through refractive interfaces or volumetric scattering events [S2, unofficial]. Detached formulations are insufficient for these tasks [S2, unofficial].
5.  **Parameter Update:** Update $\theta$ using Bound Adam (for volumetric primitives with boundary constraints) or standard Adam [S1, unofficial][S2, unofficial].
6.  **Iteration:** Repeat steps 2–5 until convergence or a fixed number of iterations (e.g., 1000) [S2, unofficial].

**Formulas:**
*   Loss: $\mathcal{L} = \lambda_1 \| I_{\text{render}} - I_{\text{target}} \|_1 + \lambda_2 \text{D-SSIM} + \mathcal{R}_{\text{anisotropy}} + \mathcal{R}_{\text{density}}$ [S1, unofficial].
*   Gradient: $\nabla_\theta \mathcal{L}$ computed via reverse-mode automatic differentiation through the renderer's physics [S2, unofficial].

**Parameters:**
*   **Optimizer:** Bound Adam [S1, unofficial] or Adam [S2, unofficial].
*   **Iterations:** 1000 [S2, unofficial].
*   **Loss Weights:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_rendering_adjoint(target_image, initial_params, renderer, max_iterations, add_interval=10):
    params = initial_params
    for i in range(max_iterations):
        rendered_image = renderer(params)
        loss = compute_loss(rendered_image, target_image)
        gradients = compute_adjoint_gradients(loss, params, renderer)
        params = apply_optimizer_step(params, gradients, lr=0.01)
        if (i + 1) % add_interval == 0:
            # Source does not specify the exact primitive generation algorithm [G]
            params = add_primitives_to_scene(params)
    return params

def compute_loss(rendered, target):
    return sum(abs(r - t) for r, t in zip(rendered, target)) / len(rendered)

def compute_adjoint_gradients(loss, params, renderer):
    # Reverse-mode differentiation through refractive/volumetric interactions [S2, unofficial]
    return [0.0] * len(params) # Gradient computation [G]

def apply_optimizer_step(params, gradients, lr):
    return [p - lr * g for p, g in zip(params, gradients)]

def add_primitives_to_scene(params):
    # Source does not specify the exact primitive generation algorithm [G]
    return params
```

## Subtopics

### Geometric Inverse Problem (Lens Optimization)
Optimizes the heightfield of a dielectric lens to produce a target caustic pattern on a diffuse receiving plane [S2, unofficial]. It requires the attached adjoint formulation to propagate gradients through the refractive interface, as detached gradients cannot determine how vertex shifts alter downstream splat positions [S2, unofficial]. It uses an Adam optimizer for 1000 iterations [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Naive AD (ptracer) is fastest for fixed path lengths (e.g., 4) due to no replay overhead [S2, unofficial]. Among adjoint methods, lrb_3pass is fastest, followed by reslrb and lrb_2pass [S2, unofficial]. Adjoint methods are slower than detached counterparts because they compute forward ray Jacobians in both primal and backward passes [S2, unofficial].
*   **Memory Complexity:** Naive AD and buffered two-pass variants (lrb_2pass) grow linearly with path length and exceed 16 GB before path lengths 32 and 128 respectively [S2, unofficial]. Constant-memory methods (reslrb, lrb_3pass) maintain a flat memory profile [S2, unofficial].
*   **Strengths:** Enables optimization of complex geometric and material properties with noiseless gradients via closed-form volumetric calculations [S1, unofficial][S2, unofficial].
*   **Limitations:** Slower than detached methods; buffer overhead becomes significant at high path lengths [S2, unofficial].
*   **When to use:** When optimizing parameters requiring gradient propagation through complex physical interactions (e.g., refraction, volumetric scattering) where detached gradients fail [S2, unofficial].

## Background
The method is based on differentiable rendering and adjoint sensitivity analysis [S2, unofficial]. It builds on shared inverse rendering principles that minimize the difference between rendered and target images [S1, unofficial][S2, unofficial]. Volumetric variants utilize closed-form scattering solutions to reduce noise and memory usage [S1, unofficial]. Constant-memory adjoint light tracing implementations (lrb_3pass, reslrb) are detailed in recent research on differentiable light tracing [S2, unofficial].

## Sources
[S1] Don’t Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media (2025), https://qiita.com/matumu20/items/67b33681dc97ccbcc849, fetched 2026-10-27 (unofficial)
[S2] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)
