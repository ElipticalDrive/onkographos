# Boundary Relaxation for Differentiable SDF Rendering

Also called: Relaxed Visibility Boundary, Thin Band Relaxation

## Overview
Boundary Relaxation is a method for differentiable rendering of Signed Distance Fields (SDFs) that addresses non-differentiable visibility discontinuities by relaxing the sharp visibility boundary into a thin band [S1]. This allows accurate gradient computation with respect to scene parameters while retaining surface representations for forward rendering, avoiding the high variance of area sampling or the complexity of boundary sampling data structures [S1]. It differs from boundary sampling methods (e.g., Li et al. 2018, Zhang et al. 2020) by using a simple thin band relaxation instead of complex data structures like 6D Hough trees, and from area sampling methods (e.g., Loubet et al. 2019, Vicini et al. 2022) by introducing a small, controlled bias in exchange for low variance and architectural simplicity [S1]. Unlike volume-based methods (e.g., IDR, NeRF) that relax the entire surface into a volume, this method retains a surface representation for forward rendering and only relaxes the boundary to a thin volume/band for discontinuity sampling [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene parameters $\theta$ (defining the SDF and materials), camera parameters, and the SDF function $SDF(\mathbf{x})$ [S1].
*   **Outputs:** Rendered image radiance and gradients $\frac{\partial L}{\partial \theta}$ [S1].

**Data Structures:**
*   **SDF:** A function mapping $\mathbf{x} \in \mathbb{R}^3 \to \mathbb{R}$ [S1]. Convention: negative inside, positive outside [S1].
*   **Normal Field:** $\mathbf{n}(\mathbf{x}) = \frac{\nabla SDF(\mathbf{x})}{\|\nabla SDF(\mathbf{x})\|}$ [S1].
*   **Normal Velocity:** $\mathbf{v}(\mathbf{x})$ is defined as the change of the surface at $\mathbf{x}$ along its normal with respect to a perturbation of $\theta$ [S1]. The exact analytical formula is not fully provided in the sources [S1].

**Rendering Equation:**
The outgoing radiance $L_0$ at point $\mathbf{x}$ in direction $\omega_0$ is:
$$L_0(\mathbf{x}, \omega_0) = L_e(\mathbf{x}, \omega_0) + \int_{S^2} f_S(\mathbf{x}, \omega, \omega_0) L_i^\perp(\mathbf{x}, \omega) \, d\sigma(\omega)$$
where $L_e$ is emission, $f_S$ is BSDF, and $L_i^\perp(\mathbf{x}, \omega) = L_i(\mathbf{r}(\mathbf{x}, \omega), -\omega) |\omega \cdot \mathbf{n}(\mathbf{x})|$ is the visible incident radiance [S1].

**Algorithm Steps:**
1.  **Identify Discontinuities:** For a given point $\mathbf{x}$ and direction $\omega$, identify the set of visibility-induced discontinuities $B \subset S^2$ [S1]. Each direction $\omega \in B$ is associated with a distant silhouette point $\mathbf{x}^*$ [S1].
2.  **Relax Boundary:** Instead of treating the boundary $B$ as a sharp discontinuity, relax it into a thin band $A$ [S1]. This corresponds to relaxing the surfaces to thin volumes for sampling discontinuities [S1].
3.  **Sample Band:** Sample directions within the relaxed band $A$ [S1]. The SDF allows easy sampling of this band because the normal field $\mathbf{n}(\mathbf{x})$ is defined everywhere in the neighborhood of the surface [S1].
4.  **Compute Gradient:** Compute the gradient of the rendered image with respect to scene parameters $\theta$ by integrating over the relaxed band [S1]. The method embraces nonzero bias in exchange for low variance and architectural simplicity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_sdf_boundary_relaxation(scene_params, camera, sdf):
    image = []
    gradients = []
    for ray_origin, ray_direction in camera.cast_rays():
        hit_point = sdf.find_intersection(ray_origin, ray_direction)
        if hit_point is None:
            image.append(0.0)
            gradients.append(0.0)
            continue

        grad_sdf = sdf.compute_gradient(hit_point)
        hit_normal = grad_sdf / norm(grad_sdf)

        # 1. Identify Discontinuities: Find directions on the unit sphere where visibility changes.
        discontinuity_directions = [] # [G] Standard visibility boundary detection.

        # 2. Relax Boundary: Expand sharp boundary directions into a spherical neighborhood.
        band_width = 0.0 # Not given in the sources.
        relaxed_band = [] # [G] Expand discontinuity_directions by band_width.

        # 3. Sample Band: Uniformly sample directions within the neighborhood.
        num_samples = 0 # Not given in the sources.
        samples = [] # [G] Sample num_samples from relaxed_band.

        radiance = 0.0
        grad_contrib = 0.0

        for sample_dir in samples:
            # Compute visible incident radiance L_i_perp(x, omega) = L_i(r(x, omega), -omega) |omega . n(x)|
            ray_hit = trace_ray(hit_point, sample_dir, sdf, scene_params)
            L_i_perp = ray_hit.radiance * abs(dot(sample_dir, hit_normal))

            bsdf = evaluate_bsdf(hit_point, sample_dir, ray_direction, scene_params)
            radiance += bsdf * L_i_perp

            # 4. Compute Gradient: Integrate the radiance jump scaled by normal velocity over the relaxed band.
            delta_L = compute_radiance_jump(hit_point, sample_dir, discontinuity_directions, sdf, scene_params)
            normal_velocity = compute_normal_velocity(hit_point, scene_params)
            grad_contrib += delta_L * normal_velocity / band_width

        image.append(radiance / num_samples)
        gradients.append(grad_contrib / num_samples)
    return image, gradients

def trace_ray(origin, direction, sdf, scene_params):
    # [G] Standard ray marching to compute incident radiance.
    return type('RayHit', (), {'radiance': 0.0})()

def evaluate_bsdf(hit_point, incoming, outgoing, scene_params):
    # [G] Standard BSDF evaluation.
    return 1.0

def compute_radiance_jump(hit_point, direction, boundaries, sdf, scene_params):
    # [G] Computes the step change in incident radiance across the oriented boundary.
    return 0.0

def compute_normal_velocity(hit_point, scene_params):
    # [G] Computes the change of the surface at hit_point along its normal
    # with respect to a perturbation of scene parameters theta.
    return 0.0
```

**Parameters:**
*   **Band Width:** Not given in the sources.
*   **Number of Samples:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Numerical errors in SDF evaluation can affect the normal field and thus the gradient computation [S1].
*   **Boundaries:** The relaxation introduces a bias. The width of the band must be chosen carefully to balance bias and variance [S1].
*   **Degenerate Input:** If the SDF is not well-defined or has singularities, the normal field may be undefined, leading to errors [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method is demonstrated to be robust and competitive with or superior to existing work in end-to-end inverse rendering tasks [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Low variance, architectural simplicity, retains surface representation for forward rendering [S1].
*   **Limitations:** Introduces nonzero bias [S1].
*   **When to use:** When low variance and simplicity are prioritized over zero bias, and when the underlying surface is represented by an SDF [S1].
*   **When not to use:** When zero bias is strictly required, or when the surface is not represented by an SDF [S1].

## Background
*   **Origin:** The method was introduced by Ziyi Zhang, Wenzel Jakob, and Steve Marschner [S1].
*   **History:** It addresses the problem of non-differentiable visibility discontinuities in physically based rendering, which breaks the assumption that the derivative of an integral equals the integral of the derivative [S1].
*   **Usage:** It is used in inverse rendering tasks, generative AI, sensor design, and visual arts [S1].

## Sources
[S1] A Simple Approach to Differentiable Rendering of SDFs, https://doi.org/10.1145/3680528.3687573, fetched 2026-10-26
