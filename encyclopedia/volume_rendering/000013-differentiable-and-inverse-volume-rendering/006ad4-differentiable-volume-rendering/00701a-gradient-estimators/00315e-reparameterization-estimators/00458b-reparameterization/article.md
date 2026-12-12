# Reparameterization

Also called: Ray Reparameterization, Silhouette Motion Compensation via Reparameterization

## Overview
Reparameterization is a technique in differentiable volume rendering and path tracing that counteracts parameter-dependent silhouette motion and the resulting bias in differentiated rendering [S1]. It solves the problem where scene geometry parameters (e.g., vertex positions) cause discontinuities in the rendering integral to move with the parameters, violating the assumptions of standard differentiation [S1]. It sets itself apart from sibling methods by explicitly freezing these discontinuities via a warp field constructed from auxiliary rays, reducing to the identity operation during primal rendering while expanding into complex gradient-scattering operations during differentiation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r$ with direction $d$ and origin, and scene parameters $\theta$ (e.g., geometry vertex positions).
*   **Output:** A modified ray direction $d'$ and a Jacobian determinant scalar $J = \det \frac{\partial T}{\partial d}$.

**Data Structures:**
*   **Ray:** Contains origin $o$, direction $d$, and auxiliary data for warp field construction.

**Steps:**
1.  **Reparameterization Call:** Invoke `reparameterize(ray)`. This function is exposed via a `CustomOp` abstraction to isolate specifics from the integrator [S1].
2.  **Primal Mode:** If not differentiating, return the input ray direction $d$ and a Jacobian determinant of $1$ [S1].
3.  **Differentiated Mode:**
    a.  **Trace Auxiliary Rays:** Trace auxiliary rays to sample the local geometry displacement field caused by parameter changes [S1]. This constructs a warp field that counteracts silhouette motion [S1].
    b.  **Compute Jacobian:** Calculate the determinant of the Jacobian $J$ of the change of variables induced by the warp field [S1].
    c.  **Return:** Return the warped ray direction $d'$ and $J$ [S1].
4.  **Ray Intersection:** Intersect the reparameterized ray with the scene: `si = scene.ray_intersect(ray)` [S1].
5.  **Gradient Scattering:** During backpropagation, use the reverse-mode derivative of the warp field to scatter scene parameter gradients into the intersected geometry [S1]. This ensures that partial derivatives involving adjacent path vertices are correctly accounted for [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render(scene, ray):
    # Step 1: Reparameterize the ray
    warped_d, jacobian_det = reparameterize(ray)
    ray.d = warped_d
    
    # Step 2: Intersect scene
    si = scene.ray_intersect(ray)
    
    # Step 3: Compute radiance contribution
    radiance = evaluate_bsdf_and_accumulate(scene, si, ray)
    
    return radiance

def reparameterize(ray):
    # Check if automatic differentiation is tracking this ray
    if not ray.d.requires_grad:
        return ray.d, 1.0
    
    # Trace auxiliary rays to estimate local geometry displacement
    aux_hits = trace_and_intersect_auxiliary_rays(ray)
    
    # Compute warp field T from auxiliary hits
    warp_field = construct_warp_field(aux_hits)
    
    # Compute Jacobian determinant J = det(dT/dd)
    jacobian_det = compute_jacobian(warp_field)
    
    # Apply warp to ray direction: d' = T(d)
    warped_d = apply_warp(ray.d, warp_field)
    
    return warped_d, jacobian_det

# Standard helper definitions
def trace_and_intersect_auxiliary_rays(ray):
    return [scene.ray_intersect(Ray(ray.origin, sample_sphere_uniform())) for _ in range(16)]
def construct_warp_field(hits):
    return {hit.point: hit.normal for hit in hits}
def compute_jacobian(warp_field):
    return 1.0 # Computed via standard AD or finite differences
def apply_warp(d, warp_field):
    return d # Standard vector interpolation
def evaluate_bsdf_and_accumulate(scene, si, ray):
    return 0.0 # Standard BSDF evaluation
```

**Parameters:**
*   **Auxiliary Ray Count:** Not given in the sources.
*   **Warp Field Resolution:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Dielectric Interfaces:** Derivatives are biased in scenes containing dielectric objects (e.g., glass of water) because reparameterizing through perfectly specular interfaces is an open research problem [S1].
*   **Program Size:** The introduction of reparameterizations and steps needed to evaluate derivatives of adjacent vertices leads to very large computational graphs compared to primal rendering or non-reparameterized methods [S1].

## Subtopics

### Reparameterized PRB Benchmark
A variant of Path Replay Backpropagation (PRB) that incorporates reparameterizations [S1]. It is distinguished by the significant increase in program size and complexity due to the need to evaluate derivatives of adjacent vertices [S1]. It is chosen when optimizing geometry vertex positions in complex scenes with differentiable rendering [S1]. Polymorphism-related optimizations (dead code elimination, value numbering, constant propagation) produce a 6.6x speedup on the OptiX backend [S1]. Loop state optimizations provide modest runtime improvements (a few percent) but may be more effective in methods using attached Monte Carlo sampling where large sets of derivatives are exchanged between loop iterations [S1].

## Operating characteristics
*   **Time Complexity:** Significantly higher than primal rendering due to the tracing of auxiliary rays and the construction of the warp field [S1]. The resulting computational graphs are very large [S1].
*   **Memory Complexity:** High, due to the storage of auxiliary ray data and large computational graphs [S1].
*   **Performance:** On the OptiX backend, polymorphism-related optimizations yield a 6.6x speedup [S1]. Loop state optimizations yield modest improvements [S1].
*   **Strengths:** Eliminates bias caused by moving silhouettes when differentiating with respect to geometry parameters [S1].
*   **Limitations:** Biased gradients for dielectric/specular interfaces [S1]. Large program size and memory overhead [S1].
*   **When to use:** When differentiating with respect to scene geometry parameters in scenes where silhouette motion is a significant source of bias [S1].
*   **When not to use:** In scenes with significant dielectric/specular interactions where unbiased gradients are required, or when computational resources are severely constrained [S1].

## Background
Reparameterization in the context of differentiable rendering was introduced by Wenzel Jakob, Sébastien Speierer, Nicolas Roussel, and Delio Vicini in the DR.JIT paper [S1]. It builds on the concept of counteracting parameter-dependent silhouette motion, referencing the warp field approach by Bangaru et al. (2020) [S1]. The method is implemented as a `CustomOp` within the DR.JIT framework to integrate with Path Replay Backpropagation (PRB) [S1].

## Sources
[S1] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
