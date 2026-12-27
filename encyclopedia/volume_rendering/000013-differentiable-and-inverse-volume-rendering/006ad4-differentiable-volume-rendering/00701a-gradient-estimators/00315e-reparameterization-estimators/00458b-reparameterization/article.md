# Reparameterization

Also called: Ray Reparameterization, Silhouette Motion Compensation via Reparameterization

## Overview
Reparameterization is a technique in differentiable rendering that counteracts parameter-dependent silhouette motion and the resulting bias in differentiated rendering [S1]. It solves the problem where gradients with respect to scene geometry parameters (e.g., vertex positions) are incorrect because intersection points move discontinuously as the geometry deforms [S1]. By reparameterizing the ray integration domain, it freezes discontinuities within spherical integrals, ensuring that the Monte Carlo estimator remains differentiable with respect to the parameters [S1]. The method builds on the shared change-of-variables mechanism across the family [Parent](6499-reparameterization-estimators.md).

## How it works
The method operates within a differentiable rendering framework (specifically Path Replay Backpropagation, PRB) using a `CustomOp`-based abstraction to isolate reparameterization logic from the core integrator [S1].

**Inputs and Outputs:**
- Input: A ray $r$ defined by origin $o$ and direction $d$, and scene parameters $\theta$ (e.g., vertex positions).
- Output: A modified ray direction $d'$ and a scalar Jacobian determinant $\det(J)$, where $J$ is the Jacobian of the change of variables [S1].

**Data Structures:**
- `ray`: Contains fields `o` (origin, vector), `d` (direction, vector).
- `si`: Scene Intersection object containing hit point, normal, BSDF, and geometry ID.
- `det`: Scalar float representing the determinant of the warp field's Jacobian.

**Steps:**
1. **Reparameterization Call:** The integrator calls `reparameterize(ray)` [S1].
   - **Primal Mode:** The function returns the original ray direction $d$ and a Jacobian determinant of $1$ [S1]. It has no effect on the forward rendering path [S1].
   - **Differentiated Mode:** The function traces auxiliary rays to construct a "warp field" that counteracts silhouette motion [S1]. It computes the Jacobian determinant $\det$ of this change of variables [S1].
2. **Ray Intersection:** The reparameterized ray is used to intersect the scene: `si = scene.ray_intersect(ray)` [S1].
3. **Gradient Scattering:** During backpropagation, the reverse-mode derivative of the warp field is used to scatter scene parameter gradients into the intersected geometry [S1]. This accounts for the dependence of the BSDF at adjacent vertices $x_{i-1}$ and $x_{i+1}$ on the perturbed position of vertex $x_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_step(ray, scene, mode):
    # 1. Reparameterization Call
    if mode == "primal":
        # Primal Mode: returns original direction and Jacobian determinant of 1
        ray.d, det = ray.d, 1.0
    else:
        # Differentiated Mode: trace auxiliary rays to construct a warp field
        # [Comment] Sources do not specify the exact auxiliary ray tracing algorithm.
        # Standard approach: perturb ray direction, trace to intersection, compute displacement.
        warp_field = None # [Comment] Sources do not specify implementation.
        # Compute Jacobian determinant of the change of variables
        # [Comment] Sources do not specify the exact Jacobian computation.
        # Standard approach: compute partial derivatives of the warp field components.
        det = None # [Comment] Sources do not specify implementation.
        ray.d = warp_field(ray.d)

    # 2. Ray Intersection
    si = scene.ray_intersect(ray)

    # 3. Gradient Scattering (handled during backpropagation)
    # During reverse-mode AD, the derivative of the warp field scatters scene parameter gradients
    # into the intersected geometry, accounting for BSDF dependence at adjacent vertices x_{i-1} and x_{i+1} [S1].
    return si, det
```

**Edge Cases and Pitfalls:**
- **Dielectric Interfaces:** Derivatives are biased when reparameterizing through perfectly specular interfaces (e.g., glass of water) [S1]. This is an open research problem [S1].
- **Program Size:** The introduction of reparameterizations and the steps needed to evaluate derivatives of adjacent vertices leads to very large computational graphs compared to primal rendering or non-reparameterized methods [S1].

## Subtopics

### Reparameterized PRB Benchmark
A specific application and evaluation of the reparameterization method within the Path Replay Backpropagation (PRB) framework [S1]. It introduces reparameterizations and the necessary steps to evaluate derivatives of adjacent vertices, resulting in significantly larger programs compared to primal rendering [S1]. Polymorphism-related optimizations (dead code elimination, value numbering, constant propagation) produce a 6.6× speedup on the OptiX backend [S1]. Loop state optimizations yield relatively modest runtime improvements (a few percent) [S1]. Loop state optimizations may be more effective in methods using attached Monte Carlo sampling, where large sets of derivatives must be exchanged between loop iterations [S1]. Derivatives remain biased in scenes containing dielectric objects (e.g., glass of water) [S1].

## Operating characteristics
- **Complexity:** The method increases the complexity of the computational graph substantially [S1]. The number of generated kernel subroutines and the amount of data exchanged through function inputs, outputs, and loop state variables increase significantly compared to non-reparameterized methods [S1].
- **Performance:** On the OptiX backend, polymorphism-related optimizations are critical, providing a 6.6× speedup [S1]. On CUDA and LLVM backends, the benefits of these optimizations are also visible but vary [S1].
- **Strengths:** It correctly handles gradients for scene geometry parameters by freezing silhouette motion, which is essential for differentiable rendering of deformable geometry [S1].
- **Limitations:** It does not currently handle perfectly specular interfaces (dielectrics) correctly, leading to biased gradients [S1]. The large program size can impact compilation time and memory usage [S1].

## Background
The method was introduced by Wenzel Jakob, Sébastien Speierer, Nicolas Roussel, and Delio Vicini in the context of the DR.JIT library and Path Replay Backpropagation [S1]. It builds on the concept of using auxiliary rays to construct a warp field, as referenced from Bangaru et al. 2020 [S1]. The technique is part of the broader effort to make differentiable rendering practical for complex scenes by handling the discontinuities introduced by geometry parameters [S1].

## Sources
[S1] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
