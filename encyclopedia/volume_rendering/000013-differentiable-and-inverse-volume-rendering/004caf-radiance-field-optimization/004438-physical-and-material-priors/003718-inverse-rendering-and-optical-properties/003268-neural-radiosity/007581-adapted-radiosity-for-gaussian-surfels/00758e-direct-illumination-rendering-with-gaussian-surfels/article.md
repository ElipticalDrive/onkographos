# Direct Illumination Rendering with Gaussian Surfels

Also called: Forward Rendering with Gaussian Surfels

## Overview
This method computes the outgoing radiance of Gaussian surfels under direct illumination only, treating light sources as special infinitesimal emissive Gaussian surfels [S1]. It differs from global illumination variants by ignoring inter-reflections, resulting in a non-recursive equation that can be evaluated directly without iterative solvers [S1]. It builds on [Adapted Radiosity for Gaussian Surfels](23269-adapted-radiosity-for-gaussian-surfels.md) by specializing the framework to direct light transport [S1].

## How it works
**Inputs:**
- Set of Gaussian surfels representing geometry and material [S1].
- Set of light sources (LS), represented as point lights, directional lights (approximated), or environment maps [S1].
- Kernel function $\kappa$ (e.g., Gaussian, Uniform, Dirac delta) with local support $P$ [S1].

**Outputs:**
- Outgoing radiosity coefficients $\mathbf{B}_i^c$ for each surfel $i$ [S1].

**Data Structures:**
Each Gaussian surfel $i$ stores:
- Center position $\mathbf{p}_i$ [S1].
- Opacity $\alpha_i$ [S1].
- Surface normal $\mathbf{n}_i$ [S1].
- Emission coefficient vector $\mathbf{E}_i^c$ (spherical harmonics coefficients) [S1].
- BRDF coefficient vector $\mathbf{f}_i^c$ (spherical harmonics coefficients) [S1].
- Kernel integral $\Lambda_i = \int_P \kappa(\mathbf{x}) d\mathbf{x}$ [S1].

Light sources $j \in \text{LS}$ are treated as emissive surfels with:
- Position $\mathbf{p}_j$ [S1].
- Emission coefficient $\mathbf{E}_j^c$ [S1].
- For directional lights: position far away, inverse square falloff disabled [S1].

**Formulas:**
The forward rendering equation for direct illumination is [S1]:
$$
\mathbf{B}_i^c = \mathbf{E}_i^c + \frac{\alpha_i(\mathbf{p}_i)}{\Lambda_i} \times \sum_{j \in \text{LS}} \int_{P_j} \mathbf{f}_i(\omega_I) \times \left( \mathbf{Y}(\omega_I)^T \mathbf{E}_j^c \right) \times \mathbf{V}_{ji}(\mathbf{p}_j, \mathbf{x}) d\mathbf{x}
$$
Where:
- $\mathbf{B}_i^c$: Outgoing radiosity coefficient vector for surfel $i$.
- $\mathbf{E}_i^c$: Emission coefficient vector for surfel $i$.
- $\alpha_i(\mathbf{p}_i)$: Opacity of surfel $i$ at its center.
- $\Lambda_i$: Integral of the kernel function $\kappa$ over its support $P$.
- $\text{LS}$: Set of light source indices.
- $\mathbf{f}_i(\omega_I)$: BRDF of surfel $i$ evaluated at incoming direction $\omega_I$.
- $\mathbf{Y}(\omega_I)$: Spherical harmonics basis vector evaluated at $\omega_I$.
- $\mathbf{E}_j^c$: Emission coefficient vector of light source $j$.
- $\mathbf{V}_{ji}(\mathbf{p}_j, \mathbf{x})$: Fused decay component including angular factor, kernel, and visibility.

Intermediate terms [S1]:
$$
\omega_I = \frac{\mathbf{x} - \mathbf{p}_j}{\|\mathbf{x} - \mathbf{p}_j\|_2^2}
$$
$$
\mathbf{f}_i(\omega_I) = \mathbf{f}_i^c \times \bar{\mathbf{Y}}(\omega_I)
$$
$$
V_{ji}(\mathbf{p}_j, \mathbf{x}) = \frac{|\mathbf{n}_i \cdot \omega_I|}{\|\mathbf{x} - \mathbf{p}_j\|_2^2} \kappa_i(\mathbf{x}) \prod_{k=1}^{j-1} (1 - \alpha_k)
$$
Where:
- $\omega_I$: Incoming direction term from point $\mathbf{x}$ in light source support to surfel $i$.
- $\mathbf{f}_i^c$: BRDF coefficient vector for surfel $i$.
- $\bar{\mathbf{Y}}(\omega_I)$: Conjugate or specific basis transformation for BRDF evaluation [S1].
- $\mathbf{n}_i$: Surface normal of surfel $i$.
- $\kappa_i(\mathbf{x})$: Kernel function value at point $\mathbf{x}$ for surfel $i$.
- $\alpha_k$: Opacity of preceding kernels (visibility term).

**Parameters:**
- Kernel type: Gaussian, Uniform, or Dirac delta [S1].
- Light representation: Point lights are standard; directional lights are approximated by placing point lights far away and disabling inverse square falloff [S1]. Environment maps are handled similarly [S1].

**Pitfalls:**
- The equation is non-recursive, so no iterative solver is needed [S1].
- Gradient calculation is efficient via auto-differentiation [S1].
- Partial understanding of full light transport (direct illumination alone) benefits sparse-view relighting compared to data-driven approaches [S1].
- The method effectively caches radiance within each kernel, enabling view-independent rendering as with classical radiosity theory [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_direct_illumination(surfels, light_sources):
    """
    Compute outgoing radiosity coefficients for direct illumination.
    """
    B_i_c = []
    for surfel in surfels:
        p_i = surfel.p_i
        alpha_i = surfel.alpha_i
        n_i = surfel.n_i
        E_i_c = surfel.E_i_c
        f_i_c = surfel.f_i_c
        Lambda_i = surfel.Lambda_i
        kappa_i = surfel.kappa_i

        # Initialize outgoing radiosity with emission
        B_i = list(E_i_c)

        for light in light_sources:
            p_j = light.p_j
            E_j_c = light.E_j_c

            # For point/directional lights, the integral over P_j collapses to evaluation at p_j
            x = p_j

            # Compute distance squared between surfel and light
            dx = [x[k] - p_i[k] for k in range(3)]
            dist_sq = sum(d * d for d in dx)
            if dist_sq < 1e-12:
                dist_sq = 1e-12

            # Incoming direction term (as defined in sources)
            omega_I = [dx[k] / dist_sq for k in range(3)]

            # Evaluate BRDF: f_i(omega_I) = f_i_c * Y_bar(omega_I)
            # SH basis evaluation is standard; not given in sources [G]
            Y_bar_omega_I = evaluate_sh_conjugate(omega_I)
            f_i_omega_I = [f_i_c[k] * Y_bar_omega_I[k] for k in range(len(f_i_c))]

            # Evaluate emission term: Y(omega_I)^T E_j_c
            Y_omega_I = evaluate_sh_basis(omega_I)
            emission_term = sum(Y_omega_I[k] * E_j_c[k] for k in range(len(E_j_c)))

            # Compute fused decay component V_ji
            # V_ji = |n_i . omega_I| / ||x - p_j||_2^2 * kappa_i(x) * visibility
            angular_factor = abs(sum(n_i[k] * omega_I[k] for k in range(3)))
            kernel_value = kappa_i(x)
            visibility = 1.0  # Assumes no occlusion from other kernels for direct illumination

            V_ji = (angular_factor / dist_sq) * kernel_value * visibility

            # Accumulate integral term
            integral_term = [f_i_omega_I[k] * emission_term * V_ji for k in range(len(f_i_omega_I))]

            # Normalize by opacity and kernel integral, then add
            scale = alpha_i / Lambda_i
            B_i = [B_i[k] + scale * integral_term[k] for k in range(len(B_i))]

        B_i_c.append(B_i)
    return B_i_c

def evaluate_sh_basis(omega_I):
    # Standard spherical harmonics basis evaluation [G]
    # Returns vector of basis functions at direction omega_I
    pass  # Not given in the sources.

def evaluate_sh_conjugate(omega_I):
    # Standard conjugate spherical harmonics basis evaluation [G]
    # Returns vector of conjugate basis functions at direction omega_I
    pass  # Not given in the sources.
```

## Subtopics

### [Global Illumination Rendering with Gaussian Surfels](23295-global-illumination-rendering-with-gaussian-surfels.md)
Extends the framework to model global illumination by accounting for inter-reflections, treating light sources as special Gaussian surfels and assuming non-overlapping kernels. Unlike direct illumination, it handles indirect light transport for accurate geometry reconstruction in scenes with rich inter-reflections.

## Operating characteristics
- **Time Complexity:** Non-recursive, allowing direct evaluation without iterative solvers [S1]. Gradient calculation is efficient via auto-differentiation [S1].
- **Memory Complexity:** Depends on the number of surfels and light sources [S1]. Each surfel stores coefficients and kernel parameters [S1].
- **Performance:** Effective for sparse-view relighting compared to data-driven approaches [S1]. View-independent rendering as with classical radiosity theory [S1].
- **Strengths:** Direct evaluation, efficient gradients, view-independent rendering, handles various light types (point, directional, environment maps) [S1].
- **Limitations:** Only models direct illumination, ignoring inter-reflections [S1]. Approximations for directional lights and environment maps [S1].
- **When to use:** Scenes with dominant direct illumination, sparse-view relighting, view-independent rendering requirements [S1].
- **When not to use:** Scenes requiring inter-reflections or global illumination effects, which require the global illumination variant [S1].

## Background
Originated in the paper "Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction" [S1]. The method builds on classical radiosity theory, caching radiance within kernels for view-independent rendering [S1]. It supports optimization of lighting and geometry through differentiable rendering [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
