# Monte Carlo Estimation of Differentiable Path Integrals

Also called: Analytical Gradient of Forward Model via Path Score Function, Derivative of MCF, Differentiable Monte Carlo Integration, Differentable Monte Carlo Path Tracing, Differentiable Ray Tracing, Gradient Estimation via Path Integral, PSF-based gradient derivation, Path-Space Differentiable Rendering (PSDR)

## Overview
This method computes unbiased gradients of the light transport integral with respect to scene parameters (geometry, materials, lighting) by differentiating through the Monte Carlo path tracing process [S1, S4]. It solves the inverse problem of estimating unknown scene properties by enabling gradient descent optimization [S1]. Unlike approximated methods that introduce inaccuracies, this approach provides unbiased gradient estimates by explicitly sampling or reparameterizing visibility boundaries (silhouettes and shadow edges) in addition to interior path contributions [S4]. It builds on [Path Integral and Path-Space Differentiation](19894-path-integral-and-path-space-differentiation.md) by providing the specific Monte Carlo estimators for the interior and boundary terms derived from the Reynolds Transport Theorem [G].

## How it works
The method estimates the gradient of the pixel intensity $I$ with respect to a scene parameter $\pi$ (or $\boldsymbol{\mathcal{M}}$) by decomposing the derivative into an interior term and a boundary term, then estimating both via Monte Carlo integration [S3, S4].

### Inputs and Outputs
*   **Inputs:** Scene parameters $\boldsymbol{\mathcal{M}}$ (e.g., scattering coefficients $\beta$, geometry positions, BRDF parameters) [S1, S4]. Path sampling distribution $p(\bar{\mathbf{x}})$ over path space $\mathcal{P}$ [S3]. Number of samples $N$ [S3].
*   **Outputs:** Unbiased estimate of the gradient $\frac{\partial I}{\partial \pi}$ or $\frac{\partial \mathcal{F}_d}{\partial m_v}$ [S1, S3].

### Data Structures
*   **Path $\bar{\mathbf{x}}$:** A sequence of vertices $\mathbf{x}_0, \dots, \mathbf{x}_B$, where $\mathbf{x}_0$ is the light source, $\mathbf{x}_B$ is the camera (or detector), and intermediate vertices are surface or medium scattering points [S3].
*   **Path Contribution Function $\hat{f}(\bar{\mathbf{x}})$:** The weight of a path, defined as the product of emitted radiance, transmittance, scattering functions, and the pixel response function $W_d$ [G].
*   **Path Score Function (PSF) $S_{v,d}(\bar{\mathbf{x}}|\boldsymbol{\mathcal{M}})$:** The logarithmic derivative of the path contribution function with respect to parameter $m_v$, defined as:
    $$
    S_{v,d}(\bar{\mathbf{x}}|\boldsymbol{\mathcal{M}}) \triangleq \frac{\partial}{\partial m_v} W_d(\mathbf{x}_{B-1}, \mathbf{x}_B) + \sum_{b=0}^{B-1} \frac{\partial}{\partial m_v} g_b(\mathbf{x}_{b-1}, \mathbf{x}_b, \mathbf{x}_{b+1})
    $$
    where $g_b$ represents the scattering/transmittance contribution of segment $b$ [S2, unofficial].

### Formulas
The gradient of the forward model $\mathcal{F}_d$ with respect to parameter $m_v$ is:
$$
\frac{\partial \mathcal{F}_d(\boldsymbol{\mathcal{M}})}{\partial m_v} = \int_{\mathcal{P}} f_d(\bar{\mathbf{x}}|\boldsymbol{\mathcal{M}}) \cdot S_{v,d}(\bar{\mathbf{x}}|\boldsymbol{\mathcal{M}}) d\bar{\mathbf{x}} + \int_{\partial\hat{\Omega}} f_d(\bar{\mathbf{x}}|\boldsymbol{\mathcal{M}}) V_{\partial}(\mathbf{p}_K) d\mu_{\partial}
$$
The Monte Carlo estimator for the interior term using $N$ samples is:
$$
\left\langle \frac{\partial I}{\partial \pi} \right\rangle_{\text{int}} = \frac{1}{N} \sum_{i=1}^N \frac{\hat{f}(\bar{\mathbf{x}}_i)}{p(\bar{\mathbf{x}}_i)} S_{v,d}(\bar{\mathbf{x}}_i|\boldsymbol{\mathcal{M}})
$$
For boundary terms, points are sampled on discontinuity boundaries (primary visibility boundary for silhouettes, secondary for shadow edges), and the gradient is estimated by integrating the path contribution weighted by the boundary velocity $V_{\partial}$ [S3].

### Specific Derivatives (Scattering Coefficients)
For a cloud/air scattering model with parameters $\beta_v^c$ (cloud) and $\beta_v^a$ (air) in voxel $v$, the PSF $S_{v,d}$ for $\beta_v^c$ is derived as follows [S2, unofficial]:

1.  **Transmittance Derivative:** For segment $b$, the transmittance $T(\mathbf{x}_b, \mathbf{x}_{b+1})$ derivative with respect to $\beta_v^c$ contributes $-l_{b,v}$, where $l_{b,v}$ is the length of segment $b$ inside voxel $v$ [S2, unofficial].
2.  **Scattering Derivative:** For intermediate vertices $\mathbf{x}_b \in \mathcal{V}_v$ (vertices inside voxel $v$), the normalized derivative of the scattering function $f_s$ is:
    $$
    \frac{\partial f_s}{\partial \beta_v^c} \frac{1}{f_s} = \left( \beta_v^c + \frac{\varpi_a f_p^a(\theta_{b-1,b})}{\varpi_c f_p^c(\theta_{b-1,b})} \beta_v^a \right)^{-1}
    $$
    where $\varpi_c, \varpi_a$ are mixing weights and $f_p^c, f_p^a$ are phase functions [S2, unofficial]. If $\mathbf{x}_b \notin \mathcal{V}_v$, this term is 0 [S2, unofficial].
3.  **Combined PSF:**
    $$
    S_{v,d}(\bar{\mathbf{x}} | \boldsymbol{\mathcal{M}}) = - \sum_{b=0}^B l_{b,v} + \sum_{b=0}^{B-1} \begin{cases} \left( \beta_v^c + \frac{\varpi_a f_p^a(\theta_{b-1,b})}{\varpi_c f_p^c(\theta_{b-1,b})} \beta_v^a \right)^{-1} & \text{if } \mathbf{x}_b \in \mathcal{V}_v \\ 0 & \text{else} \end{cases}
    $$
    Note: The derivation in [Loeub et al., 2020] is missing the factor $\frac{\varpi_a f_p^a}{\varpi_c f_p^c}$ in the denominator term, which is required for correctness [S2, unofficial].

### Algorithm Steps
1.  **Sample Paths:** Generate $N$ paths $\bar{\mathbf{x}}_i$ using standard path tracing, sampling directions $\omega_i$ and vertices according to $p(\bar{\mathbf{x}})$ [S1, S3].
2.  **Compute Interior Gradient:** For each path, calculate the PSF $S_{v,d}$ by summing the normalized derivatives of transmittance and scattering functions along the path segments [S2, unofficial].
3.  **Sample Boundary Points:** Primary boundary (silhouettes) points are sampled on geometry edges [S3]. Secondary boundary (shadow edges) points are sampled on triangle edges, connected to the light source, and traced back to the surface to find intersections [S3].
4.  **Compute Boundary Gradient:** For each boundary sample, compute the path contribution and multiply by the boundary velocity $V_{\partial}$ (the derivative of the boundary position with respect to $\pi$) [S3].
5.  **Aggregate:** Sum the interior and boundary contributions, divided by $N$, to obtain the unbiased gradient estimate [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient(scene_params, voxel_v, num_samples):
    """
    Computes the unbiased gradient of the rendered image intensity
    with respect to scene parameters using Monte Carlo estimation.
    """
    interior_sum = 0.0
    boundary_sum = 0.0
    interior_count = 0
    boundary_count = 0

    for _ in range(num_samples):
        # 1. Sample interior path using standard path tracing [S1, S3]
        path = sample_path(scene_params)
        if path is not None:
            psf = compute_psf_interior(path, scene_params, voxel_v)
            weight = path.contribution / path.probability
            interior_sum += weight * psf
            interior_count += 1

        # 2. Sample primary boundary (silhouettes) [S3]
        for pt in sample_silhouette_edges(scene_params):
            velocity = compute_boundary_velocity(pt, scene_params)
            contrib = compute_boundary_path_contribution(pt, scene_params)
            boundary_sum += contrib * velocity
            boundary_count += 1

        # 3. Sample secondary boundary (shadow edges) [S3]
        for pt in sample_shadow_edges(scene_params):
            velocity = compute_boundary_velocity(pt, scene_params)
            contrib = compute_boundary_path_contribution(pt, scene_params)
            boundary_sum += contrib * velocity
            boundary_count += 1

    grad_interior = interior_sum / max(interior_count, 1)
    grad_boundary = boundary_sum / max(boundary_count, 1)
    return grad_interior + grad_boundary

def sample_path(params):
    """Generates vertices x_0...x_B and computes path probability and contribution [G]."""
    # Standard Monte Carlo path generation [G]
    pass

def sample_silhouette_edges(params):
    """Samples points uniformly on triangle edges of the geometry [S3]."""
    # Standard edge sampling [G]
    pass

def sample_shadow_edges(params):
    """Samples points on triangle edges, connects them to the light source, and traces rays back to the surface to find shadow edge intersections [S3]."""
    # Standard ray tracing from light to surface [G]
    pass

def compute_psf_interior(path, params, voxel_v):
    """Computes the sum of normalized derivatives for transmittance and scattering [S2, unofficial]."""
    psf = 0.0
    B = len(path.vertices) - 1

    # Transmittance derivative: sum b=0 to B [S2, unofficial]
    for b in range(B + 1):
        length_in_voxel = compute_segment_voxel_length(path.segments[b], voxel_v)
        psf -= length_in_voxel

    # Scattering derivative: sum b=0 to B-1 [S2, unofficial]
    for b in range(B):
        vertex = path.vertices[b]
        if vertex in voxel_v.vertices:
            beta_c = params.beta_cloud
            beta_a = params.beta_air
            w_c = params.weight_cloud
            w_a = params.weight_air
            # Phase functions evaluated at scattering angle theta_{b-1,b} [S2, unofficial]
            f_p_c = params.phase_function_cloud(vertex.theta_prev, vertex.theta_next)
            f_p_a = params.phase_function_air(vertex.theta_prev, vertex.theta_next)
            term = beta_c + (w_a * f_p_a) / (w_c * f_p_c) * beta_a
            psf += 1.0 / term
    return psf

def compute_segment_voxel_length(segment, voxel_v):
    """Computes the length of a ray segment inside a voxel using standard ray-box intersection [G]."""
    # Standard ray-box intersection algorithm [G]
    pass

def compute_boundary_velocity(pt, params):
    """Computes the derivative of the boundary position with respect to parameter pi [S3]."""
    # Standard geometric derivative computation [G]
    pass

def compute_boundary_path_contribution(pt, params):
    """Evaluates the path contribution function at the boundary point [G]."""
    # Standard path contribution evaluation [G]
    pass
```

### Parameters and Edge Cases
*   **Number of Samples $N$:** Must be sufficient to reduce variance, especially for boundary terms which can be sparse [S3].
*   **Edge Sampling:** Strategies like edge sampling are used to maximize light path parameters for effective gradient computing and smooth out gradients, particularly for reflections and refractions where light routes can be abrupt [S1].
*   **Pitfall - Biased Loss:** Minimizing the MSE between an unbiased estimate $\tilde{I}$ and a reference $I_{ref}$ produces biased gradients because $\langle (\tilde{I} - I_{ref})^2 \rangle \neq (\langle \tilde{I} \rangle - I_{ref})^2$ [S3]. The loss must be applied to the expected value $\langle \tilde{I} \rangle$ rather than the per-sample estimate to ensure unbiased gradient descent [S3].
*   **Pitfall - Discontinuities:** Light routes involving reflections and refractions can lead to discontinuous integrals and high variance gradients [S1]. Discontinuities at visibility boundaries also require careful sampling to maintain low variance [S3].

## Subtopics

### [Inverse Rendering with Monte Carlo Path Tracing](23972-inverse-rendering-with-monte-carlo-path-tracing.md)
Estimates unknown scene parameters by minimizing the difference between rendered and observed images using gradient descent. Differs from forward rendering by applying these gradient estimators to an optimization loop. Choose when optimizing materials or geometry from images.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot B)$, where $N$ is the number of samples and $B$ is the path length [S3, S4]. Boundary sampling adds overhead proportional to the number of discontinuity edges [S3, S4].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Provides unbiased gradients, enabling higher-quality reconstructions compared to approximated methods [S4]. However, variance can be high due to discontinuities in light transport (reflections, refractions) [S1].
*   **Strengths:** Unbiased gradient estimation; handles complex light transport (BSSRDF, subsurface scattering) [S3]; compatible with standard path tracing infrastructure.
*   **Limitations:** High variance gradients occur when light routes are abrupt or inconsistent, particularly with reflections and refractions [S1]. Discontinuities at visibility boundaries also require careful sampling to maintain low variance [S3].
*   **When to use:** Inverse rendering problems requiring high-fidelity gradient information, such as geometry and material optimization from images [S4].
*   **When not to use:** Real-time rendering where gradient computation is too expensive; problems where approximate gradients are sufficient and speed is critical [G].

## Background
The method originates from the application of the Reynolds Transport Theorem to the path integral formulation of rendering [G]. Key developments include the analytical derivation of gradients for the light transport equation with respect to scene parameters [S1][S2, unofficial]. Zhang et al. [2020a, 2021] demonstrated the decomposition into interior and boundary path integrals for differentiable rendering [S4]. Loubet et al. [2020] provided derivations for scattering tomography, though with a noted error in the scattering derivative factor [S2, unofficial]. The method is widely used in inverse rendering pipelines, including neural rendering and procedural material optimization [S4].

## Sources
[S1] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
[S2] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
[S3] Reconstructing Translucent Objects using Differentiable Rendering, https://doi.org/10.1145/3528233.3530714, fetched 2026-11-03
[S4] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
