# Boundary Path Integral Formulation

Also called: Reparameterized Boundary Path Integral, Interior-to-Boundary Reparameterization, Volume Boundary Path Integral Formulation, Boundary Path Integral Formulation for Differentiable Rendering

## Overview
The Boundary Path Integral Formulation is a method for estimating the derivatives of the path integral formulation in differentiable volume rendering with respect to object shape parameters [S1, unofficial][S2][S3, unofficial]. It solves the problem of computing gradients for translucent objects by converting interior volume integrals into boundary area integrals using the divergence theorem [S2]. This approach sets itself apart from its siblings, such as [Material-Form Differential Path Integral](8831-material-form-differential-path-integral.md), [Parameter-space ReSTIR](8853-parameter-space-restir.md), [Monte Carlo Estimation of Differentiable Path Integrals](10814-monte-carlo-estimation-of-differentiable-path-integrals.md), and [Differentiable Transient Rendering with Implicit Geometry](14640-differentiable-transient-rendering-with-implicit-geometry.md), by eliminating the need to evaluate the deformation mapping inside the volume, thereby avoiding expensive tetrahedralizations [S2]. Unlike methods that handle visibility discontinuities explicitly, this formulation assumes no refractive/reflective boundaries or $\theta$-dependent shadows, focusing instead on the shape derivative of translucent media [S2][S3, unofficial].

## How it works
The method differentiates the reparameterized path integral by separating the result into an interior term and a boundary term [S1, unofficial][S3, unofficial]. The interior term accounts for changes in the integrand due to parameter-dependent transmittance and Jacobian scaling, while the boundary term arises from the movement of the volume boundary [S2][S3, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $\theta$: A scalar scene parameter controlling the shape of translucent objects ($\theta \in \mathbb{R}$) [S2].
    *   $M(\theta)$: The scene geometry (surfaces) dependent on $\theta$ [S3, unofficial].
    *   $V(\theta)$: The volume of the translucent object dependent on $\theta$ [S2].
    *   $f(\vec{x})$: The measurement contribution function for an ordinary light path $\vec{x}$ [S4, unofficial].
*   **Outputs:**
    *   $\frac{dI}{d\theta}$: The gradient of the rendered intensity with respect to $\theta$ [S3, unofficial].

### Data Structures and Layout
*   **Reference Configuration:** A static reference volume $\mathcal{B}_V$ and reference surface $\mathcal{B}_M$ [S2]. In practice, when estimating the gradient at $\theta = \theta_0$, the reference configuration is set to the current geometry $M(\theta_0)$ [S3, unofficial]. At $\theta=0$, the mapping $\mathbf{X}(\cdot, 0)$ is the identity map and the Jacobian determinant $J(\mathbf{p}, 0) = 1$ [S2].
*   **Mapping:** A differentiable one-to-one mapping $\mathbf{X}(\mathbf{p}, \theta): \mathcal{B} \to M(\theta)$ maps a point $\mathbf{p}$ in the reference configuration to the scene geometry [S3, unofficial].
*   **Velocity:** The velocity vector field $\mathbf{v}(\mathbf{p})$ is defined as the derivative of the mapping with respect to $\theta$ at $\theta=0$:
    $$ \mathbf{v}(\mathbf{p}) := d_{\theta} \mathbf{X}(\mathbf{p}, \theta) \big|_{\theta=0} $$
    [S2]
*   **Normal Velocity:** The scalar field $v_{\perp}(\mathbf{p})$ is the component of $\mathbf{v}(\mathbf{p})$ perpendicular to the boundary $\partial \mathcal{B}_V$ [S2].
*   **Material Path Space:** $\hat{\Omega} = \cup_{N \ge 1} \mathcal{B}^{N+1}$, where paths $\vec{p} = (p_0, \dots, p_N)$ reside in the reference configuration [S3, unofficial].
*   **Volume Boundary Path Space:** $\partial \hat{\Omega}$, the space of paths containing exactly one volume boundary vertex $p_K$ residing on $\partial \mathcal{B}_V$ for some $0 < K < N$ [S2].

### Steps
1.  **Reparameterize the Integral:** Map the ordinary light path $\vec{x} = (x_0, \dots, x_N)$ to a material path $\vec{p} = (p_0, \dots, p_N)$ using $x_n = \mathbf{X}(p_n, \theta)$ [S3, unofficial]. The forward intensity is:
    $$ I = \int_{\hat{\Omega}} \hat{f}(\vec{p}) \, d\mu(\vec{p}) $$
    where $\hat{f}$ includes the measurement contribution and the Jacobian determinant product $\prod_{n=0}^N J(\mathbf{p}_n, \theta)$ [S3, unofficial].
2.  **Differentiate:** Apply the derivative with respect to $\theta$ to the reparameterized integral. This yields two components [S3, unofficial]:
    $$ \frac{dI}{d\theta} = \int_{\hat{\Omega}} \frac{d\hat{f}(\vec{p})}{d\theta} d\mu(\vec{p}) + \int_{\partial\hat{\Omega}} \hat{f}^B \hat{f}^S \hat{f}^D d\mu $$
    The first term is the **interior term**, and the second is the **boundary term** [S3, unofficial].
3.  **Expand Interior Term:** The derivative of the interior integrand $\hat{f}$ involves the chain rule for the measurement contribution $h$ and the product rule for the Jacobian $J$ [S2]:
    $$ d_{\theta} \left( h(\bar{\mathbf{x}}) \prod_{n=0}^N J(\mathbf{p}_n, \theta) \right) = \sum_{n=0}^N \left( (\nabla_n h)(\bar{\mathbf{p}}) \cdot \mathbf{v}(\mathbf{p}_n) + h(\bar{\mathbf{p}}) \partial_{\theta} J(\mathbf{p}_n, \theta) \right) $$
    [S2]
4.  **Convert Interior to Boundary (Divergence Theorem):** For translucent objects with no refractive/reflective boundaries (Assumption S.1), the interior integral over the volume $\mathcal{B}_V$ can be converted to a boundary integral over $\partial \mathcal{B}_V$ using the divergence theorem [S2]:
    $$ \int_{\mathcal{B}_V} \left( (\nabla h)(\bar{\mathbf{p}}) \cdot \mathbf{v}(\mathbf{p}_n) + h(\bar{\mathbf{p}}) \partial_\theta J(\mathbf{p}_n, \theta) \right) d\mathbf{V}(\mathbf{p}_n) = \int_{\partial\mathcal{B}_V} h(\bar{\mathbf{p}}) v_\perp(\mathbf{p}_n) d\mathbf{A}(\mathbf{p}_n) $$
    [S2]
5.  **Aggregate Boundary Terms:** The total derivative is expressed as the sum of the remaining interior term (if $h$ depends directly on $\theta$) and the unified boundary path integral [S2][S3, unofficial]:
    $$ \int_{\hat{\Omega}} d_{\theta} \hat{f}(\vec{p}) d\mu(\vec{p}) = \int_{\hat{\Omega}} \text{interior } f(\vec{p}) d\mu(\vec{p}) + \int_{\partial \hat{\Omega}} f(\vec{p}) v_{\perp}(\mathbf{p}_K) d\dot{\mu}(\vec{p}) $$
    [S2]
    Here, $\partial \hat{\Omega}$ is the volume boundary path space, and $d\dot{\mu}$ is the measure defined below [S2].

### Formulas
*   **Boundary Measure:** The differential measure for the boundary path integral is [S2]:
    $$ d\dot{\mu}(\vec{p}) = dA(\mathbf{p}_K) \prod_{n \neq K} \begin{cases} dV(\mathbf{p}_n), & (\mathbf{p}_n \in \mathcal{B}_V) \\ dA(\mathbf{p}_n), & (\mathbf{p}_n \in \mathcal{B}_M) \end{cases} $$
    where $\mathcal{B}_V$ is the volume boundary and $\mathcal{B}_M$ is the surface boundary [S2].
*   **Decomposed Boundary Integral:** The boundary term can be decomposed by the index $K$ of the boundary vertex:
    $$ i = \sum_{K=0}^N \int_{\partial \hat{\Omega}_{N,K}} h(\vec{p}) v_{\perp}(\mathbf{p}_K) d\mu_{N,K}(\vec{p}) $$
    where $\partial\hat{\Omega}_{N,K} := \mathcal{B}_V^K \times \partial\mathcal{B}_V \times \mathcal{B}_V^{N-K}$ and $d\dot{\mu}_{N,K}(\vec{p}) := dA(\mathbf{p}_K) \prod_{n \neq K} dV(\mathbf{p}_n)$ [S2].
*   **Measurement Contribution:** The path weight is $f(\bar{x}) := \left[ \prod_{n=0}^N f_v(\bar{x}, n) \right] \left[ \prod_{n=1}^N G(x_{n-1} \leftrightarrow x_n) \right]$, where $f_v$ is the vertex term and $G$ is the geometric term [S4, unofficial].

### Parameters
*   $\theta$: Shape parameter. Derivatives are evaluated at $\theta = 0$ [S2].
*   $K$: Index of the volume boundary vertex in the path. Must satisfy $0 < K < N$ [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_gradient(material_paths, boundary_paths):
    """Estimates dI/dtheta by sampling interior and boundary paths."""
    interior_gradient = 0.0
    boundary_gradient = 0.0

    # 1. Sample interior paths from material path space \hat{\Omega}
    for path in material_paths:
        h = compute_measurement_contribution(path)
        grad_h = compute_gradient_of_measurement(path)
        velocities = compute_velocity_field(path.vertices)
        j_derivs = compute_jacobian_derivative_per_vertex(path)
        pdf = compute_path_pdf(path)

        # Apply chain rule expansion: sum_n ( (grad_n h) . v(p_n) + h * dJ/dtheta_n )
        weight = 0.0
        for n in range(len(path.vertices)):
            v_n = velocities[n]
            grad_h_n = grad_h[n]
            j_deriv_n = j_derivs[n]
            weight += dot(grad_h_n, v_n) + h * j_deriv_n

        interior_gradient += weight / pdf

    # 2. Sample boundary paths from volume boundary path space \partial \hat{\Omega}
    for path in boundary_paths:
        K = find_boundary_vertex_index(path.vertices)
        p_K = path.vertices[K]
        f_p = compute_measurement_contribution(path)
        v_K = compute_velocity_field([p_K])[0]
        normal_K = compute_boundary_normal(p_K)
        v_perp = dot(v_K, normal_K)
        pdf = compute_path_pdf(path)
        boundary_gradient += (f_p * v_perp) / pdf

    return interior_gradient + boundary_gradient

def compute_measurement_contribution(path):
    weight = 1.0
    for n in range(len(path.vertices)):
        weight *= path.vertex_terms[n]
    for n in range(1, len(path.vertices)):
        weight *= path.geometric_terms[n]
    return weight

def compute_gradient_of_measurement(path):
    # Returns list of gradient vectors for each vertex position
    return [compute_measurement_gradient(path, n) for n in range(len(path.vertices))]

def compute_jacobian_derivative_per_vertex(path):
    # Returns list of scalar derivatives dJ/dtheta for each vertex
    # Sources assume J(p_n, 0)=1, so product rule simplifies to sum of individual derivatives
    return [compute_jacobian_derivative(path, n) for n in range(len(path.vertices))]

def compute_velocity_field(vertices):
    # Velocity is the derivative of the deformation mapping X(p, theta) w.r.t theta at theta=0
    return [compute_velocity(p) for p in vertices]

def compute_velocity(p):
    # Not given in the sources. Typically computed analytically from the shape parameterization.
    pass

def compute_boundary_normal(p):
    # Not given in the sources. Computed from the reference geometry mesh normals.
    pass

def find_boundary_vertex_index(vertices):
    for i, p in enumerate(vertices):
        if is_point_on_boundary(p):
            return i
    return -1

def is_point_on_boundary(p):
    # Not given in the sources. Checks if p lies on \partial \mathcal{B}_V.
    pass

def compute_path_pdf(path):
    # Not given in the sources. Standard Monte Carlo path probability density.
    pass

def compute_measurement_gradient(path, n):
    # Not given in the sources. Partial derivative of h w.r.t vertex n position.
    pass

def compute_jacobian_derivative(path, n):
    # Not given in the sources. Partial derivative of J(p_n, theta) w.r.t theta.
    pass
```

### Edge Cases and Pitfalls
*   **Visibility Discontinuities:** The derivation assumes no refractive/reflective boundaries or $\theta$-dependent shadows (Assumption S.1) [S2]. If violated, the velocity of visibility boundaries is nontrivial to compute without tetrahedralization [S2].
*   **Multiple Boundary Vertices:** Paths with two or more vertices constrained on the boundary have zero measure and make no contribution to the first-order derivatives [S2].
*   **Performance:** Computation of gradients for a single rendered image takes between a few seconds to tens of seconds, making it impractical for training neural networks [S1, unofficial].
*   **Tetrahedralization Avoidance:** Unlike previous methods (e.g., Zhang et al. [ZYZ21]), this method avoids tetrahedralizations and point-in-tetrahedron lookups by moving terms to the boundary [S2].

## Subtopics

### Unidirectional Estimator
A Monte Carlo estimator for the boundary path integral using unidirectional path tracing [S2]. It is straightforward to implement but may exhibit high variance in complex lighting scenarios [G]. Choose when scene complexity is low and implementation simplicity is prioritized [G].

### Bidirectional Estimator
A Monte Carlo estimator for the boundary path integral using bidirectional path tracing [S2]. It handles complex lighting and indirect illumination more effectively than unidirectional variants [G]. Choose when indirect lighting dominates or when unidirectional sampling yields insufficient coverage [G].

### MIS Variant
Applies Multiple Importance Sampling to combine unidirectional and bidirectional estimators for the boundary path integral, reducing variance across different scene configurations [S2]. Choose when lighting conditions vary significantly or when robustness across diverse geometries is required [G].

## Operating characteristics
*   **Time Complexity:** The method is unbiased but computationally expensive, requiring seconds to tens of seconds per image [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Scaling:** Avoids interior mapping evaluations, improving performance for multi-bounce lighting compared to tetrahedralization-based methods, though dense meshes still pose sampling challenges [S2][S4, unofficial].
*   **Strengths:** Unbiased, eliminates explicit silhouette edge finding, and avoids expensive tetrahedralizations for translucent objects [S1, unofficial][S2].
*   **Limitations:** Assumes no refractive/reflective boundaries or $\theta$-dependent shadows, and is too slow for neural network training [S1, unofficial][S2].
*   **When to Use:** Differentiable volume rendering of translucent objects with respect to shape parameters where high accuracy is prioritized over speed [S2].
*   **When Not to Use:** Scenes with complex visibility discontinuities dependent on $\theta$, or applications requiring real-time gradient computation [S1, unofficial][S2].

## Background
The Boundary Path Integral Formulation was introduced by Zhang et al. in the context of Path-Space Differentiable Rendering (PSDR) [S2][S3, unofficial]. It extends the PSDR framework to participating media by reparameterizing interior differential path integrals as boundary path integrals [S2]. The method was validated against finite-difference gradients and compared with other differentiable rendering techniques like Nimier-David et al.'s approach [S2]. It is part of the broader effort to differentiate the path integral formulation directly, rather than the rendering equation [S1, unofficial][S4, unofficial].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] PDF Efficient Path-Space Differentiable Volume Rendering With Respect To Shapes, https://www.shuangz.com/projects/psdr-vol2-egsr23/psdr-vol2-egsr23.pdf, fetched 2026-10-27
[S3] Variance-aware Differentiable Rendering, https://core.ac.uk/works/337282320, fetched 2026-11-02 (unofficial)
[S4] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
