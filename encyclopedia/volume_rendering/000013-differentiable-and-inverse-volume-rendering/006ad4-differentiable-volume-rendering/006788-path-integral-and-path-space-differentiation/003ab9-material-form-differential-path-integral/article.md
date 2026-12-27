# Material-Form Differential Path Integral

Also called: Differentiable Path Integral with BSSRDF, Differential path integral, Material Space Differentiation, Reynolds Transport Theorem for Path Integrals, Spatial-form Differential Path Integral, Spatial-form path integral derivative

## Overview
The Material-Form Differential Path Integral is a method for computing the gradient of a radiometric measurement with respect to scene parameters by transforming the integration domain from a deforming spatial domain to a fixed reference domain, known as material space [S1][S3, unofficial]. It sets itself apart from spatial-form approaches by eliminating the need to sample boundaries that are independent of the parameter $\pi$, thereby reducing the number of discontinuity types that require explicit boundary integral handling [S3, unofficial]. It builds on [Path Integral and Path-Space Differentiation](19894-path-integral-and-path-space-differentiation.md) [G].

## How it works
The method computes the derivative of the path integral $I$ with respect to a scene parameter $\pi$ by applying the Reynolds Transport Theorem to integrals on deforming domains, adapted to path integrals in differentiable rendering [S1][S3, unofficial].

**Inputs and Outputs:**
*   **Input:** Scene parameter $\pi$; a global parameterization (motion) $X(\cdot, \pi)$ mapping material points to spatial points; the material path space $\hat{\Omega}$; the material boundary path space $\partial \hat{\Omega}$ [S3, unofficial].
*   **Output:** The scalar gradient $\frac{dI}{d\pi}$.

**Data Structures:**
*   **Material Path $\bar{\mathbf{p}}$:** A sequence of vertices $\mathbf{p}_0, \dots, \mathbf{p}_n$ in the fixed material domain [S1][S3, unofficial].
*   **Jacobian Determinant $J(\mathbf{p}, \pi)$:** A scalar field representing the ratio of area measures between spatial and material domains: $J(\mathbf{p}, \pi) = \| dA(\mathbf{x}) / dA(\mathbf{p}) \|$, where $\mathbf{x} = X(\mathbf{p}, \pi)$ [S2].
*   **Visibility Boundary $\Delta B_K(\pi)$:** The set of discontinuity curves in material space for vertex $\mathbf{p}_K$, given fixed $\mathbf{p}_{K-2}$ and $\mathbf{p}_{K-1}$ [S3, unofficial].

**Formulas:**
The derivative is decomposed into an interior term and a boundary term [S2][S3, unofficial]:

$$
\frac{dI}{d\pi} = \int_{\hat{\Omega}} \frac{\partial \hat{f}(\bar{\mathbf{p}})}{\partial \pi} d\mu(\bar{\mathbf{p}}) + \int_{\partial\hat{\Omega}} \hat{f}(\bar{\mathbf{p}}) V_{\partial}(\mathbf{p}_K) d\mu_{\partial}
$$

Where:
*   $\hat{f}(\bar{\mathbf{p}})$ is the material-form path contribution [S1]. For a path with subsurface segments, it is defined as [S1]:
    $$
    \hat{f}(p) = \hat{W}_e(p_0, p_1)C(p)G(p)\hat{L}_e(p_n, p_{n-1})
    $$
    where $C(p) = \prod \hat{\rho}$ and $G(p) = \prod \hat{G}$ are products of scattering and geometry terms in material space [S1]. The material scattering coefficient and geometry term relate to their spatial counterparts via the Jacobian [S1]:
    $$
    \hat{\rho}(p_{i-1}, p_i, p_{i+1}) = \rho(y_{i-1}, y_i, y_{i+1})J(p_i)
    $$
    $$
    \hat{G}(p_i, p_{i+1}) = G(y_i, y_{i+1})
    $$
*   $\partial \hat{\Omega}$ is the material boundary path space, containing paths with exactly one vertex $\mathbf{p}_K$ constrained to a set of visibility boundaries $\Delta B(\mathbf{p}_{K-1})$ [S2].
*   $V_{\partial}(\mathbf{p}_K)$ is the velocity of the visibility boundary with respect to $\pi$ [S2]:
    $$
    V_{\partial}(\mathbf{p}_K) = \mathbf{n}_{\partial}(\mathbf{p}_K) \cdot \frac{d\mathbf{p}_K}{d\pi}
    $$
    Here, $\mathbf{n}_{\partial}(\mathbf{p}_K)$ is the unit normal of the visibility boundary, perpendicular to both the surface normal and the tangent of the curve, pointing toward the occluded side [S2].

**Numbered Steps:**
1.  **Define Material Space:** Establish a fixed reference domain $\hat{M}$ and a deformation map $\chi$ (or motion $X$) such that spatial points $\mathbf{x}$ are given by $\mathbf{x} = X(\mathbf{p}, \pi)$ for material points $\mathbf{p} \in \hat{M}$ [S1][S3, unofficial].
2.  **Compute Jacobian:** Calculate the Jacobian determinant $J(\mathbf{p}, \pi) = \| dA(X(\mathbf{p}, \pi)) / dA(\mathbf{p}) \|$ for all relevant vertices [S2].
3.  **Evaluate Interior Integral:** Sample paths $\bar{\mathbf{p}}$ from the fixed material path space $\hat{\Omega}$ [S3, unofficial]. For each path, compute the scene derivative $\frac{\partial \hat{f}}{\partial \pi}$ using the global parameterization of $M(\pi)$ induced by the motion $X$ [S3, unofficial].
4.  **Identify Boundary Discontinuities:** Determine the discontinuity curves $\Delta B_K(\pi)$ in material space [S3, unofficial]. These correspond to visibility discontinuities (e.g., silhouette edges) where the mutual visibility between $\mathbf{p}_{K-1}$ and $\mathbf{p}_K$ changes [S2][S3, unofficial].
5.  **Evaluate Boundary Integral:** Sample boundary paths $\bar{\mathbf{p}} \in \partial \hat{\Omega}$ [S3, unofficial]. For each path, compute the material contribution $\hat{f}(\bar{\mathbf{p}})$ and the boundary velocity $V_{\partial}(\mathbf{p}_K)$ [S2].
6.  **Sum Terms:** Add the Monte Carlo estimates of the interior and boundary integrals to obtain $\frac{dI}{d\pi}$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_material_form_gradient(scene_param_pi, motion_X, material_path_sampler, boundary_sampler):
    """
    Computes dI/dpi using the material-form differential path integral.
    
    Args:
        scene_param_pi: The scene parameter pi.
        motion_X: Function X(p, pi) mapping material point p to spatial point x.
        material_path_sampler: Sampler for paths in fixed material space Omega_hat.
        boundary_sampler: Sampler for boundary paths in material space partial_Omega_hat.
        
    Returns:
        gradient_estimate: Scalar estimate of dI/dpi.
    """
    interior_sum = 0.0
    boundary_sum = 0.0
    
    # 1. Sample interior paths from fixed material path space \hat{\Omega}
    for _ in range(material_path_sampler.num_samples):
        p_bar = material_path_sampler.sample()
        pdf = material_path_sampler.pdf(p_bar)
        if pdf <= 0:
            continue
            
        # Compute Jacobian determinants for all vertices
        J_vals = []
        for p in p_bar:
            # J(p, pi) = || dA(X(p, pi)) / dA(p) ||
            # [G] Standard computation of surface area Jacobian determinant from parameterization X.
            J_val = compute_jacobian_determinant(motion_X, p, scene_param_pi)
            J_vals.append(J_val)
            
        # Compute material contribution \hat{f}(\bar{p})
        # \hat{f} = \hat{W}_e * C(p) * G(p) * \hat{L}_e
        # C(p) = \prod \hat{\rho}, G(p) = \prod \hat{G}
        # \hat{\rho}(p_{i-1}, p_i, p_{i+1}) = \rho_spatial(...) * J(p_i)
        # \hat{G}(p_i, p_i+1) = G_spatial(...)
        x_bar = [motion_X(p, scene_param_pi) for p in p_bar]
        # [G] Standard evaluation of BSSRDF/BRDF terms and geometry factors using spatial points x_bar.
        f_hat = evaluate_material_contribution(p_bar, J_vals, x_bar)
        
        # Compute derivative of \hat{f} w.r.t \pi
        # The scene derivative \dot{\hat{f}} is obtained using the global parameterization of M(\pi) induced by the motion X [S3, unofficial].
        # [G] Chain rule application: derivative of spatial terms w.r.t pi plus derivative of Jacobian products.
        df_hat_dpi = evaluate_scene_derivative(p_bar, J_vals, x_bar, scene_param_pi)
        
        interior_sum += df_hat_dpi / pdf

    # 2. Sample boundary paths from \partial \hat{\Omega}
    for _ in range(boundary_sampler.num_samples):
        p_bar = boundary_sampler.sample()
        pdf = boundary_sampler.pdf(p_bar)
        if pdf <= 0:
            continue
            
        # Identify boundary vertex K (exactly one vertex on \Delta B_K)
        K = boundary_sampler.get_boundary_vertex_index(p_bar)
        if K < 0 or K >= len(p_bar):
            continue
        p_K = p_bar[K]
        p_K_minus_1 = p_bar[K-1]
        
        # Compute Jacobian at K
        # [G] Standard computation of surface area Jacobian determinant.
        J_K = compute_jacobian_determinant(motion_X, p_K, scene_param_pi)
        
        # Compute material contribution \hat{f}(\bar{p})
        x_bar = [motion_X(p, scene_param_pi) for p in p_bar]
        # [G] Standard evaluation of BSSRDF/BRDF terms and geometry factors.
        f_hat = evaluate_material_contribution(p_bar, [1.0]*len(p_bar), x_bar)
        
        # Compute boundary velocity V_{\partial}(p_K)
        # V_{\partial}(p_K) = n_{\partial}(p_K) \cdot (d p_K / d \pi)
        # n_{\partial} is perpendicular to surface normal and curve tangent, pointing to occluded side [S2].
        # [G] Standard cross-product computation of boundary normal from surface geometry.
        n_partial = compute_boundary_normal(p_K, p_K_minus_1, x_bar)
        # [G] Standard differentiation of the parameterization or boundary curve w.r.t pi.
        dp_K_dpi = compute_boundary_velocity(p_K, scene_param_pi)
        V_partial = dot(n_partial, dp_K_dpi)
        
        boundary_sum += f_hat * V_partial / pdf

    return interior_sum + boundary_sum

def compute_jacobian_determinant(motion_X, p, pi):
    # [G] Standard computation of surface area Jacobian determinant from parameterization X.
    return 1.0 # [G] Replace with standard Jacobian determinant computation.

def evaluate_material_contribution(p_bar, J_vals, x_bar):
    # [G] Standard evaluation of BSSRDF/BRDF terms and geometry factors using spatial points x_bar.
    return 1.0 # [G] Replace with standard radiometric evaluation.

def evaluate_scene_derivative(p_bar, J_vals, x_bar, pi):
    # [G] Chain rule application: derivative of spatial terms w.r.t pi plus derivative of Jacobian products.
    return 0.0 # [G] Replace with standard derivative evaluation.

def compute_boundary_normal(p_K, p_K_minus_1, x_bar):
    # [G] Standard cross-product computation of boundary normal from surface geometry.
    return [0, 0, 1] # [G] Replace with standard normal computation.

def compute_boundary_velocity(p_K, pi):
    # [G] Standard differentiation of the parameterization or boundary curve w.r.t pi.
    return [0, 0, 0] # [G] Replace with standard velocity computation.

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))
```

**Parameters:**
*   $\pi$: The scene parameter (e.g., mesh vertex positions, material properties) [S3, unofficial].
*   $X(\cdot, \pi)$: The global parameterization induced by motion $X$ [S3, unofficial].
*   $\mathbf{n}_{\partial}(\mathbf{p}_K)$: Unit normal of the visibility boundary, assumed to point toward the occluded side [S2].

**Edge Cases and Pitfalls:**
*   **Implicit Surfaces:** Obtaining a global parameterization $X$ for implicit surfaces may be difficult, requiring a resort to the spatial form [S3, unofficial].
*   **Reciprocity:** The boundary term is not reciprocal due to the unidirectional definition of $\partial M^n(\pi)$ [S3, unofficial].
*   **Discontinuity Independence:** If discontinuity curves $\Delta B[J]$ are independent of $\pi$, the formulation still holds, but the boundary velocity term may vanish for those specific discontinuities [S3, unofficial].
*   **Jacobian Derivatives:** Even when using a local parameterization where $J=1$, the scene derivatives $\dot{J}$ generally remain nonzero [S3, unofficial].

## Subtopics

### [Material-form reparameterization](8849-material-form-reparameterization.md)
Material-form reparameterization is a technique for differentiating the path integral with respect to scene parameters by mapping evolving geometry to a fixed reference domain, thereby avoiding the direct differentiation of path space boundaries. It sets itself apart from standard path integral differentiation by converting light paths into material paths via a differentiable mapping, allowing the derivative to be computed as an integral over a static material path space plus a boundary term. This method builds on [Material-Form Differential Path Integral](8831-material-form-differential-path-integral.md) [G].

### Local Parameterization via Reference Map
A technique to define a local motion $\hat{X}$ at a fixed parameter $\pi_0$ such that the Jacobian determinant $J$ becomes one, simplifying estimation [S3, unofficial]. The local motion is defined as $\hat{X}(\cdot, \pi) = X(\cdot, \pi) \circ P(\cdot, \pi_0)$, where $P$ is the reference map of motion $X$, and $\hat{X}(\hat{\mathbf{p}}, \pi) = X(P(\hat{\mathbf{p}}, \pi_0), \pi)$ [S3, unofficial]. When using $\hat{X}$, Jacobian determinants $J$ become one, allowing efficient estimation using previously developed path sampling methods [S3, unofficial]. However, scene derivatives $\dot{J}$ generally remain nonzero even when $J=1$ [S3, unofficial]. Setting the reference $\hat{B}$ to $[0,1)^2$ makes the path space equivalent to the primary sample space in MCMC [S3, unofficial].

### Discontinuity Handling in Material Form
Analysis of discontinuity sources in the material-form differential path integral, noting that many jump discontinuities of $g$ with respect to $\mathbf{p}_{n+1}$ do not move with $\pi$, causing normal velocity to vanish [S3, unofficial]. For polygonal meshes, face edges in the reference $B$ are $\pi$-independent and do not need to be included in $\Delta B[\hat{f}]$ [S3, unofficial]. The Jacobian determinant $J$ is constant within faces but discontinuous across boundaries; however, face boundaries are $\pi$-independent and excluded from discontinuity curves [S3, unofficial]. Only visibility-related discontinuities (silhouette edges) need to be handled with boundary integrals in the material form for polygonal meshes [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples required for the interior and boundary integrals. The material form may reduce variance by eliminating $\pi$-independent boundary terms [S3, unofficial].
*   **Memory Complexity:** Requires storing the material path space and the parameterization $X$ [S1][S3, unofficial].
*   **Strengths:** Simplifies the boundary term by excluding $\pi$-independent discontinuities (e.g., face edges in polygonal meshes) [S3, unofficial]. Allows the use of fixed-domain integration techniques [S1].
*   **Limitations:** Requires a global parameterization $X$, which may be difficult to obtain for implicit surfaces [S3, unofficial]. The boundary term is not reciprocal [S3, unofficial].
*   **When to use:** When the scene geometry can be easily parameterized and the number of $\pi$-dependent discontinuities is small compared to the total number of discontinuities [S3, unofficial].
*   **When not to use:** When a global parameterization is difficult or impossible to define (e.g., complex implicit surfaces) [S3, unofficial].

## Background
The method originates from the application of the Reynolds Transport Theorem to integrals on deforming domains, adapted to path integrals in differentiable rendering [S1][S3, unofficial]. It was introduced to handle subsurface scattering and translucent objects by formulating the problem as a surface integral in material space [S1]. The material-form differential path integral was further developed for implicit surfaces, addressing the challenges of parameterization and boundary handling [S2][S3, unofficial]. It is used in differentiable rendering for reconstructing translucent objects and rendering implicit surfaces [S1, S2].

## Sources
[S1] Reconstructing Translucent Objects using Differentiable Rendering, https://doi.org/10.1145/3528233.3530714, fetched 2026-11-03
[S2] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S3] Path-Space Differentiable Rendering, https://core.ac.uk/download/541724175.pdf, fetched 2026-10-29 (unofficial)
