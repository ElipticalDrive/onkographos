# Gradient Calculation for Global Illumination

Also called: Analytical Gradient Derivation for Gaussian Surfels

## Overview
This method computes the analytical gradients of a loss function $\mathcal{L}$ with respect to the underlying geometry, materials, and lighting conditions of a scene represented by 3D Gaussian surfels [S1]. It solves the problem of efficiently backpropagating through the global illumination (light transport) solver used in differentiable rendering [S1]. Unlike automatic differentiation techniques such as path replay backpropagation, this method exploits the duality between the forward pass (light propagation) and the backward pass (gradient propagation), allowing for non-recursive, accurate, and efficient analytical definitions of gradients for emissions, materials, and geometry [S1].

## How it works
The method derives gradients by differentiating the radiosity equation with respect to the scene parameters [S1]. It relies on the output of the forward pass, specifically the outgoing radiance $\mathbf{B}_i^c$ and the spherical harmonic coefficients $\mathbf{Y}(\omega_l)$, to compute gradients with respect to emissions $\mathbf{E}_i^c$, BRDF coefficients $\mathbf{f}_i^c$, and geometric properties $\beta_i$ [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Loss gradient w.r.t. outgoing radiance: $\frac{\partial \mathcal{L}}{\partial \mathbf{B}_i^c}$ for each surfel $i$, obtained from the differentiable tile-based rasterizer [S1].
    *   Scene parameters: Emissions $\mathbf{E}_i^c$, BRDF coefficients $\mathbf{f}_i^c$, geometric properties $\beta_i$ (e.g., position $\mathbf{p}_i$, scaling $\mathbf{S}_i$, rotation $\mathbf{T}_i$) [S1].
    *   Forward pass results: Outgoing radiance $\mathbf{B}_i^c$ and spherical harmonic coefficients $\mathbf{Y}(\omega_l)$ [S1].
    *   Visibility pairs: A list of kernel pairs $(a, b)$ or $(i, j)$ that are visible to each other, recorded during the forward pass [S1].
*   **Outputs:**
    *   Gradients $\frac{\partial \mathcal{L}}{\partial \mathbf{E}_i^c}$, $\frac{\partial \mathcal{L}}{\partial \mathbf{f}_i^c}$, and $\frac{\partial \mathcal{L}}{\partial \beta_i}$ for all surfels $i$ [S1].

### Data Structures
*   **Surfel Data:** Each surfel $i$ stores:
    *   $\mathbf{E}_i^c$: Emission vector.
    *   $\mathbf{f}_i^c$: BRDF coefficient vector.
    *   $\mathbf{B}_i^c$: Computed outgoing radiance vector.
    *   $\mathbf{Y}(\omega_l)$: Spherical harmonic coefficients for direction $\omega_l$.
    *   $\beta_i$: Geometric property to differentiate (scalar or vector depending on the property) [S1].
*   **Visibility Cache:** A list or adjacency structure recording pairs of surfels $(a, b)$ where $V_{ab} > 0$ [S1]. This is generated during the forward light transport pass [S1].

### Formulas and Definitions
Let $N$ be the number of surfels. Let $P_i$ denote the surface of surfel $i$ [S1]. Let $\mathbf{Y}(\omega_l)$ be the spherical harmonic basis vector for direction $\omega_l$ [S1]. Let $\overline{V}_{ji} = V_{ij}$ be the visibility from $j$ to $i$ [S1].

1.  **Gradient w.r.t. Emissions:**
    The gradient with respect to the emission of surfel $i$ is given by:
    $$
    \frac{\partial \mathcal{L}}{\partial \mathbf{E}_i^c} = \frac{\partial \mathcal{L}}{\partial \mathbf{B}_i^c} + \frac{1}{\mathbf{f}_i^c} \sum_{j=1}^N \int_{P_i} \int_{P_j} \mathbf{f}_i(\omega_l) \left( \mathbf{Y}(\omega_l)^T \left( \mathbf{f}_j^c \times \frac{\partial \mathcal{L}}{\partial \mathbf{E}_j^c} \right) \right) \overline{V}_{ji} \, d\mathbf{x}' \, d\mathbf{x}
    $$
    where $\overline{V}_{ji} = V_{ij}$ [S1].
    This equation closely resembles the forward pass equation, except that the decay term is reversed and gradients are propagated instead of emissions [S1]. The term $\frac{\partial \mathcal{L}}{\partial \mathbf{E}_j^c}$ on the right-hand side implies a dependency on other emission gradients, but the method treats this as a non-recursive analytical definition by solving the system or using the duality property [S1]. In practice, the summation iterates over all $j$, but only visible pairs contribute significantly [S1].

2.  **Gradient w.r.t. Materials (BRDF Coefficients):**
    The gradient with respect to the BRDF coefficient of surfel $i$ is:
    $$
    \frac{\partial \mathcal{L}}{\partial \mathbf{f}_i^c} = \frac{\partial \mathcal{L}}{\partial \mathbf{E}_i^c} \times \frac{(\mathbf{B}_i^c - \mathbf{E}_i^c)}{\mathbf{f}_i^c}
    $$
    This is an analytical non-recursive accurate closed-form solution, which is therefore more efficient than using standard automatic differentiation [S1].

3.  **Gradient w.r.t. Geometry from Decay Term:**
    For a geometric property $\beta_i$ (e.g., $\mathbf{p}_i, \mathbf{S}_i, \mathbf{T}_i$), the contribution from the decay term $V$ is:
    $$
    \frac{\partial \mathcal{L}}{\partial \beta_i} = \sum_{a=1}^N \sum_{b=1}^N \int_{P_b} \int_{P_a} \frac{\left( \overline{\mathbf{Y}}^T \left( \mathbf{f}_b^c \times \frac{\partial \mathcal{L}}{\partial \mathbf{E}_b^c} \right) \right) \left( \mathbf{Y}^T \mathbf{B}_a^c \right)}{s_a^u s_a^u s_b^u s_b^u} \frac{\partial (V_{ab} s_a^u s_a^u s_b^u)}{\partial \beta_i} \, d\mathbf{x}' \, d\mathbf{x}
    $$
    where $s_a^u$ and $s_b^u$ are scaling factors related to the surfel geometry [S1].
    This formula requires enumerating every pair of kernels as $a$ and $b$, which is costly [S1]. In practice, since we should solve the light transport in the forward pass, we record each pair of kernels that are visible to each other and only calculate the gradients from these pairs since the decay term is non-zero [S1].

4.  **Gradient w.r.t. Geometry from Directional Effects:**
    The contribution from directional effects is:
    $$
    \begin{aligned}
    \frac{\partial \mathcal{L}}{\partial \beta_i} = & \sum_{j=1}^N \int_{P_i} \int_{P_j} \left[ V_{ji} (\mathbf{Y}^T \mathbf{B}_j^c) \left( \mathbf{f}_i^c \times \frac{\partial \mathcal{L}}{\partial \mathbf{E}_i^c} \right) \right]^T \bar{\mathbf{Y}}'(\omega_I) \frac{\partial \omega_I}{\partial \beta_i} \, d\mathbf{x}' \, d\mathbf{x} \\
    & + \sum_{j=1}^N \int_{P_j} \int_{P_i} \left[ \bar{V}_{ji} \left( \bar{\mathbf{Y}}^T \left( \mathbf{f}_j^c \times \frac{\partial \mathcal{L}}{\partial \mathbf{E}_j^c} \right) \right) \mathbf{B}_i^c \right]^T \mathbf{Y}'(\omega_I) \frac{\partial \omega_I}{\partial \beta_i} \, d\mathbf{x}' \, d\mathbf{x}
    \end{aligned}
    $$
    where $\omega_I$ is the incident direction, and $\mathbf{Y}'(\omega_I)$ is the derivative of the spherical harmonic basis with respect to $\omega_I$ [S1].
    This formula is also analytical and non-recursive, and we only calculate the gradients from kernels that are visible to the $i$-th kernel [S1].

### Parameters
*   $N$: Number of surfels.
*   $\mathbf{f}_i^c$: BRDF coefficient. If $\mathbf{f}_i^c$ is zero, the division in the emission and material gradients is undefined. [G] Guard against division by zero by adding a small epsilon to the denominator or skipping the term if $\mathbf{f}_i^c \approx 0$.
*   $\beta_i$: Geometric property. The derivative $\frac{\partial (V_{ab} s_a^u s_a^u s_b^u)}{\partial \beta_i}$ and $\frac{\partial \omega_I}{\partial \beta_i}$ must be computed analytically based on the specific geometry parameter [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradients(surfels, visibility_pairs, loss_grad_B):
    """
    Computes gradients for emissions, materials, and geometry.
    
    Args:
        surfels: List of surfel objects, each containing:
            - id: int
            - E: emission vector
            - f: BRDF coefficient vector
            - B: outgoing radiance vector
            - Y: spherical harmonic coefficients
            - p, S, T: geometry parameters (position, scale, rotation)
        visibility_pairs: List of tuples (a, b) where surfel a is visible to surfel b.
        loss_grad_B: Dictionary mapping surfel id to gradient w.r.t. outgoing radiance.
    
    Returns:
        grads_E: Dictionary mapping surfel id to gradient w.r.t. emission.
        grads_f: Dictionary mapping surfel id to gradient w.r.t. BRDF.
        grads_geom: Dictionary mapping surfel id to gradient w.r.t. geometry.
    """
    N = len(surfels)
    surfel_map = {s.id: s for s in surfels}
    vis_set = set(visibility_pairs)
    
    # Initialize gradients
    grads_E = {s.id: [0.0] * len(s.E) for s in surfels}
    grads_f = {s.id: [0.0] * len(s.f) for s in surfels}
    grads_geom = {s.id: [0.0] * len(s.p) for s in surfels}
    
    # Step 1: Compute Gradients w.r.t. Emissions
    # Eq. 17: dL/dE_i = dL/dB_i + (1/f_i) * sum_j (integral ... * V_ji)
    for i in surfels:
        grads_E[i.id] = list(loss_grad_B[i.id])
        
        for j in surfels:
            # Check visibility: V_ji = V_ij (source says V_bar_ji = V_ij)
            if (j.id, i.id) in vis_set or (i.id, j.id) in vis_set:
                # Compute integral term: f_i(omega_l) * (Y(omega_l)^T * (f_j^c x dL/dE_j)) * V_ji
                # Cross product: f_j^c x dL/dE_j
                cross_term = [j.f[k] * grads_E[j.id][(k+1)%3] - j.f[(k+1)%3] * grads_E[j.id][(k+2)%3] for k in range(3)]
                # Dot product: Y(omega_l)^T * cross_term
                dot_term = sum(i.Y[k] * cross_term[k] for k in range(3))
                
                # Visibility factor
                V_ji = 1.0 if (j.id, i.id) in vis_set else 0.0
                
                # Scaling factor 1/f_i
                # Guard against division by zero [G]
                f_norm_sq = sum(f*f for f in i.f)
                if f_norm_sq > 1e-8:
                    inv_f = 1.0 / f_norm_sq
                    term = [dot_term * V_ji * inv_f * i.f[k] for k in range(3)]
                    grads_E[i.id] = [grads_E[i.id][k] + term[k] for k in range(3)]

    # Step 2: Compute Gradients w.r.t. Materials (BRDF)
    # Eq. 18: dL/df_i = dL/dE_i * (B_i - E_i) / f_i
    for i in surfels:
        f_norm_sq = sum(f*f for f in i.f)
        if f_norm_sq > 1e-8:
            inv_f = 1.0 / f_norm_sq
            grads_f[i.id] = [grads_E[i.id][k] * (i.B[k] - i.E[k]) * inv_f * i.f[k] for k in range(3)]
        else:
            grads_f[i.id] = [0.0, 0.0, 0.0]

    # Step 3: Compute Gradients w.r.t. Geometry
    # From Decay Term (Eq. 19) and Directional Effects (Eq. 20)
    
    # Decay Term Gradients
    # Sum over all pairs a, b
    for a in surfels:
        for b in surfels:
            if (a.id, b.id) in vis_set:
                # Compute integral term for decay
                # Numerator: (Y_bar^T * (f_b^c x dL/dE_b)) * (Y^T * B_a^c)
                cross_b = [b.f[k] * grads_E[b.id][(k+1)%3] - b.f[(k+1)%3] * grads_E[b.id][(k+2)%3] for k in range(3)]
                term1 = sum(b.Y[k] * cross_b[k] for k in range(3))
                
                term2 = sum(a.Y[k] * a.B[k] for k in range(3))
                
                # Denominator: s_a^u s_a^u s_b^u s_b^u
                # [G] Assuming s^u is related to scale/area. Exact definition not fully detailed in notes.
                denom = (a.scale ** 2) * (b.scale ** 2)
                
                if denom > 1e-8:
                    integrand = (term1 * term2) / denom
                    
                    # Derivative of (V_ab s_a^u s_a^u s_b^u) w.r.t beta_i
                    # [G] The sources do not provide the explicit analytical form for d(V_ab s_a^u s_a^u s_b^u)/d(beta_i).
                    # Implementer must derive this based on the specific geometry parameter beta_i.
                    dV_dbeta = [0.0] * len(a.p) 
                    
                    grads_geom[i.id] = [grads_geom[i.id][k] + integrand * dV_dbeta[k] for k in range(len(a.p))]

    # Directional Effects Gradients
    for i in surfels:
        for j in surfels:
            if (i.id, j.id) in vis_set:
                # First term: integral over P_i, P_j
                # [V_ji * (Y^T * B_j^c) * (f_i^c x dL/dE_i)]^T * Y_bar'(omega_I) * d(omega_I)/d(beta_i)
                cross_i = [i.f[k] * grads_E[i.id][(k+1)%3] - i.f[(k+1)%3] * grads_E[i.id][(k+2)%3] for k in range(3)]
                term1_inner = sum(i.Y[k] * cross_i[k] for k in range(3))
                term1_outer = 1.0 * sum(j.Y[k] * j.B[k] for k in range(3)) * term1_inner
                
                # Derivative of omega_I w.r.t beta_i
                # [G] The sources do not provide the explicit analytical form for d(omega_I)/d(beta_i).
                domega_dbeta = [0.0] * len(i.p)
                
                # Y_bar'(omega_I) derivative of SH basis
                # [G] The sources do not provide the explicit analytical form for Y_bar'(omega_I).
                dY_domega = [0.0] * 3
                
                grads_geom[i.id] = [grads_geom[i.id][k] + term1_outer * dY_domega[k] * domega_dbeta[k] for k in range(len(i.p))]
                
                # Second term: integral over P_j, P_i
                # [V_bar_ji * (Y_bar^T * (f_j^c x dL/dE_j)) * B_i^c]^T * Y'(omega_I) * d(omega_I)/d(beta_i)
                cross_j = [j.f[k] * grads_E[j.id][(k+1)%3] - j.f[(k+1)%3] * grads_E[j.id][(k+2)%3] for k in range(3)]
                term2_inner = sum(j.Y[k] * cross_j[k] for k in range(3))
                term2_outer = 1.0 * term2_inner * sum(i.Y[k] * i.B[k] for k in range(3))
                
                domega_dbeta_2 = [0.0] * len(i.p)
                dY_domega_2 = [0.0] * 3
                
                grads_geom[i.id] = [grads_geom[i.id][k] + term2_outer * dY_domega_2[k] * domega_dbeta_2[k] for k in range(len(i.p))]

    return grads_E, grads_f, grads_geom
```

### Edge Cases and Pitfalls
*   **Division by Zero:** The formulas for emission and material gradients involve division by $\mathbf{f}_i^c$. If $\mathbf{f}_i^c$ is zero, the gradient is undefined. [G] Add a small epsilon to the denominator or skip the term if the norm of $\mathbf{f}_i^c$ is below a threshold.
*   **Visibility Pairs:** The decay term gradient requires enumerating all pairs of kernels, which is $O(N^2)$ [S1]. In practice, only pairs that are visible to each other contribute, as the decay term is zero otherwise [S1]. The forward pass must record these visible pairs to optimize the backward pass [S1].
*   **Directional Effects:** The directional effects gradient also requires summing over visible kernels. Only kernels visible to the $i$-th kernel need to be considered [S1].
*   **Caching:** To prevent redundant computation, the solver caches necessary quantities (e.g., visibility, radiance, gradients) within the surfels during the backward pass [S1].

## Operating characteristics
*   **Time Complexity:** The naive computation of geometry gradients from the decay term is $O(N^2)$ due to the double summation over all pairs of kernels [S1]. However, by caching visibility pairs from the forward pass, the complexity is reduced to $O(E)$, where $E$ is the number of visible pairs [G]. The emission and material gradients are $O(N)$ and $O(N)$ respectively, assuming the visibility summation is optimized [S1].
*   **Memory Complexity:** $O(N)$ to store surfel parameters and gradients, plus $O(E)$ to store visibility pairs [S1].
*   **Strengths:**
    *   **Analytical and Non-recursive:** Provides accurate and efficient gradients without relying on automatic differentiation or path replay backpropagation [S1].
    *   **Duality:** Exploits the duality between forward and backward passes, allowing for efficient implementation [S1].
    *   **Efficiency:** More efficient than standard auto-differentiation methods, as shown in ablation studies [S1].
*   **Limitations:**
    *   **Complexity of Derivation:** The analytical derivatives for geometry (especially directional effects) are complex and require careful implementation [S1].
    *   **Visibility Dependency:** Requires recording visibility pairs during the forward pass, adding overhead to the forward pass [S1].

## Background
This method was introduced in the paper "Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction" [S1]. It addresses the limitations of automatic differentiation in global illumination rendering by providing an explicit gradient derivation [S1]. The method is based on the radiosity framework and leverages the duality between light transport and gradient propagation, a concept also observed in path tracing by Nimier-David et al. [2020] [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
