# Extended Surface Derivatives

Also called: Many-worlds derivatives, Many-worlds transport derivative, Non-local surface derivatives

## Overview
Extended Surface Derivatives is a method for optimizing surface representations by introducing non-local perturbations to a surface $\tilde{S}$, effectively exploring an extended parameter space $S$ to refine the geometry [S1]. It unifies the conventional shading and boundary derivatives into a single term within this extended domain, enabling an algorithmically simpler implementation while maintaining the ability to optimize concave regions that are otherwise inaccessible [S1]. It builds on [Relative Motion Derivative](23179-relative-motion-derivative.md) by generalizing the concept of boundary motion to hypothetical surfaces at sampled positions along light paths [S1].

## How it works
The method extends surface optimization by testing how potential surfaces could exist at sampled positions as perturbations to the actual surface $\tilde{S}$ [S1]. By optimizing these hypothetical surfaces, the method explores an extended parameter space $S$ to refine $\tilde{S}$ [S1]. The derivatives are derived from the measurement contribution function of light paths, differentiating with respect to scene parameters $\theta$ [S1].

### Inputs and Outputs
*   **Inputs**:
    *   Surface representation $\tilde{S}$ parameterized by $\theta$ [S1].
    *   Light paths $\bar{x} = (\mathbf{x}_0, \dots, \mathbf{x}_n)$ sampled from the camera to the emitter [S1].
    *   Scene parameters $\theta$ (e.g., geometry, material properties) [S1].
    *   BSDF function $f_s$, geometric term $G$ (including visibility $\mathcal{V}$), emitted radiance $L_e$, and camera importance $W_e$ [S1].
*   **Outputs**:
    *   Gradient $\frac{\partial I}{\partial \theta}$ of the image measurement $I$ with respect to $\theta$, computed via the unified extended derivative [S1].

### Data Structures
No specific complex data structures are defined in the source beyond standard path space integrals and surface representations [S1]. The method operates on light paths $\bar{x}$ and surface points $\mathbf{x}_i$ [S1].

### Steps
1.  **Sample Light Paths**: Generate $n$-segment light paths connecting the camera to the emitter [S1].
2.  **Evaluate Contribution**: For each path, compute the measurement contribution function $f(\bar{x})$ [S1]:
    $$f(\bar{x}) = W_e(\mathbf{x}_0, \mathbf{x}_1)G(\mathbf{x}_0, \mathbf{x}_1) \left[ \prod_{i=1}^{n-1} f_s(\mathbf{x}_{i-1}, \mathbf{x}_i, \mathbf{x}_{i+1})G(\mathbf{x}_i, \mathbf{x}_{i+1}) \right] L_e(\mathbf{x}_n, \mathbf{x}_{n-1})$$
    where $f_s$ is the BSDF, $G$ is the geometric term including visibility, and $L_e, W_e$ are emitted radiance and importance [S1].
3.  **Differentiate Contribution**: Differentiate $f(\bar{x})$ with respect to $\theta$ (assuming $L_e$ and camera model are detached from $\theta$) [S1]:
    $$\frac{\partial f(\bar{x})}{\partial \theta} = \sum_{k=1}^{n-1} W_i(\mathbf{x}_{k-1}, \mathbf{x}_k)G(\mathbf{x}_{k-1}, \mathbf{x}_k) \partial_{\theta} \left[ f_s(\mathbf{x}_{k-1}, \mathbf{x}_k, \mathbf{x}_{k+1})G(\mathbf{x}_k, \mathbf{x}_{k+1}) \right] L_i(\mathbf{x}_{k+1}, \mathbf{x}_k)$$
    where $L_i$ and $W_i$ are incident radiance and importance [S1].
4.  **Compute Incident Radiance and Importance**: Calculate $L_i$ and $W_i$ for segment $k$ [S1]:
    $$L_i(\mathbf{x}_{k+1}, \mathbf{x}_k) = L_e(\mathbf{x}_n, \mathbf{x}_{n-1}) \prod_{i=k+1}^{n-1} [G(\mathbf{x}_i, \mathbf{x}_{i+1}) f_s(\mathbf{x}_{i-1}, \mathbf{x}_i, \mathbf{x}_{i+1})]$$
    $$W_i(\mathbf{x}_{k-1}, \mathbf{x}_k) = W_e(\mathbf{x}_0, \mathbf{x}_1) \prod_{i=1}^{k-1} [G(\mathbf{x}_{i-1}, \mathbf{x}_i) f_s(\mathbf{x}_{i-1}, \mathbf{x}_i, \mathbf{x}_{i+1})]$$
5.  **Unify Derivatives**: The method unifies shading and boundary derivatives into a single term in the extended domain [S1]. The shading derivative component is given by the three-point form [S1]:
    $$\left[ \frac{\partial I}{\partial \theta} \right]_s = \int_{M \times M} W_i(\mathbf{x}_{k-1}, \mathbf{x}_k) G(\mathbf{x}_{k-1}, \mathbf{x}_k) \underbrace{\int_M \partial_{\theta} \left[ G(\mathbf{x}_k, \mathbf{x}_{k+1}) f_s(\mathbf{x}_{k-1}, \mathbf{x}_k, \mathbf{x}_{k+1}) \right] L_i(\mathbf{x}_{k+1}, \mathbf{x}_k) dA(\mathbf{x}_{k+1})}_{\partial_{\theta} \widehat{L}_o(\mathbf{x}_k, \mathbf{x}_{k-1})} dA(\mathbf{x}_k) dA(\mathbf{x}_{k-1})$$
    where $\partial_{\theta} \widehat{L}_o$ captures the derivative from the current interaction at $\mathbf{x}_k$ [S1].
6.  **Handle Boundary Contributions**: The boundary derivative component accounts for motion of boundary segments [S1]:
    $$\left[ \frac{\partial I}{\partial \theta} \right]_b = \int_{\mathcal{M}} \int_{\mathcal{B}(\mathbf{x}_a)} L_d(\mathbf{x}_b, \mathbf{x}_a) G(\mathbf{x}_a, \mathbf{x}_c) W_i(\mathbf{x}_a, \mathbf{x}_c) (\partial_{\theta} \mathbf{x}_c \cdot \mathbf{n}_c) dl(\mathbf{x}_c) dA(\mathbf{x}_a)$$
    where $(\mathbf{x}_a, \mathbf{x}_c)$ form a boundary segment contacting boundary point $\mathbf{x}_b$, $\mathcal{B}(\mathbf{x}_a)$ is the boundary curve on the $\mathbf{x}_c$ side surface as seen from $\mathbf{x}_a$, $L_d(\mathbf{x}_b, \mathbf{x}_a) = L_o(\mathbf{x}_b, \omega) - L_i(\mathbf{x}_b, -\omega)$ is the radiance difference, and $\mathbf{n}_c$ is the in-surface normal direction [S1].
7.  **Optimize**: Combine the boundary derivative and volume derivative to derive the total derivative integral, then use the resulting derivatives to refine $\tilde{S}$ by exploring the extended parameter space $S$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extended_surface_derivative(surface_alpha, light_paths, theta):
    """
    Computes the gradient of the image measurement with respect to surface parameters theta.
    
    Args:
        surface_alpha: Implicit surface representation function alpha(x).
        light_paths: List of light paths, each path is a list of points [x_0, ..., x_n].
        theta: Scene parameters.
        
    Returns:
        grad_theta: Gradient of the image measurement with respect to theta.
    """
    grad_theta = 0.0
    for path in light_paths:
        n = len(path) - 1
        # Precompute emitted radiance and camera importance
        L_e = path[n].emitted_radiance(path[n-1])
        W_e = path[0].importance(path[1])
        
        # Compute incident radiance L_i and importance W_i for each segment k
        L_i = [0.0] * n
        W_i = [0.0] * n
        L_i_acc = L_e
        W_i_acc = W_e
        for k in range(n - 1, 0, -1):
            L_i[k-1] = L_i_acc
            L_i_acc *= geometric_term(path[k], path[k+1]) * bsdf(path[k-1], path[k], path[k+1])
        for k in range(1, n):
            W_i[k-1] = W_i_acc
            W_i_acc *= geometric_term(path[k-1], path[k]) * bsdf(path[k-1], path[k], path[k+1])
        
        # Accumulate shading derivative contribution
        for k in range(1, n):
            d_theta_fg = derivative_wrt_theta(bsdf(path[k-1], path[k], path[k+1]) * geometric_term(path[k], path[k+1]), theta)
            grad_theta += W_i[k-1] * geometric_term(path[k-1], path[k]) * d_theta_fg * L_i[k-1]
        
        # Accumulate boundary derivative contribution
        # The source provides the integral form over M and B(x_a); we approximate via Monte Carlo sampling
        for _ in range(num_samples):
            x_a, x_c, x_b = sample_boundary_interaction()
            L_d = radiance_at(x_b, x_a) - incident_radiance_at(x_b, -x_a)
            n_c = surface_normal_at(x_c)
            d_theta_xc = derivative_wrt_theta(x_c, theta)
            grad_theta += L_d * geometric_term(x_a, x_c) * W_i_at(x_a, x_c) * dot(d_theta_xc, n_c)
    return grad_theta
```

### Parameters
*   $\theta$: Scene parameters (e.g., geometry, material properties) [S1].
*   $n$: Number of segments in the light path [S1].
*   $f_s$: BSDF function [S1].
*   $G$: Geometric term including visibility $\mathcal{V}$ [S1].
*   $L_e$: Emitted radiance [S1].
*   $W_e$: Camera importance [S1].
*   $L_i$: Incident radiance [S1].
*   $W_i$: Incident importance [S1].
*   $L_d$: Radiance difference $L_o(\mathbf{x}_b, \omega) - L_i(\mathbf{x}_b, -\omega)$ [S1].
*   $\mathbf{n}_c$: In-surface normal direction [S1].
*   $\mathcal{B}(\mathbf{x}_a)$: Boundary curve on the $\mathbf{x}_c$ side surface as seen from $\mathbf{x}_a$ [S1].
*   $M$: Surface domain [S1].
*   $\mathcal{M}$: Integration domain for the boundary derivative [S1].

### Edge Cases and Pitfalls
*   **Gradient Norm Bias**: The scaling factor in the normal velocity relation can bias the derivative by erroneously considering neighboring occupancy values [S1]. This occurs when the gradient norm $\|\nabla \alpha\|$ is infinitely large near the mean surface or drops to zero if all positions share the same occupancy value [S1].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: Not given in the sources.
*   **Scaling**: Not given in the sources.
*   **Strengths**: Reduces to conventional surface derivatives (shading and boundary) when evaluated on the actual surface $\tilde{S}$, but unifies shading and boundary derivatives into a single term in the extended domain, enabling an algorithmically simpler implementation [S1].
*   **Limitations**: Requires exploring an extended parameter space, which may increase computational cost [S1]. The exact implementation details for the integrals are not fully specified [S1].
*   **When to Use**: When optimizing surface representations in inverse rendering, especially for scenes with concave regions or complex geometry where conventional surface derivatives are insufficient [S1].

## Background
Extended Surface Derivatives was introduced by Ziyi Zhang, Nicolas Roussel, Thomas Müller, Tizian Zeltner, Merlin Nimier-David, Fabrice Rousselle, and Wenzel Jakob in 2025 in the paper "Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss" [S1]. The method builds on previous work by Zhang et al. (2020, 2023a) which established the local formulation of surface derivatives [S1]. The analysis shows that many-worlds derivatives reduce to conventional surface derivatives when evaluated on the actual surface $\tilde{S}$ [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3767318, fetched 2026-10-26
