# Warped-Area Sampling

Also called: Bangaru et al. method, Unbiased Reparameterization for Differentiable Rendering, WAS, Warp Field Method, Warped-area reparameterization

## Overview
Warped-Area Sampling (WAS) is an unbiased reparameterization method for physics-based differentiable rendering that estimates the derivative of the rendering integral by computing a 'warp field' representing the movement of geometric discontinuities, avoiding bias from Monte Carlo approximations [S1][S2, unofficial]. It sets itself apart from its siblings, such as Spherical Rotation Reparameterization, by using the divergence theorem to convert boundary integrals into interior integrals via a continuous warp field, thereby eliminating the bias inherent in approximating boundary motion with single auxiliary rays [S2, unofficial].

## How it works
WAS reparameterizes the rendering integral to remove the dependency of integration domain boundaries on scene parameters $\pi$. This is achieved by constructing a continuous warp field $\mathbf{V}$ that describes the velocity of geometric discontinuities (silhouettes/occlusion boundaries) and applying the divergence theorem to transform boundary integrals into volume (or area) integrals [S2, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene parameters $\pi$ (e.g., camera pose, object transforms), primal ray direction $\omega$, scene geometry [G].
*   **Outputs:** Unbiased estimator for $\frac{\partial I(\pi)}{\partial \pi}$, where $I(\pi)$ is the rendered image intensity [G].

### Data Structures
*   **Warp Field $\mathbf{V}$:** A vector field defined on the spherical domain $S^2$ (or path space $\hat{\Omega}$). It must be continuous everywhere and converge to the boundary velocity $\mathbf{v}_{\partial}$ as $\omega$ approaches the discontinuity boundary $\Delta S^2$ [S2, unofficial].
*   **Direct Warp Field $\mathbf{V}^{(direct)}$:** An intermediate, discontinuous field obtained by differentiating ray intersections directly [S1].
*   **Weight Function $w(\omega, \omega')$:** A convolution kernel used to smooth $\mathbf{V}^{(direct)}$ into $\mathbf{V}^{(filtered)}$ [S1].

### Numbered Steps

1.  **Construct Discontinuous Warp Field $\mathbf{V}_{dis}$:**
    *   Cast auxiliary rays around the primal sampled ray direction $\omega_p$ [S2, unofficial].
    *   For each auxiliary ray, determine if it intersects an object dependent on $\pi$ [S2, unofficial].
    *   If an intersection occurs, compute the velocity $\mathbf{v}_p := \frac{\partial \omega_p}{\partial \pi}$ by differentiating the ray intersection process [S2, unofficial].
    *   *Note:* Direct automatic differentiation of ray tracing produces $\mathbf{V}^{(direct)}$ which is invalid for silhouette edges because it reflects the velocity of the occluded object rather than the occluder [S1]. The convolution step corrects this by matching the warp field to the occluder's boundary motion [S1][S2, unofficial].

2.  **Filter Warp Field:**
    *   Convolve $\mathbf{V}^{(direct)}$ with a weight function $w$ to obtain the continuous, valid warp field $\mathbf{V}^{(filtered)}$ [S1][S2, unofficial].
    *   The weight function $w$ is estimated by tracing additional rays [S1].
    *   The filtered field is computed as:
        $$ \mathbf{V}^{(filtered)}(\omega) = \frac{\int_{\Omega'} w(\omega, \omega') \mathbf{V}^{(direct)}(\omega') d\omega'}{\int_{\Omega'} w(\omega, \omega') d\omega'} $$
        where $\Omega'$ is the sampling domain [S1].

3.  **Define Weight Function Properties:**
    *   The weight function $w$ must satisfy the boundary condition:
        $$ \lim_{\omega(b) \to \partial \Omega} \frac{w(\omega(b), \omega)}{\int_{\Omega'} w(\omega(b), \omega') d\omega'} = \delta(|\omega(b) - \omega|) $$
        where $\delta(\cdot)$ is the Dirac delta function [S1].
    *   Alternatively, the inverse weight is defined as:
        $$ \frac{1}{w(\omega, \omega')} := \frac{1}{D(\omega, \omega') + B(\omega')} $$
        where $D(\omega, \omega')$ is a distance function and $B(\omega')$ is a boundary-test function that converges to 0 when $\omega' \to \Delta S^2$ [S2, unofficial].

4.  **Compute Gradient:**
    *   Apply the divergence theorem to reparameterize the integral. The derivative of the image intensity $I(\pi)$ is given by:
        $$ \frac{\partial I(\pi)}{\partial \pi} = \sum_i \iint_{\Omega^*_i(\pi_0)} \left[ \frac{\partial f(x_0, y_0, \pi)}{\partial \pi} + \nabla_{x,y} f(x, y, \pi_0) \cdot \mathbf{V} + f(x_0, y_0, \pi_0) \nabla \cdot \mathbf{V} \right] dx_0 dy_0 $$
        where $\mathbf{V} := \frac{\partial(x, y)}{\partial \pi}$ is the warp field [S1].
    *   In spherical domain notation, using $\Delta f$ to denote the change in integrand across discontinuities:
        $$ \int_{\partial S^2} (\Delta f \mathbf{v}) \cdot \mathbf{n} d\ell(\omega_i) = \int_{S^2} (\nabla \cdot \Delta f \mathbf{V}) d\sigma(\omega_i) $$
        [S2, unofficial].
    *   The final reparameterized spherical integral estimator is:
        $$ \frac{\partial I}{\partial \pi} = \int_{S^2} \left[ \frac{\partial f}{\partial \pi} + (\nabla \cdot \Delta f \mathbf{V}) \right] d\sigma(\omega_i) $$
        [S2, unofficial].

### Parameters
*   **Warp Field $\mathbf{V}$ Requirements:**
    (a) $\mathbf{V}$ must be continuous [S2, unofficial].
    (b) As $\omega$ approaches the boundary $\Delta S^2$, $\mathbf{V}(\omega)$ must converge to $\mathbf{v}_{\partial}$ [S2, unofficial].

### Edge Cases and Pitfalls
*   **Silhouette Edges:** Direct automatic differentiation of ray tracing yields a warp field determined by the occluded object, violating the requirement that subdomain boundaries match the geometric discontinuity movement (occluder) [S1]. Auxiliary rays are required to resolve this [S2, unofficial].
*   **Bias in Approximations:** Methods that approximate boundary motion using only one auxiliary ray (e.g., Loubet et al.) are biased [S2, unofficial]. WAS avoids this by using a convolution-based smoothing that preserves boundary velocities [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vector(self.x+o.x, self.y+o.y, self.z+o.z)
    def __mul__(self, s): return Vector(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vector(self.x/s, self.y/s, self.z/s)

def angular_distance(a, b):
    cos_theta = max(-1.0, min(1.0, a.x*b.x + a.y*b.y + a.z*b.z))
    return math.acos(cos_theta)

def boundary_test_function(omega):
    # B(omega') converges to 0 when omega' approaches the discontinuity boundary Delta S^2 [S2, unofficial]
    # Implementation depends on scene geometry; returns a small positive value away from boundaries [G]
    return 1e-3

def compute_warp_field(primal_dir, aux_dirs, scene_params):
    # Step 1: Construct discontinuous warp field V_dis
    # Cast auxiliary rays around primal_dir. If ray omega_p intersects object dependent on pi,
    # compute velocity v_p := d(omega_p)/d(pi) by differentiating the ray intersection process [S2, unofficial].
    V_dis = {}
    for omega_p in aux_dirs:
        # Differentiable ray intersection returns hit point and object reference
        hit = ray_intersect(omega_p, scene_params)
        if hit is not None and hit.object.depends_on_params:
            v_p = differentiate_intersection(omega_p, hit, scene_params)
            V_dis[omega_p] = v_p
        else:
            V_dis[omega_p] = Vector(0.0, 0.0, 0.0)

    # Step 2: Filter Warp Field via convolution
    # V_filtered(omega) = integral(w(omega, omega') * V_direct(omega')) / integral(w(omega, omega')) [S1]
    # 1/w(omega, omega') = 1/(D(omega, omega') + B(omega')) [S2, unofficial]
    def weight(w1, w2):
        D = angular_distance(w1, w2)
        B = boundary_test_function(w2)
        return 1.0 / (D + B + 1e-8)

    def get_filtered_v(omega):
        num = Vector(0.0, 0.0, 0.0)
        den = 0.0
        for omega_prime, v_p in V_dis.items():
            w = weight(omega, omega_prime)
            num = num + w * v_p
            den += w
        return num / den if den > 1e-8 else Vector(0.0, 0.0, 0.0)

    return get_filtered_v

def compute_gradient(primal_ray, scene_params, V_filtered, samples):
    # Step 3: Apply divergence theorem to reparameterize integral [S1][S2, unofficial]
    # dI/dpi = integral_S2 [ df/dpi + div(Delta f * V) ] d_sigma [S2, unofficial]
    grad_sum = 0.0
    for omega in samples:
        df_dpi = differentiate_integrand(primal_ray, omega, scene_params)
        delta_f = compute_jump_in_integrand(primal_ray, omega, scene_params)
        # div(Delta f * V) computed via analytical derivative of V_filtered or finite differences [G]
        div_term = compute_divergence(delta_f, V_filtered, omega)
        grad_sum += df_dpi + div_term
    return grad_sum / len(samples)
```

## Subtopics

### Warped-Area Reparameterization for Differential Path Integrals
An extension of WAS to differential path integrals by Xu et al. [XBLZ23], enabling multi-bounce light transport estimation without explicit boundary sampling in path space [S2, unofficial]. It decomposes the boundary integral from PSDR into a sum of integrals over sub-spaces $\partial \hat{\Omega}_{N,K}$: $\int_{\partial \hat{\Omega}} \Delta \hat{f}_K(\bar{p}) \mathbf{V}_K(p_K) d\mu'(\bar{p}) = \sum_{N=1}^{\infty} \sum_{K=0}^{N-1} \int_{\partial \hat{\Omega}_{N,K}} \Delta \hat{f}_K(\bar{p}) \mathbf{V}_K(p_K) d\mu'(\bar{p})$ [S2, unofficial]. The resulting reparameterized differential path integral is $\frac{\partial I}{\partial \pi} = \int_{\hat{\Omega}} \left[ \frac{\partial \hat{f}(\bar{p})}{\partial \pi} + \sum_{K=0}^{N-1} \nabla \cdot \Delta \hat{f}_K \mathbf{V}_K(p_K) \right] d\mu(\bar{p})$ [S2, unofficial]. Compared to the reparameterized spherical integral, the path integral has a more generalized form depicting multi-bounce light transport, enabling advanced Monte Carlo strategies like bidirectional path tracing [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Higher than biased methods due to the need for auxiliary ray tracing and convolution. The convolution step requires additional ray queries to estimate the weight function [S1].
*   **Memory Complexity:** Requires storing the warp field $\mathbf{V}$ and auxiliary ray data [G].
*   **Measured Performance:** Bangaru et al. produces unbiased results that closely match reference, whereas Loubet et al. exhibits high bias [S1]. Xu et al. further reduces variance compared to Bangaru et al. through a new distance function and path integral formulation [S1][S2, unofficial].
*   **Strengths:** Unbiased gradient estimation; handles complex geometric discontinuities (silhouettes) correctly; applicable to advanced rendering techniques (bidirectional path tracing) via path integral extension [S1][S2, unofficial].
*   **Limitations:** Computationally expensive due to auxiliary rays and convolution; requires differentiable ray intersection logic [S1][S2, unofficial].
*   **When to use:** When unbiased gradients are critical for optimization (e.g., neural rendering, inverse rendering) and computational budget allows for auxiliary sampling [S1][S2, unofficial].

## Background
Warped-Area Sampling was proposed by Bangaru et al. [BLD20] as the first unbiased reparameterization method for physics-based differentiable rendering [S1]. It was developed to address the bias in previous methods like Spherical Rotation Reparameterization (Loubet et al. [LHJ19]), which approximated boundary motion using single auxiliary rays [S2, unofficial]. The method draws inspiration from the divergence theorem to convert boundary integrals into interior integrals [S2, unofficial]. It has been extended by Xu et al. [XBLZ23] to differential path integrals for multi-bounce light transport [S2, unofficial].

## Sources
[S1] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S2] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
