# RaySplats

Also called: Ray Tracing based Gaussian Splatting

## Overview
RaySplats is a differential rendering procedure for 3D Gaussian Splatting that replaces rasterization with ray tracing during both training and inference [S1]. It solves the limitation of standard rasterization by enabling accurate lighting effects (reflections, shadows, transparency) and integration with mesh-based models, while avoiding the polytope approximations used in other ray-traced Gaussian methods [S1]. It is distinguished from its parent method, Early Termination for Gaussian Splatting, by its explicit use of ray-ellipsoid intersection for visibility culling and its fixed-cap accumulation strategy for memory efficiency [S1, S2].

## How it works
**Inputs:** Camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$; a set of $N$ 3D Gaussians $\mathcal{G} = \{(\mu_i, \Sigma_i, \hat{\alpha}_i, c_i)\}_{i=1}^n$ [S1].
**Outputs:** Pixel color $C$ and gradients for Gaussian parameters [S1].

**Data Structures:**
*   **Gaussian Primitive:** Defined by mean position $\mu_i \in \mathbb{R}^3$, covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, trainable opacity $\hat{\alpha}_i \in \mathbb{R}$, and color $c_i \in \mathbb{R}^3$ [S1].
*   **Covariance Factorization:** $\Sigma_i = R_i S_i R_i^T$, where $R_i$ is a rotation matrix and $S_i$ is a diagonal scaling matrix [S1].
*   **Confidence Ellipsoid:** Defined by the Mahalanobis distance threshold $Q = F_{\chi^2(3)}^{-1}(\alpha)$, where $\alpha$ is the confidence level [S1].
*   **Index Buffer:** A fixed-size array storing the indices of Gaussians intersected by the ray, capped at a maximum number $K$ [S2].
*   **Accumulation Buffer:** A fixed-size local memory array storing the contributions of the capped Gaussians [S2].

**Parameters:**
*   $K$: Maximum number of Gaussians accumulated per ray [S2].
*   $\varepsilon_1$: Transmittance threshold for early termination in the forward pass [S1].
*   $\alpha$: Confidence level for the ellipsoid definition [S1].
*   Optimizer hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$ [S1].

**Steps:**

1.  **Ray-Ellipsoid Intersection:** For each Gaussian $i$, determine if the ray $\mathbf{r}(t)$ intersects the confidence ellipsoid $\mathcal{E}_{\mu_i, \Sigma_i, \alpha}$ [S1]. The ellipsoid is defined as:
    $$ \mathcal{E}_{\mu, \Sigma, \alpha} = \{\mathbf{x} \in \mathbb{R}^3 : (\mathbf{x} - \mu)^T \Sigma^{-1} (\mathbf{x} - \mu) = Q\} $$
    [S1]. If the ray intersects, calculate the intersection points [S1]. Select the intersection point closest to the camera origin $\mathbf{o}$ as the entry point [S1].
2.  **Max Response Point:** Determine the point on the ray passing through the Gaussian distribution that yields the maximum response (density) [S1]. This is used for color aggregation.
3.  **Accumulation with Cap:** Iterate through the sorted list of intersecting Gaussians (sorted by distance to camera) [S1]. Accumulate their contributions into the fixed-size index buffer up to the cap $K$ [S2].
    *   If the number of intersecting Gaussians exceeds $K$, the remaining Gaussians are not stored in the index buffer for the forward pass, but their contributions are accumulated beyond the cap to correct the gradients of the front-most Gaussians [S2].
    *   **Pitfall:** The cap $K$ may trigger early termination even if the transmittance threshold $\varepsilon_1$ has not been reached [S2].
4.  **Forward Color Aggregation:** Compute the pixel color $C$ using alpha blending over the accumulated Gaussians in the index buffer:
    $$ C = \sum_{i=1}^{M} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $M$ is the number of Gaussians in the buffer ($M \le K$), and $\alpha_i$ is the effective opacity derived from the 2D Gaussian projection and $\hat{\alpha}_i$ [S1].
5.  **Backward Gradient Computation:**
    *   Compute the gradient of the loss with respect to the accumulated opacities $\frac{dI}{d\alpha_i}$ [S1].
    *   Sweep through the Gaussians in the index buffer [S1]. For each Gaussian $i$, compute the derivative with respect to its parameters $\theta_i$ (position, scale, rotation, opacity) [S1].
    *   Accumulate gradients using global memory `atomicAdd()` [S1].
    *   **Correction for Capped Gaussians:** To stabilize training, continue accumulating contributions from Gaussians beyond the cap $K$ (without storing them in the index buffer) and use their contributions to correct the gradients of the front-most Gaussians [S2].
    *   **Termination Condition:** If $\frac{dI}{d\alpha_i}$ is not finite or the transmittance $T_i$ falls below $\varepsilon_1$, treat Gaussian $i$ as the last "meaningful" Gaussian [S1]. Compute derivatives for its parameters using the regular naive formula based on remaining entries in the index buffer [S1].
6.  **Parameter Optimization:** Update Gaussian parameters using the ADAM optimizer [S1].
    *   For parameters $\hat{\alpha}, s_x, s_y, s_z$, apply the inverse sigmoid function to ensure valid ranges [S1].
    *   Use the "regular" geometric gradient for positional densification, rather than the norm of the positional gradient used in standard 3DGS [S1].
    *   Do not periodically reset trainable opacities to near zero, as this reduces gradient precision due to the configurable upper limit of Gaussians [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_splats_forward(ray_o, ray_d, gaussians, max_gaussians, transmittance_threshold):
    # 1. Ray-Ellipsoid Intersection
    intersecting = []
    for i, g in enumerate(gaussians):
        v = [ray_o[c] - g.mu[c] for c in range(3)]
        Si = g.Sigma_inv
        # Quadratic coefficients for (v + t*d)^T Si (v + t*d) = Q
        A = sum(ray_d[c] * sum(Si[c][k] * ray_d[k] for k in range(3)) for c in range(3))
        B = 2.0 * sum(ray_d[c] * sum(Si[c][k] * v[k] for k in range(3)) for c in range(3))
        C = sum(v[c] * sum(Si[c][k] * v[k] for k in range(3)) for c in range(3)) - g.Q
        disc = B*B - 4*A*C
        if disc >= 0:
            sqrt_disc = disc**0.5
            t1 = (-B - sqrt_disc) / (2*A)
            t2 = (-B + sqrt_disc) / (2*A)
            if t1 > 0: intersecting.append((t1, i))
            if t2 > 0: intersecting.append((t2, i))
    intersecting.sort(key=lambda x: x[0])

    # 2. Cap accumulation
    capped_indices = []
    uncapped_indices = []
    for t, idx in intersecting:
        if len(capped_indices) < max_gaussians:
            capped_indices.append(idx)
        else:
            uncapped_indices.append(idx)

    # 3. Forward Color Aggregation
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    alpha_values = []
    for idx in capped_indices:
        g = gaussians[idx]
        t = next(tt for tt, ii in intersecting if ii == idx)
        p = [ray_o[c] + t*ray_d[c] for c in range(3)]
        v_p = [p[c] - g.mu[c] for c in range(3)]
        Si_v_p = [sum(g.Sigma_inv[c][k] * v_p[k] for k in range(3)) for c in range(3)]
        alpha_raw = exp(-0.5 * sum(v_p[c] * Si_v_p[c] for c in range(3)))
        alpha = alpha_raw * g.alpha_hat
        alpha_values.append(alpha)
        for c in range(3): color[c] += g.color[c] * alpha * transmittance
        transmittance *= (1.0 - alpha)
        if transmittance < transmittance_threshold:
            break
    return color, capped_indices, alpha_values, transmittance

def ray_splats_backward(loss_grad, capped_indices, alpha_values, gaussians, transmittance_threshold):
    # Initialize gradients
    for g in gaussians:
        g.grad = [0.0, 0.0, 0.0]

    # Compute dL/dalpha_i for each capped Gaussian
    dL_dalpha = []
    current_color = [0.0, 0.0, 0.0]
    T = 1.0
    for i, idx in enumerate(capped_indices):
        g = gaussians[idx]
        alpha = alpha_values[i]
        grad_alpha = sum(loss_grad[c] * (g.color[c] * T - current_color[c]) for c in range(3))
        dL_dalpha.append(grad_alpha)
        for c in range(3): current_color[c] += g.color[c] * alpha * T
        T *= (1.0 - alpha)

    # Sweep through index buffer to compute parameter gradients
    for i, idx in enumerate(capped_indices):
        g = gaussians[idx]
        # Check termination condition: dL/dalpha not finite or transmittance below threshold
        if not (abs(dL_dalpha[i]) < 1e30) or T < transmittance_threshold:
            # Naive gradient formula based on remaining entries
            grad = [0.0, 0.0, 0.0]
            T_rem = T
            for j in range(i, len(capped_indices)):
                for c in range(3): grad[c] += loss_grad[c] * alpha_values[j] * T_rem
                T_rem *= (1.0 - alpha_values[j])
        else:
            # Gradient from buffer sweep
            grad = [dL_dalpha[i] * (g.color[c] * T - current_color[c]) for c in range(3)]
        for c in range(3): g.grad[c] += grad[c]
        
    # Gradient correction from uncapped Gaussians
    # [G] Implementation detail: Compute the missing transmittance contribution from uncapped Gaussians
    # and backpropagate this error to the capped Gaussians to stabilize training [S2].
    return gaussians
```

## Operating characteristics
*   **Time Complexity:** The forward pass is $O(K)$ per ray, where $K$ is the cap on accumulated Gaussians [S2]. The backward pass is also $O(K)$ per ray due to the sweep over the index buffer [S1].
*   **Memory Complexity:** Fixed-size local memory array of size $K$ per ray [S2].
*   **Performance:** The method is designed to match the speed of 3DGS rasterization while tolerating a modest reduction in quality [S2]. However, the authors make no explicit claims regarding rendering performance metrics [S2].
*   **Strengths:** Enables lighting effects (reflections, shadows, transparency) and integration with mesh-based models [S1]. Avoids polytope approximation challenges for flat Gaussians [S1].
*   **Limitations:** The cap $K$ may trigger early termination before the transmittance threshold is reached, potentially reducing quality [S2]. Requires manual implementation of gradients and optimizer [S1].

## Background
RaySplats was introduced by Byrski et al. in 2025 [S1]. It builds on 3D Gaussian Splatting (Kerbl et al., 2023) [S1]. The method was developed to address the limitations of rasterization in 3DGS, specifically the inability to handle complex lighting and mesh integration without approximations [S1]. It is implemented using the NVIDIA OptiX 8.0.0 SDK [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
[S2] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
