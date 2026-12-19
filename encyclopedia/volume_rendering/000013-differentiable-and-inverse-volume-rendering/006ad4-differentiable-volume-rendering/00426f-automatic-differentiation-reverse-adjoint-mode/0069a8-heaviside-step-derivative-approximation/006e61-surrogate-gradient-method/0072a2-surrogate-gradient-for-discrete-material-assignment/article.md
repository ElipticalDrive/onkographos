# Surrogate Gradient for Discrete Material Assignment

Also called: Beer-Lambert Discrete CT, Discrete Computed Tomography (Absorptive), Inverse Rendering for Discrete X-Ray CT

## Overview
This method reconstructs discrete material assignments $X_i \in \{1, \dots, m\}$ for voxels in a volume using differentiable volume rendering based on the Beer-Lambert law for absorptive X-rays [S1]. It solves the inverse problem of Computed Tomography (CT) by directly minimizing the Reconstruction Residual Error (RRE) during optimization, rather than using it only for post-hoc evaluation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Measured projection intensities $\{I_{\text{ref}}(\mathbf{r})\}$ for a set of rays $\mathbf{r}$; material absorption coefficients $\mu^{(k)}$ for $k \in \{1, \dots, m\}$ [S1].
*   **Optimization Variables:** Categorical distributions $\theta_i \in \Delta_{m-1}$ for each voxel $i$, where $\theta_{i,k}$ is the probability of voxel $i$ being material $k$ [S1].
*   **Output:** Optimized $\theta_i$ (from which discrete assignments $X_i$ are derived, e.g., via argmax) [S1].

**Data Structures:**
*   **Voxel Grid:** Regular 3D grid. Each voxel $i$ stores a vector $\theta_i$ of size $m$ [S1].
*   **Ray Data:** For each ray $\mathbf{r}$, a list of intersected voxels $i \in \mathbf{r}$ and their corresponding path lengths $\Delta_i$ [S1]. Path lengths are evaluated analytically via 3D-DDA assuming homogeneous voxels (regular tracking) [S1].
*   **Gradient Buffer:** A 2D array $g$ of shape $(N_{\text{voxels}}, m)$ to store per-voxel, per-material residuals [S1].

**Formulas:**
1.  **Beer-Lambert Law:** The transmitted intensity for a ray $\mathbf{r}(t) = \mathbf{o} + t\boldsymbol{\omega}$ is:
    $$I(\mathbf{X}, \mathbf{r}) = I_0 \exp \left( - \sum_{i \in \mathbf{r}} \mu(X_i) \Delta_i \right)$$
    where $\Delta_i$ is the ray-voxel intersection length and $\mu(k)$ is the absorption coefficient of material $k$ [S1].

2.  **Optical Depth:** The logarithmic transform linearizes the law into additive optical depth:
    $$\tau = \sum_{i \in \mathbf{r}} \mu(X_i) \Delta_i$$
    The loss operates directly on $\tau$ because $I_0$ cancels out when taking $\log(I/I_0)$ [S1].

3.  **Reconstruction Loss:** The total loss is the sum of squared log-differences over all rays:
    $$\mathcal{L}(\mathbf{X}) = \sum_{\mathbf{r}} (\log I(\mathbf{X}, \mathbf{r}) - \log I_{\text{ref}}(\mathbf{r}))^2 = \sum_{\mathbf{r}} (\tau(\mathbf{X}, \mathbf{r}) - \tau_{\text{ref}}(\mathbf{r}))^2$$
    where $\tau_{\text{ref}}(\mathbf{r}) = -\log(I_{\text{ref}}(\mathbf{r})/I_0)$ [S1].

4.  **Surrogate Gradient:** To differentiate through the discrete assignment, a categorical distribution $\theta_i$ is used [S1]. The per-voxel expected loss is:
    $$\mathcal{L}_i(\theta, i) = \sum_{k=1}^m \theta_{i,k} \tilde{\mathcal{L}}_i(k)$$
    where $\tilde{\mathcal{L}}_i(k)$ is the loss if voxel $i$ is clamped to material $k$ [S1].

5.  **Approximated Optical Depth:** For a chosen surrogate strategy (e.g., expectation), the optical depth along a ray is:
    $$\tau(\theta, \mathbf{r}) = \sum_{i \in \mathbf{r}} \hat{\mu}_i \Delta_i$$
    where $\hat{\mu}_i$ is the sampled value $\mu^{(X_i)}$, the mode $\mu^{(\arg \max_k \theta_{i,k})}$, or the expectation $\bar{\mu}_i = \sum_k \theta_{i,k} \mu^{(k)}$ [S1].

6.  **Clamped Optical Depth:** To compute the gradient for material $k$ at voxel $i$, the optical depth is locally updated without retracing:
    $$\tau_i(\theta, \mathbf{r}; k) = \tau(\theta, \mathbf{r}) - \hat{\mu}_i \Delta_i + \mu^{(k)} \Delta_i$$
    The residual for this candidate material is $(\tau_i(\theta, \mathbf{r}; k) - \tau_{\text{ref}}(\mathbf{r}))^2$ [S1].

**Algorithm Steps:**
1.  **Preprocessing:** Compute ray-voxel intersections and path lengths $\Delta_i$ for all rays using 3D-DDA [S1]. Compute reference optical depths $\tau_{\text{ref}}(\mathbf{r})$ from $I_{\text{ref}}$ [S1].
2.  **Forward Pass (Pass 1):** For each ray $\mathbf{r}$, traverse intersected voxels $i \in \mathbf{r}$ [S1]. Accumulate the expected optical depth $\tau(\theta, \mathbf{r}) = \sum_{i \in \mathbf{r}} \hat{\mu}_i \Delta_i$ and store the base residual $r_{\text{base}} = \tau(\theta, \mathbf{r}) - \tau_{\text{ref}}(\mathbf{r})$ [S1].
3.  **Gradient Pass (Pass 2):** For each ray $\mathbf{r}$, traverse intersected voxels $i \in \mathbf{r}$ again [S1]. For each material $k \in \{1, \dots, m\}$: Compute clamped optical depth: $\tau_i(\theta, \mathbf{r}; k) = \tau(\theta, \mathbf{r}) - \hat{\mu}_i \Delta_i + \mu^{(k)} \Delta_i$ [S1]. Compute residual: $residual = \tau_i(\theta, \mathbf{r}; k) - \tau_{\text{ref}}(\mathbf{r})$ [S1]. Store squared residual in gradient buffer: $g[i, k] = residual^2$ [S1].
4.  **Backpropagation:** Compute gradients of $\mathcal{L}$ with respect to $\theta_{i,k}$ using the stored residuals $g[i, k]$ [S1]. The actual gradient w.r.t $\theta$ requires backpropagating through the categorical distribution [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_pass_surrogate_gradient(rays, theta, mu, tau_ref):
    """
    rays: list of rays, each ray is a list of (voxel_index, path_length)
    theta: list of lists, theta[i] is the categorical distribution for voxel i
    mu: list of material absorption coefficients
    tau_ref: list of reference optical depths for each ray
    Returns:
    residuals: list of lists, residuals[i][k] stores the squared residual for voxel i and material k
    """
    m = len(mu)
    num_voxels = len(theta)
    residuals = [[0.0] * m for _ in range(num_voxels)]

    for ray_idx, ray in enumerate(rays):
        # Pass 1: Compute expected optical depth r
        r = 0.0
        for voxel_idx, d_i in ray:
            # Expectation surrogate: mu_hat_i = sum(theta[i,k] * mu[k])
            mu_hat_i = sum(theta[voxel_idx][k] * mu[k] for k in range(m))
            r += mu_hat_i * d_i

        # Reference optical depth for this ray
        ref = tau_ref[ray_idx]

        # Pass 2: Compute per-voxel per-material residuals
        for voxel_idx, d_i in ray:
            # Current contribution of this voxel to r
            mu_hat_i = sum(theta[voxel_idx][k] * mu[k] for k in range(m))
            current_contrib = mu_hat_i * d_i

            # Base r without this voxel's current expected contribution
            rbase = r - current_contrib

            for k in range(m):
                # Clamped optical depth if voxel_idx is material k
                ri = rbase + mu[k] * d_i

                # Residual for this specific clamping
                residual = ri - ref

                # Store squared residual (proxy for loss component)
                residuals[voxel_idx][k] = residual ** 2

    return residuals
```
*Note: The pseudocode computes the loss components $\tilde{\mathcal{L}}_i(k)$. The actual gradient w.r.t $\theta$ requires backpropagating through the categorical distribution. The sources describe the evaluation of the surrogate loss components efficiently [S1].*

**Parameters:**
*   $m$: Number of discrete materials. Typical values depend on the sample (e.g., 2-10) [S1].
*   Surrogate type: Expectation, Mode, or Sampling [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Logarithmic transform requires $I_{\text{ref}} > 0$. Clamp intensities to a small epsilon if necessary [G].
*   **Boundaries:** DDA must correctly handle ray entry/exit and voxel boundaries. Regular tracking assumes homogeneous voxels [S1].
*   **Degenerate Input:** If a ray does not intersect any voxels, $\tau=0$. If $I_{\text{ref}}$ is zero, log is undefined [G].

## Subtopics

### [Discrete Computed Tomography with Scattering](22693-discrete-computed-tomography-with-scattering.md)
Extends the discrete material assignment framework to incorporate X-ray scattering effects, treating scattered photons as informative signal rather than noise. It solves the inverse problem of assigning each voxel to one of $K$ known materials by modeling both absorption and in-scattered radiance, addressing the non-linear coupling where material changes affect local scattering and global transmittance. Unlike absorptive discrete CT, this method accounts for the angular redistribution of energy via phase functions, enabling reconstruction in scenarios where scattering significantly contributes to the detector signal.

## Operating characteristics
*   **Time Complexity:** $O(N_{\text{rays}} \cdot N_{\text{voxels\_per\_ray}} \cdot m)$ [G]. The two-pass DDA traversal is efficient and can be fused into a single GPU kernel [S1].
*   **Memory Complexity:** $O(N_{\text{voxels}} \cdot m)$ to store $\theta$ and gradients [S1].
*   **Strengths:** Directly minimizes RRE; efficient two-pass evaluation avoids ray retracing; handles discrete materials naturally [S1].
*   **Limitations:** NP-hard problem in general; relies on local optimality; assumes absorptive X-rays without scattering in the base formulation [S1].
*   **When to Use:** When the material composition is known to be discrete (e.g., biological tissues, industrial parts) and continuous reconstruction leads to ambiguity [S1].
*   **When Not to Use:** When scattering is significant and not modeled; when materials are continuous or unknown [S1].

## Background
Originated in the context of inverse rendering for discrete X-Ray Computed Tomography [S1]. The method addresses the NP-hard nature of discrete reconstruction by using differentiable optimization with surrogate gradients [S1]. It builds on the Beer-Lambert law and standard CT reconstruction techniques, adapting them for discrete variable optimization [S1].

## Sources
[S1] Inverse Rendering for Discrete X-Ray Computed Tomography, https://doi.org/10.1145/3811391, fetched 2026-11-03
