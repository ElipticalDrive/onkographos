# Center-to-Center Approximation

Also called: Approximated Forward Rendering Equation, Variance-free center-to-center approximation

## Overview
The Center-to-Center Approximation is a method for estimating light transport in participating media represented by Gaussian surfels, designed to replace the computationally expensive and high-variance double integrals of the full radiosity formulation with a single ray connecting the central points of the surfels [S1]. It solves the problem of coupling between geometry and material optimization in differentiable rendering by relaxing this dependency, significantly reducing variance and computational cost compared to standard Monte-Carlo estimation of global illumination [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $N$ Gaussian surfels (kernels), each defined by a center $\mathbf{p}_i$, normal $\mathbf{n}_i$, opacity $\alpha_i$, BRDF $\mathbf{f}_i$, and incoming radiance basis coefficients $\mathbf{B}_i^c$ [S1].
*   **Output:** The outgoing radiance $\mathbf{B}_i^c$ for each kernel, updated to include indirect illumination contributions [S1].

**Data Structures**
*   **Kernel $i$:**
    *   $\mathbf{p}_i \in \mathbb{R}^3$: Center position [S1].
    *   $\mathbf{n}_i \in \mathbb{R}^3$: Surface normal [S1].
    *   $\alpha_i \in \mathbb{R}$: Opacity (scalar or function of position) [S1].
    *   $\mathbf{f}_i(\omega_I) \in \mathbb{R}^3$: BRDF evaluated at incoming direction $\omega_I$ [S1].
    *   $\mathbf{B}_i^c \in \mathbb{R}^3$: Outgoing radiance vector [S1].
    *   $\mathbf{E}_i^c \in \mathbb{R}^3$: Emissive radiance (source term) [S1].
    *   $\lambda_i \in \mathbb{R}_+$: Optimizable scaling factor for approximation error compensation [S1].

**Formulas**
The approximation assumes that the BRDF term, outgoing radiance term, and decay term are constant within the integral support of each kernel [S1]. The original integral equation is approximated as:

$$
\mathbf{B}_i^c \approx \mathbf{E}_i^c + \alpha_i(\mathbf{p}_i) \frac{\int_{P_i} \kappa_i d\mathbf{x}}{\Lambda_i} \sum_{j=1}^N \mathbf{f}_i(\omega_I) (\mathbf{Y}(\omega_I)^T \mathbf{B}_j^c) \left( \int_{P_j} \alpha_j(\mathbf{x}) d\mathbf{x} \right) \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{p}_i - \mathbf{p}_j\|_2^2} \right)
$$

Where:
*   $\omega_I = \frac{\mathbf{p}_i - \mathbf{p}_j}{\|\mathbf{p}_i - \mathbf{p}_j\|_2^2}$ is the direction vector from kernel $j$ to kernel $i$ as defined in the source [S1]. Note that the source uses a squared norm in the denominator, which is dimensionally inconsistent for a direction vector; standard vector normalization uses $\|\cdot\|_2$ [G].
*   $\frac{\int_{P_i} \kappa_i d\mathbf{x}}{\Lambda_i} = 1$ [S1].
*   $\int_{P_j} \alpha_j(\mathbf{x}) d\mathbf{x}$ has a closed-form solution for Gaussian surfels [S1].

To simplify the framework and remove double integrals, the method assigns an optimizable scaling factor $\lambda_i$ to each kernel to compensate for approximation error [S1]. The term $\alpha_i$ is absorbed into the BRDF $\mathbf{f}_i$, and the decay term is fused into a new variable $V_{ji}$ [S1]. The simplified **Approximated Forward Rendering Equation** is:

$$
\mathbf{B}_i^c = \mathbf{E}_i^c + \sum_{j=1}^N \mathbf{f}_i(\omega_I) (\mathbf{Y}(\omega_I)^T \mathbf{B}_j^c) V_{ji}
$$

Where:
$$
V_{ji} = \lambda_j \left( \int_{P_j} \alpha_j d\mathbf{x} \right) \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{p}_i - \mathbf{p}_j\|_2^2} \right)
$$

**Parameters**
*   $\lambda_i$: Optimizable scaling factor assigned to each kernel to compensate for approximation error [S1].
*   Emissions $\mathbf{E}_i^c$: Set to zero for all kernels except those representing light sources [S1].
*   Environment Map: If the light source is unknown, an optimizable environment map of resolution $16 \times 32$ is used, approximated by distant point light sources without inverse square falloff [S1].
*   Time Step: During inference, the time step in the hybrid solver is doubled to solve light transport [S1].

**Steps**
1.  Initialize kernel parameters ($\mathbf{p}_i, \mathbf{n}_i, \alpha_i, \mathbf{f}_i, \mathbf{B}_i^c, \mathbf{E}_i^c$) and assign $\lambda_i$ to each kernel [S1].
2.  Set $\mathbf{E}_i^c = 0$ for all non-light-source kernels [S1].
3.  Replace the original densification strategy with Feng et al.'s strategy to preserve geometry, and enforce clone-only densification after half of the densification procedure to avoid optimization divergence [S1].
4.  Compute the closed-form integral $\int_{P_j} \alpha_j d\mathbf{x}$ for all kernels [S1].
5.  Iterate the solver: for each kernel $i$, accumulate contributions from all other kernels $j$ using the redefined symbols ($V_{ji}$) to remove double integrals [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_center_to_center_radiance(kernels, ordering):
    # kernels: list of kernel objects with attributes p, n, alpha, f, B_c, E_c, lambda_i
    # ordering: deterministic list of kernel indices defining traversal order for the product term [G]
    for i in range(len(kernels)):
        B_i = kernels[i].E_c.copy()
        for j in range(len(kernels)):
            if i == j:
                continue
            # Direction: source uses squared norm denominator [S1], corrected to unit vector [G]
            delta = kernels[i].p - kernels[j].p
            dist_sq = np.dot(delta, delta)
            omega_I = delta / np.sqrt(dist_sq)
            # Closed-form integral of alpha over Gaussian support [S1]
            alpha_integral = gaussian_alpha_integral(kernels[j])
            # Product term for ordering dependency [S1]
            product_term = 1.0
            for k_idx in ordering:
                if k_idx == j:
                    break
                product_term *= (1.0 - kernels[k_idx].alpha)
            # Decay/visibility term fused into V_ji [S1]
            V_ji = (kernels[j].lambda_i * alpha_integral * product_term *
                    (abs(np.dot(kernels[i].n, omega_I)) * abs(np.dot(kernels[j].n, omega_I)) /
                     (dist_sq + 1e-8)))
            # Update radiance [S1]
            B_i += kernels[i].f(omega_I) * (kernels[j].Y(omega_I).T @ kernels[j].B_c) * V_ji
        kernels[i].B_c = B_i
```

**Pitfalls**
*   **Geometry Disruption**: Using the original densification strategy (Kerbl et al. 2023) causes significant disruption in geometry and view synthesis, leading to optimization divergence [S1].
*   **Precision**: The inverse square falloff term $\frac{1}{\|\mathbf{p}_i - \mathbf{p}_j\|_2^2}$ can cause numerical instability if kernels are very close; a minimum distance threshold or epsilon should be added [G].
*   **Ordering Dependency**: The term $\prod_{k=1}^{j-1} (1 - \alpha_k)$ depends on the order of kernels; the source does not specify the ordering criterion, so a consistent global ordering must be chosen [G].

## Operating characteristics
*   **Time Complexity**: The method reduces the complexity of light transport estimation by replacing double integrals with single ray evaluations [S1]. The optimization takes 5–10 hours for global illumination compared to 20 minutes for direct illumination only [S1].
*   **Memory Complexity**: Requires storing kernel parameters and the scaling factors $\lambda_i$ [S1]. No additional large buffers for Monte-Carlo samples are needed [S1].
*   **Performance**: The approach is much more efficient and has lower variance for a similar compute time compared to simply using the Monte-Carlo solver to estimate global illumination [S1].
*   **Strengths**: Relaxes dependency between geometry and material optimization; variance-free approximation; efficient [S1].
*   **Limitations**: Approximation error is compensated by learnable $\lambda_i$; sensitive to kernel ordering due to product term; requires careful densification strategy to avoid divergence [S1].

## Background
The method is inspired by Aupperle and Hanrahan [1993] and proposed in the context of differentiable light transport with Gaussian surfels [S1]. It addresses the limitations of standard Monte-Carlo solvers in differentiable rendering, where high variance and the coupling of geometry and material parameters hinder optimization [S1]. The framework is implemented using PyTorch and OptiX, evaluated on NVIDIA 6000 Ada GPU [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
