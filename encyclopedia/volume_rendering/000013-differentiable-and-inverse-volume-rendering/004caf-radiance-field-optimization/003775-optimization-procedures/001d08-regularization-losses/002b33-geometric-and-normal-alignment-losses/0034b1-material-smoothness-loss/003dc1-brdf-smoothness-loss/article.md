# BRDF Smoothness Loss

Also called: BRDF Smoothness Regularization, Smoothness Loss (BRDF), Smoothness Priors for BRDF

## Overview
BRDF Smoothness Loss is a regularization term applied to material fields in inverse rendering to enforce spatial consistency of Bidirectional Reflectance Distribution Function (BRDF) parameters, such as roughness, normal, and albedo [S1, S2]. It solves the problem of noisy or high-frequency artifacts in reconstructed material properties by penalizing drastic changes in these parameters within homogeneous surface areas [S1]. It differs from its parent, [Material Smoothness Loss](7299-material-smoothness-loss.md), which typically penalizes raw color differences, by operating directly on the decomposed BRDF parameter space [S2]. It is distinct from [Bilateral Smoothness Regularization](10915-bilateral-smoothness-regularization.md) by its specific formulation for BRDF variables and its use of pseudo-albedo weighting [S2].

## How it works
The method enforces smoothness on BRDF parameters by comparing a point with a perturbed neighbor, weighted by the similarity of their pseudo-albedo values [S2]. This ensures that smoothness is enforced primarily in regions where the surface appearance is consistent, preventing the smoothing of true geometric or material boundaries [S2].

**Inputs and Outputs:**
*   **Inputs:**
    *   $\mathbf{x}_{\text{pos}}_k$: The 3D position of the $k$-th sample point on the surface [S2].
    *   $\boldsymbol{\beta}(\mathbf{x})$: A vector containing the BRDF parameters at position $\mathbf{x}$ (e.g., roughness, normal components, albedo) [S1, S2].
    *   $\mathbf{c}(\mathbf{x}, \mathbf{d}_{\text{out}})$: The rendered color at position $\mathbf{x}$ for outgoing direction $\mathbf{d}_{\text{out}}$ [S2].
    *   $\mathbf{c}_{\text{irradiance}}(\mathbf{x}, \mathbf{d}_{\text{out}})$: The irradiance at position $\mathbf{x}$ for outgoing direction $\mathbf{d}_{\text{out}}$, computed by assuming a perfectly Lambertian BRDF with albedo $\mathbf{a}=1$ [S2].
    *   $\mathbf{w}_k$: The weight of the sample point $k$ (e.g., from volume rendering accumulation) [S2].
    *   $\boldsymbol{\xi}$: A perturbation vector sampled from $\mathcal{N}(\mathbf{0}, \epsilon \mathrm{I})$ [S2].
    *   $C_{\text{BRDF}}$: The global scaling coefficient for the loss [S2].
*   **Output:**
    *   $\mathcal{L}_{\text{BRDF}}$: The scalar smoothness loss value [S2].

**Data Structures:**
*   $\boldsymbol{\beta}(\mathbf{x})$: Typically a vector of size 3 or more, depending on the parameterization [S1, S2].
*   $\mathbf{a}_{\text{pseudo}}(\mathbf{x})$: A vector representing the pseudo-albedo, calculated as the ratio of rendered color to irradiance [S2].

**Numbered Steps:**
1.  **Sample Perturbation:** For each sample point $\mathbf{x}_{\text{pos}}_k$, sample a perturbation vector $\boldsymbol{\xi}$ from a normal distribution $\mathcal{N}(\mathbf{0}, \epsilon \mathrm{I})$, where $\epsilon$ is a small hyperparameter [S2].
2.  **Compute Pseudo-Albedo:** Calculate the pseudo-albedo for the current point and its perturbed neighbor:
    $$ \mathbf{a}_{\text{pseudo}}(\mathbf{x}_{\text{pos}}_k) = \frac{\mathbf{c}(\mathbf{x}_{\text{pos}}_k, \mathbf{d}_{\text{out}})}{\mathbf{c}_{\text{irradiance}}(\mathbf{x}_{\text{pos}}_k, \mathbf{d}_{\text{out}})} $$
    $$ \mathbf{a}_{\text{pseudo}}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}) = \frac{\mathbf{c}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}, \mathbf{d}_{\text{out}})}{\mathbf{c}_{\text{irradiance}}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}, \mathbf{d}_{\text{out}})} $$
    [S2]
3.  **Compute Weighting Factor:** Calculate the absolute difference between the pseudo-albedo values to serve as a weighting factor $\lambda$:
    $$ \lambda(\mathbf{x}, \mathbf{x} + \boldsymbol{\xi}) = | \mathbf{a}_{\text{pseudo}}(\mathbf{x}_{\text{pos}}_k) - \mathbf{a}_{\text{pseudo}}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}) | $$
    [S2]
4.  **Compute Relative BRDF Difference:** Calculate the relative difference between the BRDF parameters at the two points:
    $$ \Delta \boldsymbol{\beta} = \left| \frac{\boldsymbol{\beta}(\mathbf{x}_{\text{pos}}_k) - \boldsymbol{\beta}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi})}{\operatorname{max}(\boldsymbol{\beta}(\mathbf{x}_{\text{pos}}_k), \boldsymbol{\beta}(\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}))} \right| $$
    [S2]
    Note: The division and max operations are applied element-wise [G]. In practice, a small epsilon is added to the denominator to avoid division by zero if parameters are zero [G].
5.  **Aggregate Loss:** Sum the weighted relative differences over all sample points $k$, scaled by their weights $\mathbf{w}_k$ and the global coefficient $C_{\text{BRDF}}$:
    $$ \mathcal{L}_{\text{BRDF}} = C_{\text{BRDF}} \sum_{k} \mathbf{w}_k \cdot \Delta \boldsymbol{\beta} \cdot \lambda(\mathbf{x}, \mathbf{x} + \boldsymbol{\xi}) $$
    [S2]

**Alternative Formulation (S1):**
Some implementations use a gradient-based smoothness prior specifically for roughness, normal, and albedo separately [S1]. For roughness $R$:
$$ \mathcal{L}_{s, r} = \Vert \nabla R \Vert \exp (-\Vert \nabla C_{gt} \Vert ) $$
where $R = \sum_{i \in N} w_i r_i$ is the rendered roughness map and $C_{gt}$ is the ground truth color [S1]. Similar constraints $\mathcal{L}_{s,n}$ and $\mathcal{L}_{s,b}$ are defined for normal and albedo [S1].

**Parameters:**
*   $\epsilon$: Standard deviation of the perturbation noise. Set to 0.01 for the TensoIR dataset, and 0.005 for other datasets [S2].
*   $C_{\text{BRDF}}$: Global loss weight. Set to 0.05 for the TensoIR dataset, and 0.001 for other datasets [S2].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $\boldsymbol{\beta}$ or $\mathbf{c}_{\text{irradiance}}$ contains zeros, numerical instability occurs [G]. Add a small constant (e.g., $10^{-6}$) to denominators [G].
*   **Boundary Conditions:** Perturbations $\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}$ may fall outside the valid surface or volume [G]. Clamp or discard samples where the perturbed position is invalid [G].
*   **Weight Sensitivity:** Increasing the BRDF smoothness loss weight significantly (e.g., 20x default) can improve albedo smoothness but degrades geometry and normal reconstruction quality [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def brdf_smoothness_loss(beta, beta_pert, c_curr, c_pert, irr_curr, irr_pert, weights, C_BRDF):
    """
    Computes the BRDF smoothness loss as defined in [S2].
    
    Args:
        beta: Tensor of shape (N, D) containing BRDF parameters at x.
        beta_pert: Tensor of shape (N, D) containing BRDF parameters at x+xi.
        c_curr: Tensor of shape (N, 3) containing rendered colors at x.
        c_pert: Tensor of shape (N, 3) containing rendered colors at x+xi.
        irr_curr: Tensor of shape (N, 3) containing irradiance values at x.
        irr_pert: Tensor of shape (N, 3) containing irradiance values at x+xi.
        weights: Tensor of shape (N,) containing sample weights w_k.
        C_BRDF: Float, global loss coefficient.
        
    Returns:
        Scalar loss value.
    """
    eps = 1e-6  # [G] Guard against division by zero
    
    # 1. Compute pseudo-albedo: a_pseudo = c / c_irradiance
    a_curr = c_curr / (irr_curr + eps)
    a_pert = c_pert / (irr_pert + eps)
    
    # 2. Compute weighting factor lambda = |a_pseudo(x) - a_pseudo(x+xi)|
    lambda_val = torch.abs(a_curr - a_pert)  # (N, 3)
    
    # 3. Compute relative BRDF difference: | (beta(x) - beta(x+xi)) / max(beta(x), beta(x+xi)) |
    beta_max = torch.maximum(beta, beta_pert)
    beta_diff = torch.abs(beta - beta_pert) / (beta_max + eps)  # (N, D)
    
    # 4. Aggregate loss: C_BRDF * sum_k w_k * beta_diff * lambda
    # Sum over parameter dimensions D and color dimensions of lambda to get scalar per point
    loss_per_point = weights * torch.sum(beta_diff, dim=1) * torch.sum(lambda_val, dim=1)
    
    return C_BRDF * torch.sum(loss_per_point)
```

## Subtopics

### BRDF Smoothness Loss Weighting
This variant refers to the sensitivity analysis and tuning of the global coefficient $C_{\text{BRDF}}$ [S3]. The weight is typically kept fixed across different scenes to balance geometry reconstruction and albedo smoothness [S3]. However, increasing the weight (e.g., 20 times the default) makes the albedo result smoother and closer to ground truth but damages normal and geometry reconstruction quality [S3]. This trade-off is a key consideration when choosing the weight [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The loss requires evaluating BRDF parameters and perturbed colors/irradiance for all sample points [S2].
*   **Memory Complexity:** Not given in the sources. Requires storing BRDF parameters, colors, and irradiance values for all samples [S2].
*   **Measured Performance:** On the TensoIR dataset, setting $\epsilon=0.01$ and $C_{\text{BRDF}}=0.05$ provides a balance between smoothness and detail [S2]. On other datasets, $\epsilon=0.005$ and $C_{\text{BRDF}}=0.001$ are used [S2].
*   **Strengths:** Effectively reduces high-frequency noise in material maps without blurring sharp boundaries if the pseudo-albedo weighting is effective [S2].
*   **Limitations:** High weights can degrade geometry and normal accuracy [S3]. The reliance on pseudo-albedo assumes that the irradiance estimate is accurate [S2].
*   **When to use:** When reconstructing materials from inverse rendering and noise in BRDF parameters is observed [S2].
*   **When not to use:** When geometry or normal accuracy is prioritized over albedo smoothness, or when the irradiance estimate is unreliable [S3].

## Background
The concept of enforcing smoothness on BRDF parameters in homogeneous areas was introduced in [S1] (Relightable 3D Gaussians) [S1]. A variant using pseudo-albedo weighting was later applied in [S2] (Flash Cache), building on the TensoIR method [S3]. The specific formulation using pseudo-albedo weighting is attributed to the TensoIR method [S2].

## Sources
[S1] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S2] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S3] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
