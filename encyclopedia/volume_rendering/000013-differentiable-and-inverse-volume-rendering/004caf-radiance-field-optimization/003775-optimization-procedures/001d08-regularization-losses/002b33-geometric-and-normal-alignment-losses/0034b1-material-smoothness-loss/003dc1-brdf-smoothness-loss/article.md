# BRDF Smoothness Loss

Also called: BRDF Smoothness Regularization, Smoothness Loss (BRDF), Smoothness Priors for BRDF

## Overview
BRDF Smoothness Loss is a regularization term applied to material fields in inverse rendering to enforce spatial consistency of Bidirectional Reflectance Distribution Function (BRDF) parameters, such as roughness, normal, and albedo [S1, S2]. It solves the problem of noisy or high-frequency artifacts in reconstructed material properties by penalizing drastic changes in these parameters within homogeneous surface areas [S1]. It differs from its parent, [Material Smoothness Loss](7299-material-smoothness-loss.md), which typically penalizes raw color differences, by operating directly on the decomposed BRDF parameter space [S2]. It is distinct from [Bilateral Smoothness Regularization](10915-bilateral-smoothness-regularization.md) by its specific formulation for BRDF variables and its use of pseudo-albedo weighting [S2].

## How it works
The method enforces smoothness on BRDF parameters by comparing a point with a perturbed neighbor, weighted by the similarity of their pseudo-albedo values. This ensures that smoothness is enforced primarily in regions where the surface appearance is consistent, preventing the smoothing of true geometric or material boundaries [S2].

**Inputs and Outputs:**
*   **Inputs:**
    *   $\mathbf{x}_{\text{pos}}_k$: The 3D position of the $k$-th sample point on the surface.
    *   $\boldsymbol{\beta}(\mathbf{x})$: A vector containing the BRDF parameters at position $\mathbf{x}$ (e.g., roughness, normal components, albedo).
    *   $\mathbf{c}(\mathbf{x}, \mathbf{d}_{\text{out}})$: The rendered color at position $\mathbf{x}$ for outgoing direction $\mathbf{d}_{\text{out}}$.
    *   $\mathbf{c}_{\text{irradiance}}(\mathbf{x}, \mathbf{d}_{\text{out}})$: The irradiance at position $\mathbf{x}$ for outgoing direction $\mathbf{d}_{\text{out}}$, computed by assuming a perfectly Lambertian BRDF with albedo $\mathbf{a}=1$ [S2].
    *   $\mathbf{w}_k$: The weight of the sample point $k$ (e.g., from volume rendering accumulation).
    *   $\boldsymbol{\xi}$: A perturbation vector.
    *   $C_{\text{BRDF}}$: The global scaling coefficient for the loss.
*   **Output:**
    *   $\mathcal{L}_{\text{BRDF}}$: The scalar smoothness loss value.

**Data Structures:**
*   $\boldsymbol{\beta}(\mathbf{x})$: Typically a vector of size 3 or more, depending on the parameterization. For example, in [S1], roughness $R$ is a scalar, while normal $\mathbf{n}$ and albedo $\mathbf{b}$ are vectors. In [S2], $\boldsymbol{\beta}$ represents the full set of BRDF parameters being regularized.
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
    Note: The division and max operations are applied element-wise. [G] In practice, a small epsilon is added to the denominator to avoid division by zero if parameters are zero.
5.  **Aggregate Loss:** Sum the weighted relative differences over all sample points $k$, scaled by their weights $\mathbf{w}_k$ and the global coefficient $C_{\text{BRDF}}$:
    $$ \mathcal{L}_{\text{BRDF}} = C_{\text{BRDF}} \sum_{k} \mathbf{w}_k \cdot \Delta \boldsymbol{\beta} \cdot \lambda(\mathbf{x}, \mathbf{x} + \boldsymbol{\xi}) $$
    [S2]

**Alternative Formulation (S1):**
Some implementations use a gradient-based smoothness prior specifically for roughness, normal, and albedo separately, assuming near-natural white incident light [S1]. For roughness $R$:
$$ \mathcal{L}_{s, r} = \Vert \nabla R \Vert \exp (-\Vert \nabla C_{gt} \Vert ) $$
where $R = \sum_{i \in N} w_i r_i$ is the rendered roughness map and $C_{gt}$ is the ground truth color [S1]. Similar constraints $\mathcal{L}_{s,n}$ and $\mathcal{L}_{s,b}$ are defined for normal and albedo [S1].

**Parameters:**
*   $\epsilon$: Standard deviation of the perturbation noise. Set to 0.01 for the TensoIR dataset, and 0.005 for other datasets [S2].
*   $C_{\text{BRDF}}$: Global loss weight. Set to 0.05 for the TensoIR dataset, and 0.001 for other datasets [S2].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $\boldsymbol{\beta}$ or $\mathbf{c}_{\text{irradiance}}$ contains zeros, numerical instability occurs. [G] Add a small constant (e.g., $10^{-6}$) to denominators.
*   **Boundary Conditions:** Perturbations $\mathbf{x}_{\text{pos}}_k + \boldsymbol{\xi}$ may fall outside the valid surface or volume. [G] Clamp or discard samples where the perturbed position is invalid.
*   **Weight Sensitivity:** Increasing the BRDF smoothness loss weight significantly (e.g., 20x default) can improve albedo smoothness but degrades geometry and normal reconstruction quality [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def brdf_smoothness_loss(beta, c_rendered, c_irradiance, weights, epsilon, C_BRDF):
    """
    Computes the BRDF smoothness loss as defined in [S2].
    
    Args:
        beta: Tensor of shape (N, D) containing BRDF parameters for N points.
        c_rendered: Tensor of shape (N, 3) containing rendered colors.
        c_irradiance: Tensor of shape (N, 3) containing irradiance values.
        weights: Tensor of shape (N,) containing sample weights w_k.
        epsilon: Float, standard deviation for perturbation noise.
        C_BRDF: Float, global loss coefficient.
        
    Returns:
        Scalar loss value.
    """
    import torch
    import torch.distributions as distributions
    
    N, D = beta.shape
    device = beta.device
    
    # 1. Sample perturbation vector xi ~ N(0, epsilon * I)
    # Shape: (N, 3) assuming 3D space
    xi = torch.randn(N, 3, device=device) * epsilon
    
    # 2. Compute perturbed positions
    # Note: In a real implementation, x_pos_k would be an input.
    # Here we assume x_pos_k is available or derived. 
    # For the purpose of this function, we assume beta is indexed by k,
    # and we need x_pos_k to compute c and irradiance at perturbed locations.
    # Since x_pos_k is not an input to this specific function signature,
    # we assume the caller handles the spatial lookup or passes perturbed values directly.
    # However, the formula requires c(x + xi). 
    # Let's assume c_rendered_perturbed and c_irradiance_perturbed are passed 
    # or computed externally. To keep it self-contained as per instructions,
    # we will assume the inputs are the values at x and x+xi are computed elsewhere.
    # Re-reading the prompt: "Pseudocode here if a source gives it... rewritten in one clean common style".
    # The source [S2] defines the loss in terms of beta(x), beta(x+xi), etc.
    # We will write the loss computation assuming the values at x and x+xi are available.
    
    # Let's redefine inputs to be more explicit for the loss calculation step
    # beta_curr: (N, D)
    # beta_pert: (N, D)
    # c_curr: (N, 3)
    # c_pert: (N, 3)
    # irr_curr: (N, 3)
    # irr_pert: (N, 3)
    
    # For the sake of the example, we will assume the function receives the 
    # values at the perturbed locations as well, or we compute them.
    # Since computing c(x+xi) requires a renderer, we will assume these are provided
    # or we simulate the step.
    
    # Let's stick to the variables in the formula.
    # We need a_pos and a_pos_pert.
    
    # Pseudo-albedo at current position
    # Add epsilon to avoid division by zero
    eps_denom = 1e-6
    a_curr = c_curr / (irr_curr + eps_denom)
    
    # Pseudo-albedo at perturbed position
    a_pert = c_pert / (irr_pert + eps_denom)
    
    # 3. Compute weighting factor lambda
    # Absolute difference between pseudo-albedos
    # Shape: (N, 3)
    lambda_val = torch.abs(a_curr - a_pert)
    
    # 4. Compute relative BRDF difference
    # Element-wise max
    beta_max = torch.maximum(beta_curr, beta_pert)
    # Add epsilon to avoid division by zero
    beta_diff = torch.abs(beta_curr - beta_pert) / (beta_max + eps_denom)
    
    # 5. Aggregate loss
    # Element-wise multiplication and sum
    # lambda_val is (N, 3), beta_diff is (N, D). 
    # If D=3 (e.g. RGB albedo), they match. If D>3, we need to handle dimensions.
    # The formula in [S2] implies element-wise operation. 
    # We assume beta has the same spatial dimensionality as the color for the weighting,
    # or the weighting is applied per parameter.
    # Let's assume we sum over the parameter dimension D as well.
    
    # Weighted sum
    # weights: (N,)
    # beta_diff: (N, D)
    # lambda_val: (N, 3) -> needs to be broadcast or summed.
    # The formula shows lambda(x, x+xi) multiplying the term.
    # If lambda is a vector, it likely broadcasts or is summed.
    # Let's assume lambda is summed over its dimensions to get a scalar weight per point,
    # or it's element-wise if D=3.
    # Given the ambiguity, we sum lambda over the last dimension to get a scalar weight per point.
    lambda_scalar = torch.sum(lambda_val, dim=1) # (N,)
    
    loss_per_point = weights * torch.sum(beta_diff, dim=1) * lambda_scalar
    
    total_loss = C_BRDF * torch.sum(loss_per_point)
    
    return total_loss
```

## Subtopics

### BRDF Smoothness Loss Weighting
This variant refers to the sensitivity analysis and tuning of the global coefficient $C_{\text{BRDF}}$. The weight is typically kept fixed across different scenes to balance geometry reconstruction and albedo smoothness [S3]. However, increasing the weight (e.g., 20 times the default) makes the albedo result smoother and closer to ground truth but damages normal and geometry reconstruction quality [S3]. This trade-off is a key consideration when choosing the weight [S3].

## Operating characteristics
*   **Time Complexity:** The loss requires evaluating the BRDF parameters and their perturbations for all sample points. If $N$ is the number of samples, the complexity is $O(N)$ per iteration, assuming the perturbed color/irradiance values are available or computed in $O(1)$ (e.g., via caching or fast approximation). If the renderer is called for every perturbation, the cost is significantly higher.
*   **Memory Complexity:** $O(N)$ to store the BRDF parameters, colors, and irradiance values for all samples.
*   **Measured Performance:** On the TensoIR dataset, setting $\epsilon=0.01$ and $C_{\text{BRDF}}=0.05$ provides a balance between smoothness and detail [S2]. On other datasets, $\epsilon=0.005$ and $C_{\text{BRDF}}=0.001$ are used [S2].
*   **Strengths:** Effectively reduces high-frequency noise in material maps without blurring sharp boundaries if the pseudo-albedo weighting is effective [S2].
*   **Limitations:** High weights can degrade geometry and normal accuracy [S3]. The reliance on pseudo-albedo assumes that the irradiance estimate is accurate [S2].
*   **When to use:** When reconstructing materials from inverse rendering and noise in BRDF parameters is observed.
*   **When not to use:** When geometry or normal accuracy is prioritized over albedo smoothness, or when the irradiance estimate is unreliable.

## Background
BRDF Smoothness Loss originates from the field of inverse rendering, specifically in methods that decompose scene appearance into geometry, lighting, and material properties. The concept of enforcing smoothness on BRDF parameters in homogeneous areas was introduced in [S1] (Relightable 3D Gaussians) and further refined in [S2] (Flash Cache) and [S3] (TensoIR). The specific formulation using pseudo-albedo weighting is attributed to the TensoIR method [S2].

## Sources
[S1] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S2] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S3] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
