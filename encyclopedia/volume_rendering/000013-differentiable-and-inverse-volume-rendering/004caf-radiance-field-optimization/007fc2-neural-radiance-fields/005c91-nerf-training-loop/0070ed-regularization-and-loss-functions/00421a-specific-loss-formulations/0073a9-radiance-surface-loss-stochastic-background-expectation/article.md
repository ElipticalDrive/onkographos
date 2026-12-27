# Radiance Surface Loss (Stochastic Background Expectation)

Also called: Appendix A loss, NeRF-form loss

## Overview
Radiance Surface Loss computes the expected local rendering loss at a candidate point by analytically integrating over a probability distribution of background surfaces located behind it, thereby avoiding the computational inefficiency of naive stochastic sampling of perturbed backgrounds [S1]. It differs from standard NeRF losses by treating the background color as an expectation over all possible background surfaces rather than a fixed value or a single sampled instance, providing an efficient, non-local perturbation formulation that retains the structural simplicity of the NeRF loss function [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $m$ sample points $\{p_i\}_{i=1}^m$ along a ray, where each point $p_i$ is at distance $t_i$ [S1]. For each point, the network provides occupancy $\alpha_i$ (probability of absorption) and color $L_i$ [S1]. A target image color $L_{\text{target}}$ is available for loss computation [S1]. The background surface probability density function is denoted $f_b(t)$ [S1].
*   **Outputs:** The scalar ray loss $\mathcal{L}_{\text{ray}}$ [S1].

**Data Structures**
*   **Sample Points:** An array of size $m$ containing distances $t_i$, occupancies $\alpha_i$, and colors $L_i$ [S1].
*   **Occupancy:** $\alpha_i \in [0, 1]$, representing the probability that the surface exists at $t_i$. In the discrete NeRF formulation, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, where $\sigma_i$ is the density and $\delta_i$ is the distance to the next sample [G].
*   **Transmittance:** The accumulated transmittance up to sample $i$ is $T_i = \prod_{k=1}^{i-1} (1 - \alpha_k)$ [G].

**Formulas**
The continuous expectation of the loss at a candidate position $p$ at distance $t_p$ is derived by integrating over the background surface distribution $f_b(t)$ [S1]:

$$ \mathbb{E}[\mathcal{L}(p)] = \left( 1 - \int_0^{t_p} f_b(t) dt \right) \left( \alpha_p \ell(L_p) + (1 - \alpha_p) \mathbb{E}_{t > t_p}[\ell(L_t)] \right) $$

where:
*   $\ell(L_p)$ is the local color error metric (e.g., $\|L_p - L_{\text{target}}\|^2$) [S1].
*   $\mathbb{E}_{t > t_p}[\ell(L_t)]$ is the expected loss of surfaces located behind $p$ [S1].
*   The term $\left( 1 - \int_0^{t_p} f_b(t) dt \right)$ represents the weight, i.e., the probability that the background surface is located behind $p$ [S1].

In the discrete case with $m$ samples, assuming a free-flight background distribution, the total ray loss is the sum of expectations for all samples [S1]:

$$ \mathcal{L}_{\text{ray}} = \sum_{i=1}^m \left[ \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) \left( \alpha_i \ell(L_i) + (1 - \alpha_i) \hat{\mathbb{E}}_{t > t_i}[\ell(L_t)] \right) \right] $$

The discrete background expectation $\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ is computed as a weighted sum over all future samples $j > i$ [S1]:

$$ \hat{\mathbb{E}}_{t > t_i}[\ell(L_t)] = \sum_{j=i+1}^m \left( \prod_{t=i+1}^{j-1} (1 - \alpha_t) \right) \alpha_j \ell(L_j) $$

**Parameters**
*   $m$: Number of sample points per ray. Typical values depend on the sampling strategy (e.g., uniform or importance sampling) but are not explicitly fixed in the source [S1].
*   $\ell(\cdot)$: Color error metric. Typically Mean Squared Error (MSE) or L1 loss [S1].

**Steps**
1.  **Sample Points:** For each ray, sample $m$ points $p_i$ at distances $t_i$. Query the neural network for occupancy $\alpha_i$ and color $L_i$ at each point [S1].
2.  **Compute Local Loss:** Calculate the local loss $\ell(L_i)$ for each sample against the target image color [S1].
3.  **Compute Background Expectation:** For each sample $i$, compute the discrete background expectation $\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ by summing over all future samples $j > i$, weighted by the transmittance product $\prod_{t=i+1}^{j-1} (1 - \alpha_t)$ [S1].
4.  **Compute Ray Loss:** For each sample $i$, compute the weighted candidate term:
    *   Weight: $W_i = \prod_{k=1}^{i-1} (1 - \alpha_k)$ [S1].
    *   Candidate Term: $C_i = \alpha_i \ell(L_i) + (1 - \alpha_i) \hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ [S1].
    *   Contribution: $W_i \times C_i$.
    Sum these contributions for $i=1$ to $m$ to get $\mathcal{L}_{\text{ray}}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radiance_surface_loss(occupancies, colors, target_colors):
    """
    Computes the Radiance Surface Loss for a single ray.
    
    Args:
        occupancies: list of m floats (alpha_i), 0-based index i.
        colors: list of m vectors (L_i), 0-based index i.
        target_colors: vector (L_target).
        
    Returns:
        Scalar loss value.
    """
    m = len(occupancies)
    
    # Step 2: Compute local loss for each sample
    # l(L_i) = ||L_i - L_target||^2
    local_losses = [sum((c - t) ** 2 for c, t in zip(colors[i], target_colors)) for i in range(m)]
    
    # Step 3: Compute discrete background expectation for each i
    # Formula (1-based): E_i = sum_{j=i+1}^{m} (prod_{t=i+1}^{j-1} (1 - alpha_t)) * alpha_j * l(L_j)
    # Recurrence (0-based): bg_expectations[i] = alpha_{i+1} * l(L_{i+1}) + (1 - alpha_{i+1}) * bg_expectations[i+1]
    # Base case: bg_expectations[m-1] = 0 (empty sum for the last sample)
    bg_expectations = [0.0] * m
    for i in range(m - 2, -1, -1):
        next_alpha = occupancies[i + 1]
        next_loss = local_losses[i + 1]
        bg_expectations[i] = next_alpha * next_loss + (1.0 - next_alpha) * bg_expectations[i + 1]
        
    # Step 4: Compute Ray Loss
    # Formula (1-based): L_ray = sum_{i=1}^{m} [ T_i * (alpha_i * l(L_i) + (1 - alpha_i) * E_i) ]
    # where T_i = prod_{k=1}^{i-1} (1 - alpha_k)
    # 0-based transmittance: T[0] = 1.0; T[i] = T[i-1] * (1 - alpha_{i-1})
    transmittances = [1.0] * m
    for i in range(1, m):
        transmittances[i] = transmittances[i - 1] * (1.0 - occupancies[i - 1])
        
    # Compute candidate term
    candidate_terms = [occupancies[i] * local_losses[i] + (1.0 - occupancies[i]) * bg_expectations[i] for i in range(m)]
    
    # Final loss
    ray_loss = sum(transmittances[i] * candidate_terms[i] for i in range(m))
    
    return ray_loss
```

**Edge Cases and Pitfalls**
*   **Gradient Detachment:** The weight term $\left( 1 - \int_0^{t_p} f_b(t) dt \right)$ and the background expectation $\mathbb{E}_{t > t_p}[\ell(L_t)]$ must be detached from the computational graph (treated as constants) during backpropagation to avoid altering the loss landscape [S1]. In the discrete case, this means detaching `transmittances` and `bg_expectations` before multiplying with the candidate terms if the goal is to only differentiate through the candidate's own occupancy and color [S1].
*   **Precision:** The product of many $(1 - \alpha_k)$ terms can lead to numerical underflow if $\alpha_k$ are small but numerous [G].
*   **Boundary Conditions:** For the final sample $i=m$, the summation range $j > m$ is empty, yielding a background expectation of 0 [S1].

## Operating characteristics
*   **Time Complexity:** $O(m^2)$ if computed naively for each sample, but can be optimized to $O(m)$ using the backward recurrence relation for the background expectation [S1].
*   **Memory Complexity:** $O(m)$ to store occupancies, colors, local losses, and background expectations [S1].
*   **Strengths:** Avoids the inefficiency of naive stochastic background sampling by analytically integrating over all possible background surfaces [S1]. Provides a non-local perturbation formulation that is structurally similar to the standard NeRF loss [S1].
*   **Limitations:** Requires computing the background expectation for each sample, which adds computational overhead compared to standard NeRF loss [S1]. The assumption of a free-flight background distribution may not hold for all scenes [S1].
*   **When to Use:** When optimizing surface representations where the background is uncertain or needs to be regularized against a distribution of possible backgrounds [S1].
*   **When Not to Use:** When computational efficiency is paramount and the background is well-known or fixed [S1].

## Background
The Radiance Surface Loss was introduced in the paper "Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss" [S1]. It addresses the limitations of naive stochastic background sampling in differentiable volume rendering by providing an analytic expectation over background surfaces [S1]. The method is derived in Appendix A of the source paper [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
