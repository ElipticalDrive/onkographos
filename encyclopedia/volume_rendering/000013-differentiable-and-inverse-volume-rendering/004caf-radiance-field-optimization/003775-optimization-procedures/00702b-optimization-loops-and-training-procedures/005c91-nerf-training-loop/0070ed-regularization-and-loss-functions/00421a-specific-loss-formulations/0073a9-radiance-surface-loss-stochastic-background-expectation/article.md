# Radiance Surface Loss (Stochastic Background Expectation)

Also called: Appendix A loss, NeRF-form loss

## Overview
Radiance Surface Loss computes the expected local rendering loss at a candidate point by analytically integrating over a probability distribution of background surfaces located behind it, rather than relying on naive stochastic sampling of perturbed backgrounds [S1]. This method provides an efficient, non-local perturbation formulation that maintains the structural simplicity of standard NeRF loss functions while accounting for uncertainty in the scene geometry behind the sampled points [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $m$ sample points $\{p_i\}_{i=1}^m$ along a ray, where each point $p_i$ is at distance $t_i$ [S1].
*   For each point, the occupancy $\alpha_i$ and color $L_i$ are queried from the radiance field [S1].
*   A target image color $L_{\text{target}}$ is provided for loss computation [S1].
*   The background surface probability density function $f_b(t)$ is assumed to be a free-flight distribution where $\int_0^{t_{\max}} f_b(t) dt = 1$ [S1].
*   **Outputs:** The total ray loss $\mathcal{L}_{\text{ray}}$, which is the sum of expected local losses for all candidates along the ray [S1].

**Data Structures**
*   **Samples:** An array of size $m$ containing tuples $(t_i, \alpha_i, L_i)$ [S1].
*   **Loss Function:** A differentiable metric $\ell(L)$, typically the mean squared error or L1 distance between the rendered color $L$ and the target color $L_{\text{target}}$ [S1].

**Mathematical Derivation**
The continuous expectation of the loss at a candidate position $p$ at distance $t_p$ is derived by integrating the local loss over the background distribution $f_b(t)$ for all $t > t_p$ [S1]:

$$
\mathbb{E}[\mathcal{L}(p)] = \int_{t_p}^{t_{\max}} (\alpha_p \ell(L_p) + (1 - \alpha_p) \ell(L_t)) f_b(t) dt
$$

This integral separates into two terms [S1]:

$$
\mathbb{E}[\mathcal{L}(p)] = \left( 1 - \int_0^{t_p} f_b(t) dt \right) \alpha_p \ell(L_p) + (1 - \alpha_p) \int_{t_p}^{t_{\max}} \ell(L_t) f_b(t) dt
$$

Defining $\mathbb{E}_{t > t_p}[\ell(L_t)]$ as the expected error of surfaces behind $p$, the equation is factored into a weight term and a candidate term [S1]:

$$
\mathbb{E}[\mathcal{L}(p)] = \underbrace{\left( 1 - \int_0^{t_p} f_b(t) dt \right)}_{\text{weight}} \underbrace{\left( \alpha_p \ell(L_p) + (1 - \alpha_p) \mathbb{E}_{t > t_p}[\ell(L_t)] \right)}_{\text{candidate}}
$$

The weight term represents the probability that the background surface is located behind the candidate $p$ [S1]. The candidate term combines the direct loss at $p$ with the expected loss of the background if $p$ is transparent [S1].

**Discrete Implementation**
In practice, the ray is discretized into $m$ samples [S1]. The continuous integrals are replaced by discrete sums [S1]. The total ray loss is the sum of expected losses for all $m$ points [S1]:

$$
\mathcal{L}_{\text{ray}} = \sum_{i=1}^m \left[ \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) (\alpha_i \ell(L_i) + (1 - \alpha_i) \hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]) \right]
$$

where the discrete background expectation $\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ is computed as [S1]:

$$
\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)] = \sum_{j=i+1}^m \left( \prod_{t=i+1}^{j-1} (1 - \alpha_t) \right) \alpha_j \ell(L_j)
$$

Here, the product term $\prod_{t=i+1}^{j-1} (1 - \alpha_t)$ represents the transmittance from sample $i+1$ to $j-1$, ensuring that the background expectation accounts for occlusion by intermediate samples [S1].

**Algorithm Steps**
1.  **Sample Points:** For each ray, sample $m$ points $p_i$ at distances $t_i$ [S1].
2.  Query the radiance field to obtain occupancy $\alpha_i$ and color $L_i$ for each point [S1].
3.  **Compute Local Losses:** Calculate the local loss $\ell(L_i)$ for each sample against the target image color [S1].
4.  **Compute Background Expectations:** For each sample $i$, compute the discrete background expectation $\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ by summing over all future samples $j > i$ [S1].
5.  The contribution of each future sample $j$ is weighted by the transmittance from $i+1$ to $j-1$ and the occupancy at $j$ [S1].
6.  **Compute Ray Loss:** Sum the weighted expected losses for all samples $i=1$ to $m$ [S1].
7.  The weight for sample $i$ is the accumulated transmittance from the ray origin to $i-1$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radiance_surface_loss(samples, target_colors):
    """
    samples: list of tuples (alpha, color) for m points along a ray.
    target_colors: list of target colors for the ray.
    Returns: scalar loss value.
    """
    def mse(a, b):
        return ((a - b) ** 2).sum()

    m = len(samples)
    local_losses = [mse(s[1], t) for s, t in zip(samples, target_colors)]
    
    # bg_expectations[i] stores E[l(L_t)] for t > t_i
    bg_expectations = [0.0] * m
    
    # Compute expectations in reverse order for O(m) complexity
    bg_exp = 0.0
    for i in range(m - 2, -1, -1):
        alpha_next = samples[i + 1][0]
        loss_next = local_losses[i + 1]
        # Recurrence: E_i = alpha_{i+1}*l_{i+1} + (1-alpha_{i+1})*E_{i+1}
        bg_exp = alpha_next * loss_next + (1.0 - alpha_next) * bg_exp
        bg_expectations[i] = bg_exp

    # Compute total ray loss
    total_loss = 0.0
    acc_trans = 1.0
    for i in range(m):
        alpha_i = samples[i][0]
        
        # Weight term: accumulated transmittance from origin to i-1
        weight = acc_trans
        
        # Candidate term: direct loss + expected background loss
        candidate_term = (alpha_i * local_losses[i]) + \
                         ((1.0 - alpha_i) * bg_expectations[i])
        
        total_loss += weight * candidate_term
        
        # Update accumulated transmittance for next sample
        acc_trans *= (1.0 - alpha_i)
        
    return total_loss
```

**Parameters and Edge Cases**
*   **Number of samples ($m$):** Determines the resolution of the ray discretization [S1].
*   **Detached Gradients:** The weight term $\prod_{k=1}^{i-1} (1 - \alpha_k)$ and the background expectation $\hat{\mathbb{E}}_{t > t_i}[\ell(L_t)]$ must be detached from the computational graph during backpropagation [S1].
*   They are treated as constants to avoid altering the loss landscape [S1].
*   **Boundary Conditions:** For the last sample $i=m-1$, the background expectation is zero because there are no future samples [S1].

## Operating characteristics
*   **Complexity:** The computation of the background expectation for each sample $i$ requires iterating over all subsequent samples $j > i$, leading to an $O(m^2)$ complexity per ray [S1].
*   This can be optimized to $O(m)$ by computing the expectation in reverse order and maintaining a running sum, as shown in the pseudocode [G].
*   **Memory:** Requires storing $O(m)$ local losses and background expectations [G].
*   **Strengths:** Avoids the inefficiency of naive stochastic background sampling by analytically integrating over all possible backgrounds [S1].
*   It provides a stable, non-local perturbation that is structurally similar to standard NeRF loss, making it easy to integrate into existing pipelines [S1].
*   **Limitations:** The $O(m^2)$ naive implementation is computationally expensive for large $m$ [S1].

## Background
The Radiance Surface Loss was introduced in the paper "Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss" [S1]. It addresses the limitations of naive stochastic background sampling in differentiable volume rendering by providing an analytic expectation over background surfaces [S1]. The method is derived in Appendix A of the source paper, where it is referred to as the "NeRF-form" loss due to its structural similarity to the original NeRF loss function [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
