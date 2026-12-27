# Radiance Surfaces Loss Reformulation

Also called: Dual-loss reformulation, Surface-based NeRF loss derivation

## Overview
The Radiance Surfaces Loss Reformulation transforms the stochastic background expectation loss of the Radiance Surfaces method into a form structurally identical to the standard NeRF volume rendering loss [S1]. This reformulation allows the method to be optimized using standard gradient descent while maintaining theoretical equivalence to the original stochastic formulation [S1]. It distinguishes itself from sibling methods by operating in scene space rather than image space, enabling background distributions to be tailored to regions of interest, such as using color-dependent occupancy to guide optimization away from incorrect surfaces [S1].

## How it works
The method reformulates the loss function to handle stochastic background sampling by detaching certain terms from the gradient computation, then algebraically combining terms to recover a standard differentiable form [S1].

**Inputs and Outputs**
*   **Inputs:** A set of sample points $t_i$ along a ray, with associated occupancy probabilities $\alpha_i$, predicted colors $L_i$, and target colors $L_{\text{target}}$ [S1]. The loss function $\boldsymbol{\ell}(L_i, L_{\text{target}})$ measures the discrepancy between predicted and target colors [S1].
*   **Outputs:** A differentiable loss value $\mathcal{L}$ and its gradients with respect to the network parameters (contained in $\alpha_i$ and $L_i$) [S1].

**Data Structures**
The implementation relies on standard per-ray arrays for sample depths $t_i$, occupancies $\alpha_i$, and colors $L_i$ [G]. No special data structures are required beyond those used for standard differentiable volume rendering [G].

**Derivation Steps**
The original loss function for Radiance Surfaces with a stochastic background is defined as [S1]:

$$ \mathcal{L} = \sum_{i=1}^m \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) \left( \alpha_i \boldsymbol{\ell}(L_i) + (1 - \alpha_i) \hat{\mathbb{E}}_{t > t_i}[\boldsymbol{\ell}(L_t)] \right) $$

where the background expectation term is [S1]:

$$ \hat{\mathbb{E}}_{t > t_i}[\boldsymbol{\ell}(L_t)] = \sum_{j=i+1}^m \left( \prod_{t=i+1}^{j-1} (1 - \alpha_t) \right) \alpha_j \boldsymbol{\ell}(L_j) $$

To make this differentiable and comparable to NeRF, the following steps are taken [S1]:

1.  **Detach Constants:** The weight term $\prod_{k=1}^{i-1} (1 - \alpha_k)$ and the background expectation $\hat{\mathbb{E}}_{t > t_i}[\boldsymbol{\ell}(L_t)]$ are treated as constants during optimization [S1]. They are detached from the gradient computation [S1]. We denote terms to be differentiated with an underline $\underline{\cdot}$ [S1].
2.  **Argmin Transformation:** The optimization problem is rewritten using $\text{argmin}$ to preserve the location of minima and derivatives, allowing the loss value to differ by a constant [S1].
3.  **Expansion:** The loss is expanded into three terms (a), (b), and (c) by distributing the weight and separating the foreground and background components [S1]:

    $$ \text{argmin} \sum_{i=1}^m \left[ \underbrace{\left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right)}_{\text{(a)}} \left( \underline{\alpha_i} \boldsymbol{\ell}(\underline{L_i}) + (1 - \underline{\alpha_i}) \hat{\mathbb{E}}_{t > t_i}[\boldsymbol{\ell}(L_t)] \right) \right] $$

    $$ = \text{argmin} \underbrace{\sum_{i=1}^m \underbrace{\left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right)}_{\text{(a)}} \alpha_i \boldsymbol{\ell}(\underline{L_i})}_{\text{(b)}} + \underbrace{\sum_{i=1}^m \underbrace{\left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right)}_{\text{(c)}} \left( (1 - \underline{\alpha_i}) \hat{\mathbb{E}}_{t > t_i}[\boldsymbol{\ell}(L_t)] \right)}_{\text{(c)}} $$

4.  **Reorder Background Term (c):** The background expectation is substituted back into term (c), creating a double summation [S1]. The indices are reordered to swap $i$ and $j$ [S1]:

    $$ (c) = \sum_{i=1}^m \sum_{j=i+1}^m \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) (1 - \underline{\alpha_i}) \left( \prod_{t=i+1}^{j-1} (1 - \alpha_t) \right) \alpha_j \boldsymbol{\ell}(L_j) $$

    Renaming indices $i \leftrightarrow j$ yields [S1]:

    $$ (c) = \sum_{i=1}^m \sum_{j=1}^{i-1} \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \right) (1 - \underline{\alpha_j}) \left( \prod_{t=j+1}^{i-1} (1 - \alpha_t) \right) \alpha_i \boldsymbol{\ell}(L_i) $$

5.  **Combine Terms (b) and (c):** Term (b) and the transformed term (c) are combined [S1]. Through algebraic simplification involving the product rule, the sum of (b) and (c) reduces to a single term plus a constant $c_1$ [S1]:

    $$ (b) + (c) = \sum_{i=1}^m \left( \prod_{k=1}^{i-1} (1 - \underline{\alpha}_k) \underline{\alpha}_i \boldsymbol{\ell}(\underline{L_i}) \right) + c_1 $$

6.  **Final Loss:** Substituting this back into the argmin expression, the constant $c_1$ is dropped, resulting in the final differentiable loss [S1]:

    $$ \mathcal{L}_{\text{reformulated}} = \sum_{i=1}^m \left( \prod_{k=1}^{i-1} (1 - \underline{\alpha}_k) \right) \underline{\alpha}_i \boldsymbol{\ell}(\underline{L_i}) $$

    This final form is identical to the standard NeRF loss, allowing the use of standard optimizers [S1].

**Parameters**
*   **Color-dependent background scaling ($c$):** In the color-dependent background distribution variant, the occupancy is modified as $\alpha' = \frac{\alpha}{1 + c \boldsymbol{\ell}(L_p, L_{\text{target}})}$ [S1]. The constant $c$ is set to 16 in experiments [S1].

**Edge Cases and Pitfalls**
*   **Instant NGP Performance:** The Instant NGP codebase targets a fixed sample size per iteration (default $2^{18}$) [S1]. Because the Radiance Surfaces method typically requires fewer samples per ray to converge, the system spawns more rays to meet the budget [S1]. This increases overhead and causes slowdowns compared to standard NeRF, although the method itself is theoretically efficient [S1].
*   **Gradient Detachment:** It is critical to detach the weight term and background expectation during the initial derivation steps to avoid incorrect gradients [S1]. The final reformulated loss assumes all variables are differentiable, but the derivation relies on the constant nature of the background term during the combination step [S1].

## Operating characteristics
*   **Time Complexity:** Linear in the number of samples $m$ per ray, same as standard NeRF [S1].
*   **Memory Complexity:** Linear in the number of samples, requiring storage for $\alpha_i$, $L_i$, and transmittance products [S1].
*   **Performance:** Theoretically at least as fast as NeRF [S1]. However, in practice, implementations like Instant NGP may run slower due to increased ray spawning overhead when fewer samples per ray are needed [S1].
*   **Strengths:** Enables direct comparison with NeRF; allows scene-space optimization strategies like color-dependent background distributions to guide optimization away from incorrect surfaces [S1].
*   **Limitations:** Implementation-specific slowdowns in fixed-budget renderers; requires careful handling of gradient detachment during derivation [S1].

## Background
The Radiance Surfaces method was introduced by Müller et al. in 2022 [S1]. It was implemented in the Instant NGP codebase and later in ZipNeRF [S1]. The reformulation was developed to demonstrate that the surface-based loss could be optimized with the same efficiency and simplicity as the volume-based NeRF loss, while offering the flexibility of scene-space optimization [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
