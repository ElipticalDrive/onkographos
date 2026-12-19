# Volume Relaxation

Also called: Heuristic-based generalization, relaxed variant, relaxed volumetric version

## Overview
Volume Relaxation is a heuristic optimization strategy that relaxes the opaque surface assumption in challenging regions (e.g., sub-pixel structures, directional materials) to enable volumetric alpha blending, while retaining surface-like properties elsewhere [S1]. It distinguishes itself from standard surface reconstruction methods by dynamically switching between surface-like constraints and volumetric blending based on local loss metrics, thereby accommodating volumetric complexity where needed without degrading well-constrained areas [S1].

## How it works
Volume Relaxation modifies the training loss function to permit volumetric color blending for individual samples along a ray, while using a heuristic to prevent the entire scene from becoming volumetric [S1].

**Inputs and Outputs**
*   **Input:** Ray samples along a path ($\alpha_i$, $L_i$ for $i=1 \dots m$), target pixel color $L_{\text{target}}$, and an error metric $\ell$ [S1].
*   **Output:** Scalar ray loss $\mathcal{L}_{\text{ray}}^{\text{vol}}$ for gradient computation [S1].

**Data Structures**
The method operates on samples collected along a ray during the standard ray-marching pass [S1]. For each sample $i$ (where $i=1 \dots m$):
*   $\alpha_i$: Opacity of the $i$-th sample [S1].
*   $L_i$: Radiance (color) of the $i$-th sample [S1].
*   $T_{\text{prev}}$: Transmittance from the camera to sample $i$, calculated as $\prod_{j=1}^{i-1} (1 - \alpha_j)$ [S1].
*   $L_{\text{prev}}$: Accumulated color from prior samples, calculated as $\sum_{j=1}^{i-1} \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \right) \alpha_j L_j$ [S1].

**Numbered Steps**
1.  **Initial Surface Training:** Train the surface representation for 20,000 iterations using the standard radiance field loss [S1].
2.  **Ray Marching:** For each ray, evaluate the model at sample points to obtain $\alpha_i$ and $L_i$ [S1].
3.  **Calculate Goal Color:** Compute the modified target color $L_{\text{goal}}$ for the current sample $i$, which represents the color contribution required from sample $i$ and subsequent samples to match the pixel target, accounting for occlusion by prior samples [S1]:
    $$
    L_{\text{goal}} = \frac{L_{\text{target}} - L_{\text{prev}}}{T_{\text{prev}}} = \frac{L_{\text{target}} - \sum_{j=1}^{i-1} \left( \prod_{k=1}^{j-1} (1 - \alpha_k) \right) \alpha_j L_j}{\prod_{j=1}^{i-1} (1 - \alpha_j)}
    $$
4.  **Heuristic Check:** Compare the local loss without blending against the local loss with blending to determine if volumetric relaxation is beneficial [S1].
    *   Calculate unblended local loss: $\ell_{\text{unblended}} = \ell(L_i, L_{\text{goal}})$ [S1].
    *   Calculate blended local loss: $\ell_{\text{blended}} = \ell \left( \alpha_i L_i + (1 - \alpha_i) \mathbb{E}_{t > t_i} [L_t], L_{\text{goal}} \right)$, where $\mathbb{E}_{t > t_i} [L_t]$ is the expected radiance of subsequent samples [S1].
    *   If $\ell_{\text{unblended}} \leq \ell_{\text{blended}}$, use the unblended loss for this sample [S1]. Otherwise, use the blended loss [S1].
5.  **Compute Ray Loss:** Sum the weighted local losses for all samples $i=1 \dots m$ along the ray [S1]:
    $$
    \mathcal{L}_{\text{ray}}^{\text{vol}} = \sum_{i=1}^m \left[ \left( \prod_{k=1}^{i-1} (1 - \alpha_k) \right) \ell_{\text{selected}} \right]
    $$
    where $\ell_{\text{selected}}$ is either $\ell(L_i, L_{\text{goal}})$ or $\ell \left( \alpha_i L_i + (1 - \alpha_i) \mathbb{E}_{t > t_i} [L_t], L_{\text{goal}} \right)$ based on the heuristic in Step 4 [S1].
6.  **Backpropagation:** Compute gradients with respect to model parameters using $\mathcal{L}_{\text{ray}}^{\text{vol}}$ [S1].

**Pseudocode**
The following Python-like pseudocode implements the loss calculation for a single ray [S1]. It assumes pre-collected sample arrays and computes all intermediate values explicitly [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_relaxation_loss(alphas, Ls, L_target, loss_fn, eps=1e-6):
    """
    Computes the Volume Relaxation loss for a single ray.
    
    Args:
        alphas: Array of opacities [alpha_1, ..., alpha_m].
        Ls: Array of radiance colors [L_1, ..., L_m].
        L_target: Target pixel color.
        loss_fn: Function computing loss between two colors.
        eps: Numerical stability guard for division.
        
    Returns:
        Scalar loss value.
    """
    m = len(alphas)
    T_prev = [1.0] * m
    L_prev = [0.0] * m
    L_goal = [0.0] * m
    future_color = [0.0] * m
    
    # Forward pass: compute T_prev, L_prev, and L_goal
    for i in range(1, m):
        T_prev[i] = T_prev[i-1] * (1.0 - alphas[i-1])
        L_prev[i] = L_prev[i-1] + T_prev[i-1] * alphas[i-1] * Ls[i-1]
        
    for i in range(m):
        if T_prev[i] < eps:
            L_goal[i] = L_target  # Fallback when fully occluded [G]
        else:
            L_goal[i] = (L_target - L_prev[i]) / T_prev[i]
            
    # Backward pass: compute expected future radiance E[L_t] for each sample
    for i in range(m - 2, -1, -1):
        future_color[i] = alphas[i+1] * Ls[i+1] + (1.0 - alphas[i+1]) * future_color[i+1]
        
    total_loss = 0.0
    for i in range(m):
        # Blended color for sample i
        L_blended = alphas[i] * Ls[i] + (1.0 - alphas[i]) * future_color[i]
        
        # Heuristic selection
        loss_unblended = loss_fn(Ls[i], L_goal[i])
        loss_blended = loss_fn(L_blended, L_goal[i])
        
        local_loss = loss_unblended if loss_unblended <= loss_blended else loss_blended
        
        # Weight by transmittance from camera to sample i
        total_loss += T_prev[i] * local_loss
        
    return total_loss
```

**Parameters**
*   **Initial Surface Training Iterations:** 20,000 iterations are recommended before applying volume relaxation [S1].
*   **Heuristic Overhead:** The heuristic comparison introduces no additional overhead, as all necessary values are already available during the standard ray marching pass [S1].

**Edge Cases and Pitfalls**
*   **Over-Relaxation:** When used to refine a converged surface scene, the relaxed loss often converts the entire scene into a volumetric representation, even where the surface representation is visually adequate, because fitting colors in a volume reduces the loss more easily than on a surface [S1].
*   **Numerical Stability:** Division by transmittance $T_{\text{prev}}$ in $L_{\text{goal}}$ can become unstable if $T_{\text{prev}}$ approaches zero, requiring a guard condition [G].
*   **Expected Radiance:** The term $\mathbb{E}_{t > t_i} [L_t]$ requires an estimate of future samples, typically computed via a backward pass over the ray march [G].

## Operating characteristics
*   **Time Complexity:** The heuristic comparison introduces no additional overhead, as all necessary values ($\alpha_i, L_i, L_{\text{prev}}, T_{\text{prev}}$) are already available during the standard ray marching pass [S1].
*   **Memory Complexity:** No additional memory structures are required beyond those used for standard ray marching [S1].
*   **Performance:** Empirically, the relaxed loss performs well as a volume reconstruction algorithm [S1]. It converges at a rate comparable to NeRF in the Instant NGP codebase [S1].
*   **Strengths:** Retains surface-like properties in most areas while allowing volumetric blending in challenging regions (e.g., sub-pixel structures, directional materials) [S1].
*   **Limitations:** Can over-relax the scene into a full volume if not carefully initialized or if the scene is highly underconstrained [S1].
*   **When to Use:** Use when the scene contains sub-pixel structures or directional materials that a single opaque surface cannot accurately represent [S1].
*   **When Not to Use:** Avoid using it to refine a converged surface scene if the goal is to maintain a strict surface representation, as it may degrade the surface quality by converting it to volume [S1].

## Background
Volume Relaxation was proposed in the paper "Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss" [S1]. It is used in the Instant NGP and ZipNeRF codebases for novel view synthesis and geometry reconstruction experiments [S1]. The method is described as a heuristic-based generalization that is orthogonal to the core surface reconstruction algorithm and optional during training [S1].

## Sources
[S1] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
