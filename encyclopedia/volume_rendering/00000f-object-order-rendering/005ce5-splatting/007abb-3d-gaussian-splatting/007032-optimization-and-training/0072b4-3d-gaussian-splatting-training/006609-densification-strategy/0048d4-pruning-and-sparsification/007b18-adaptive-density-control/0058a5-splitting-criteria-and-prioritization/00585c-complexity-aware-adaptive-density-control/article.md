# Complexity-Aware Adaptive Density Control

Also called: Complexity-Aware Density Control, Complexity-Aware Level of Details, Complexity-Guided Relocation

## Overview
Complexity-Aware Adaptive Density Control manages the density and distribution of 3D Gaussian primitives during training by using image complexity as a surrogate for reconstruction error [S1, unofficial]. It addresses the limitation of standard opacity-based scoring, which fails to distinguish between regions that are difficult to reconstruct and those that are simple but have low opacity [S1, unofficial]. By integrating a complexity field into the importance scoring and relocation probability, the method biases densification towards complex regions while preserving large primitives in simple areas, enabling efficient continuous level-of-detail support [S1, unofficial].

## How it works
The method operates by maintaining a per-Gaussian complexity value, updating it online during training, and using it to modulate two key decisions: where to spawn new primitives (relocation) and which primitives to keep under a budget (importance scoring) [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Set of 3D Gaussians $\mathcal{G} = \{g_j\}$, where each $g_j$ has mean $\mu_j$, opacity $\alpha_j$, scale $s(g_j)$, and covariance [S1, unofficial].
    *   Current view $\Pi_i$ [S1, unofficial].
    *   Training budget factor $\tau \in (0, 1]$, where $\tau=1$ is full capacity and $\tau<1$ is a sparse budget [S1, unofficial].
    *   Hyperparameters: EMA learning rate $\eta \in (0, 1]$, scalar weight $\lambda = 2$, complexity dropout probability $\delta = 0.2$ [S1, unofficial].
*   **Outputs:**
    *   Updated complexity values $C_j$ for each Gaussian [S1, unofficial].
    *   A subset of Gaussians selected for retention or splitting based on the importance score $S(g_j)$ [S1, unofficial].

### Data Structures
*   **Complexity Field:** Each Gaussian $g_j$ stores a scalar $C_j \in \mathbb{R}$ representing its accumulated image complexity, initialized to 0 [G].
*   **Complexity Map:** A 2D image $C_i^{2D}(u)$ computed for the current view $i$ using delentropy [S1, unofficial]. This map represents the local spatial frequency or complexity at pixel $u$ [S1, unofficial].

### Steps

1.  **Render and Project:**
    Render the current view $\Pi_i$ using the current set of Gaussians [S1, unofficial]. Identify the set of contributing Gaussians $\mathcal{G}_i \subset \mathcal{G}$ (those whose splats overlap with the image plane) [S1, unofficial]. Project their 3D means $\mu_j$ into the 2D image plane to get coordinates $\pi_i(\mu_j)$ [S1, unofficial].

2.  **Update Complexity (Online EMA):**
    For each contributing Gaussian $g_j \in \mathcal{G}_i$, update its complexity $C_j$ using an exponential moving average of the complexity map value at its projected center [S1, unofficial]:
    $$
    C_j \leftarrow (1 - \eta) C_j + \eta C_i^{2D}(\pi_i(\mu_j))
    $$
    Only particles whose centers project within the current view’s frustum are updated [S1, unofficial]. Over the course of training, each particle’s $C_j$ converges to the multi-view average complexity [S1, unofficial].

3.  **Normalize Complexity:**
    Compute the min-max normalized complexity $\tilde{C}_j$ for each Gaussian, mapping $C_j$ to the range $[0, 1]$ [S1, unofficial].

4.  **Compute Importance Score (LoD-aware):**
    Calculate the importance score $S(g_j)$ for each Gaussian to determine retention under a budget $\tau < 1$ [S1, unofficial]:
    $$
    S(g_j) = \alpha_j + \lambda \cdot \frac{s(g_j)}{\exp(\tilde{C}_j)}
    $$
    where:
    *   $\alpha_j$ is the opacity [S1, unofficial].
    *   $s(g_j)$ is the max-normalized scale of the Gaussian (representing spatial footprint) [S1, unofficial].
    *   $\tilde{C}_j$ is the normalized complexity [S1, unofficial].
    *   $\lambda = 2$ is a fixed scalar weight [S1, unofficial].

    In high-complexity regions ($\tilde{C}_j \to 1$), $\exp(\tilde{C}_j)$ attenuates the scale term, reducing the score toward opacity to avoid preference for large, potentially blurring primitives [S1, unofficial]. In low-complexity regions ($\tilde{C}_j \to 0$), $\exp(\tilde{C}_j) \to 1$, restoring weight to large primitives that efficiently cover simple areas despite moderate opacity [S1, unofficial].

5.  **Sample Relocation Destinations (Densification):**
    When densification is triggered (e.g., based on gradient magnitude or opacity thresholds from the parent method), select a source Gaussian $g_j$ to split [S1, unofficial]. The probability of selecting $g_j$ as a relocation candidate is [S1, unofficial]:
    $$
    p(g_j) = \alpha_j \cdot \exp(\tilde{C}_j)
    $$
    To prevent collapse onto fixed complex regions, apply complexity dropout: with probability $\delta = 0.2$, set $\tilde{C}_j = 0$ before computing $p(g_j)$, effectively scoring that candidate by opacity alone [S1, unofficial].

6.  **Training Objective:**
    The total loss combines the standard photometric loss and a variance loss to ensure uniform degradation across LoDs [S1, unofficial]:
    $$
    \text{Total Loss} = \text{Average}(L_{L1} + L_{D-SSIM}) + \lambda_{var} L_{var}
    $$
    The variance loss minimizes the spatial variance of the reconstruction error residuals between full-capacity ($\tau=1$) and budgeted ($\tau<1$) renders [S1, unofficial]:
    $$
    \Delta_i = E(I_i^{full}) - E(I_i^{\tau})
    $$
    $$
    L_{var} = \text{Var}_{u \in \Omega} \Delta_i(u)
    $$
    where $E(I)$ is the reconstruction error at pixel $u$, and $\Omega$ is the image domain [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def update_complexity(gaussians, view, complexity_map, eta):
    """
    Update the complexity field C_j for Gaussians contributing to the current view.
    Args:
        gaussians: List of Gaussian objects with attributes .mu (3D mean), .C (scalar complexity).
        view: Camera object with method .project(mu) returning 2D image coordinates (x, y).
        complexity_map: 2D numpy array of shape (H, W) containing C_i^2D(u). Computed via delentropy [S1, unofficial].
        eta: Float, EMA learning rate.
    Returns:
        None (updates gaussians in place).
    """
    H, W = complexity_map.shape
    for g in gaussians:
        u_2d = view.project(g.mu)
        x, y = u_2d[0], u_2d[1]
        if 0 <= x < W and 0 <= y < H:
            c_val = complexity_map[int(y), int(x)]
            g.C = (1 - eta) * g.C + eta * c_val

def normalize_complexity(gaussians):
    """
    Min-max normalize complexity values across all Gaussians to [0, 1].
    Args:
        gaussians: List of Gaussian objects with attribute .C.
    Returns:
        None (updates gaussians in place with .C_norm).
    """
    if not gaussians:
        return
    complexities = [g.C for g in gaussians]
    c_min, c_max = min(complexities), max(complexities)
    if c_max == c_min:
        for g in gaussians:
            g.C_norm = 0.0
    else:
        for g in gaussians:
            g.C_norm = (g.C - c_min) / (c_max - c_min)

def compute_importance_score(g, lambda_weight=2.0):
    """
    Compute the importance score S(g_j) for a Gaussian.
    Args:
        g: Gaussian object with attributes .alpha, .scale, .C_norm.
        lambda_weight: Float, scalar weight for scale term.
    Returns:
        Float, importance score.
    """
    return g.alpha + lambda_weight * (g.scale / np.exp(g.C_norm))

def sample_relocation_candidate(gaussians, dropout_prob=0.2):
    """
    Sample a Gaussian for relocation/splitting based on complexity-aware probability.
    Args:
        gaussians: List of Gaussian objects with attributes .alpha, .C_norm.
        dropout_prob: Float, probability of dropping complexity (setting C_norm to 0).
    Returns:
        Gaussian object, the selected candidate.
    """
    if not gaussians:
        return None
    weights = []
    for g in gaussians:
        c_norm = g.C_norm
        if np.random.rand() < dropout_prob:
            c_norm = 0.0
        weights.append(g.alpha * np.exp(c_norm))
    total_weight = sum(weights)
    if total_weight == 0:
        return np.random.choice(gaussians)
    probs = [w / total_weight for w in weights]
    selected_idx = np.random.choice(len(gaussians), p=probs)
    return gaussians[selected_idx]

def compute_variance_loss(full_render, budgeted_render):
    """
    Compute the spatial variance of reconstruction error residuals.
    Args:
        full_render: 2D array of reconstruction errors E(I^full) at each pixel.
        budgeted_render: 2D array of reconstruction errors E(I^tau) at each pixel.
    Returns:
        Float, variance of the residual map.
    """
    residual = full_render - budgeted_render
    return np.var(residual)
```

### Parameters and Edge Cases
*   **$\eta$ (EMA Learning Rate):** Learning rate for the exponential moving average update [S1, unofficial].
*   **$\lambda$ (Scale Weight):** Fixed at 2 [S1, unofficial].
*   **$\delta$ (Dropout Probability):** Fixed at 0.2 [S1, unofficial].
*   **Complexity Map Computation:** The method relies on delentropy to compute $C_i^{2D}(u)$ [S1, unofficial]. The exact delentropy algorithm is not given in the sources.
*   **Normalization:** Min-max normalization of $C_j$ is required for $\tilde{C}_j \in [0, 1]$ [S1, unofficial].
*   **Frustum Culling:** Only Gaussians projecting within the current view’s frustum update their complexity to avoid stale data [S1, unofficial].
*   **Degenerate Normalization:** When all complexity values are identical, the normalized complexity is set to 0.0 to prevent division by zero in the importance score [G].

## Operating characteristics
*   **Time Complexity:** The complexity update and importance score computations are $O(N)$ per view, where $N$ is the number of contributing Gaussians [S1, unofficial].
*   **Memory Complexity:** Requires storing an additional scalar $C_j$ per Gaussian, increasing memory usage by $O(N)$ [S1, unofficial].
*   **Performance:** Achieves better quality at lower LoD budgets (e.g., 10%, 1%) compared to baselines like OctreeGS and FlexGS, while maintaining comparable quality at full capacity (100%) [S1, unofficial]. Provides uniform degradation across LoDs due to the variance loss term [S1, unofficial].
*   **Strengths:**
    *   Avoids over-reliance on opacity, which misleads densification in unresolved regions [S1, unofficial].
    *   Enables continuous LoD support by balancing opacity, scale, and complexity [S1, unofficial].
    *   Prevents collapse onto fixed complex regions via dropout [S1, unofficial].
*   **Limitations:**
    *   Requires computing the complexity map for each view, adding computational overhead [S1, unofficial].
    *   Requires tracking global min/max complexity for normalization [S1, unofficial].
    *   Performance varies across LoDs, requiring careful tuning of $\tau$ [S1, unofficial].

## Background
Complexity-Aware Adaptive Density Control was introduced in the paper "KoalaGS: Complexity-Aware Continuous Level of Detail for Gaussian Splatting" [S1, unofficial]. The method addresses the limitations of standard 3D Gaussian Splatting (3DGS) and its variants (e.g., 3DGS-MCMC, LightGaussian) which rely on opacity as a proxy for reconstruction error [S1, unofficial]. The authors observed that opacity-based methods fail to distinguish between high-error complex regions and low-opacity simple regions, leading to inefficient primitive distribution [S1, unofficial]. By using image complexity as a surrogate for error, the method biases densification towards areas that need more detail, while preserving large primitives in simple areas for efficiency [S1, unofficial]. The method also introduces a variance loss to ensure uniform degradation across different level-of-detail settings [S1, unofficial].

## Sources
[S1] KoalaGS: Complexity-Aware Continuous Level of Detail for Gaussian Splatting, https://arxiv.org/abs/2610.28615, fetched 2026-10-26 (unofficial)
