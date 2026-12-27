# Rate-Adaptive Visual Encoding (RAVE)

Also called: Rate-Adaptive Gaussian Splatting

## Overview
Rate-Adaptive Visual Encoding (RAVE) is a compression framework for 3D Gaussian Splatting (3DGS) that enables continuous interpolation between predefined compression rates without requiring retraining [S1]. Unlike methods that operate at fixed rates or require separate training runs for each bitrate, RAVE generates a smooth, continuous rate-distortion curve from a single trained model by using local context-aware gradient ranking and stochastic mask sampling during fine-tuning [S1].

## How it works
RAVE operates in two phases: hierarchy construction via gradient-based selection and quantization-aware fine-tuning [S1]. The method relies on a hierarchy of Gaussian subsets defined by anchor points, allowing dynamic adaptation to bandwidth constraints at inference time [S1].

### Inputs and Outputs
*   **Input:** A pre-trained 3DGS model (typically using Scaffold-GS as the backbone [S1]), a training dataset, and a target rate $R_{\text{target}}$ at inference [S1].
*   **Output:** A subset of Gaussians $\mathcal{G}_{\text{target}}$ and their compressed parameters, ready for rendering or transmission [S1].

### Data Structures
The core data structure is a hierarchy of Gaussian sets defined by $L$ anchor levels [S1].
*   $\mathcal{G}_l$: The set of Gaussians included up to anchor level $l$. Formally, $\mathcal{G}_l = \bigcup_{i=1}^l \mathcal{C}_i$, where $\mathcal{C}_i$ is the context (set of new Gaussians) added at level $i$ [S1].
*   $\mathcal{C}_{l+1}$: The local context containing Gaussians introduced to move from anchor $l$ to $l+1$. This set is used for gradient ranking at level $l$ [S1].
*   Gradient Scores: A precomputed importance score for each Gaussian in the context, derived from the gradient of the rendering loss with respect to Gaussian parameters $\theta$ [S1].

### Parameters
*   $L$: The number of fixed rate-distortion anchor points. Not given in the sources.
*   $\lambda$: Hyperparameter controlling the ratio between L1 and SSIM losses. Typical value: 0.2 [S1].

### Steps

1.  **Hierarchy Construction (Pre-training/Fine-tuning Setup):**
    *   Start with a pre-trained 3DGS model [S1].
    *   Define $L$ anchor levels. The hierarchy is built by defining a rate delta $\Delta\mathcal{R}$ that translates to a fraction of Gaussians to be added or removed between anchors [S1].
    *   For each anchor level $l$ from 1 to $L-1$:
        *   Identify the local context $\mathcal{C}_{l+1}$, which consists of Gaussians present in $\mathcal{G}_{l+1}$ but not in $\mathcal{G}_l$ [S1].
        *   Compute per-Gaussian importance scores for all Gaussians in $\mathcal{C}_{l+1}$ [S1]. This is done by calculating the gradient of the rendering loss $\mathcal{L}$ with respect to the Gaussian parameters $\theta$ on the training set [S1]. This operation is performed once per anchor level [S1].
        *   Rank the Gaussians in $\mathcal{C}_{l+1}$ based on the L2 norm of their gradients $\|\frac{d\mathcal{L}}{d\theta_i}\|_2$ [S1].

2.  **Quantization-Aware Fine-Tuning:**
    *   Perform fine-tuning using stochastic mask sampling [S1].
    *   In each training step, with uniform probability, choose one of the $L$ anchor points to optimize [S1].
    *   The optimization minimizes the total loss $\mathcal{L}$ [S1]:
        $$ \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{\text{SSIM}} $$
        where $\mathcal{L}_1$ is the pixel-wise L1 error, $\mathcal{L}_{\text{SSIM}}$ is the SSIM term, and $\lambda = 0.2$ [S1].

3.  **Inference (Rate Adaptation):**
    *   Given a target rate $R_{\text{target}}$, find the anchor level $l$ such that $R(\mathcal{G}_l) \le R_{\text{target}}$ [S1].
    *   Calculate the target number of Gaussians $|\mathcal{G}_{\text{target}}|$ using linear interpolation between anchors $l$ and $l+1$:
        $$ |\mathcal{G}_{\text{target}}| = |\mathcal{G}_l| + \frac{R_{\text{target}} - R(\mathcal{G}_l)}{R(\mathcal{G}_{l+1}) - R(\mathcal{G}_l)} \times (|\mathcal{G}_{l+1}| - |\mathcal{G}_l|) $$
    *   Calculate the delta number of Gaussians needed: $|\Delta\mathcal{G}| = |\mathcal{G}_{\text{target}}| - |\mathcal{G}_l|$ [S1].
    *   Select the top $|\Delta\mathcal{G}|$ Gaussians from the local context $\mathcal{C}_{l+1}$ based on the highest L2 norm of their gradients:
        $$ \Delta\mathcal{G} = \bigcup_{i=1}^{|\Delta\mathcal{G}|} \{G_i \mid G_i \in \mathcal{C}_{l+1} \text{ and } \|\frac{d\mathcal{L}}{d\theta_i}\|_2 \ge \|\frac{d\mathcal{L}}{d\theta_j}\|_2 \text{ for all } i < j \} $$
    *   The final set is $\mathcal{G}_{\text{target}} = \mathcal{G}_l \cup \Delta\mathcal{G}$ [S1].
    *   Compress the parameters of the selected Gaussians using entropy coding (e.g., LZMA) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import lzma
import torch

def compute_gradient_norms(gaussians, training_data, loss_fn, lambda_param=0.2):
    """Computes L2 norm of gradient of loss w.r.t. Gaussian parameters for each Gaussian."""
    norms = []
    for g in gaussians:
        # Forward pass to compute loss
        loss = loss_fn(g, training_data, lambda_param)
        # Compute gradient using standard automatic differentiation
        grad = torch.autograd.grad(loss, g.theta, retain_graph=True, create_graph=False)[0]
        norms.append(torch.norm(grad).item())
    return np.array(norms)

def get_context_gaussians(anchor_index, all_gaussians):
    """Returns Gaussians in context C_{anchor_index+1} (those added at this level)."""
    # Context C_{l+1} contains Gaussians present in G_{l+1} but not G_l.
    # Assuming Gaussians are indexed sequentially by level.
    start_idx = sum(len(level) for level in all_gaussians[:anchor_index])
    end_idx = start_idx + len(all_gaussians[anchor_index])
    return all_gaussians[start_idx:end_idx]

def extract_parameters(gaussians):
    """Concatenates position, scale, rotation, SH coefficients, and opacity into a single array."""
    params = []
    for g in gaussians:
        params.extend([g.position, g.scale, g.rotation, g.sh_coeffs, g.opacity])
    return np.concatenate(params)

def compress_data(params):
    """Compresses parameter array using LZMA entropy coding."""
    return lzma.compress(params.tobytes())

def build_hierarchy_and_rankings(pretrained_model, training_data, num_anchors, lambda_param=0.2):
    """Builds Gaussian hierarchy and precomputes gradient rankings for each context."""
    all_gaussians = pretrained_model.gaussians # List of lists, each inner list is a context C_l
    hierarchy = []
    context_rankings = []
    current_g = []

    for l in range(num_anchors):
        context = all_gaussians[l]
        scores = compute_gradient_norms(context, training_data, pretrained_model.loss_fn, lambda_param)
        ranked_indices = np.argsort(scores)[::-1]
        ranked_context = [context[i] for i in ranked_indices]
        context_rankings.append(ranked_context)
        current_g.extend(context)
        hierarchy.append(current_g)
    return hierarchy, context_rankings

def get_target_gaussians(hierarchy, context_rankings, target_rate, rate_function, num_anchors):
    """Selects Gaussians for a target rate using linear interpolation and local context ranking."""
    # Find anchor l such that rate(G_l) <= target_rate
    l = 0
    for i in range(num_anchors - 1):
        rate_l = rate_function(hierarchy[i])
        rate_l_plus_1 = rate_function(hierarchy[i+1])
        if rate_l <= target_rate < rate_l_plus_1:
            l = i
            break
    else:
        l = num_anchors - 1

    rate_l = rate_function(hierarchy[l])
    rate_l_plus_1 = rate_function(hierarchy[l+1]) if l < num_anchors - 1 else rate_l

    num_gaussians_l = len(hierarchy[l])
    num_gaussians_l_plus_1 = len(hierarchy[l+1]) if l < num_anchors - 1 else num_gaussians_l

    target_num_gaussians = num_gaussians_l + \
        ((target_rate - rate_l) / (rate_l_plus_1 - rate_l)) * \
        (num_gaussians_l_plus_1 - num_gaussians_l)

    delta_num = int(target_num_gaussians - num_gaussians_l)
    delta_num = max(0, min(delta_num, len(context_rankings[l+1]) if l+1 < len(context_rankings) else 0))

    selected_delta = context_rankings[l+1][:delta_num] if l+1 < len(context_rankings) else []
    target_gaussians = hierarchy[l] + selected_delta
    return target_gaussians
```

### Edge Cases and Pitfalls
*   **Extreme Low-Bitrate Regimes:** Removing Gaussians significantly degrades reconstruction quality, leading to steeper regions in the left-most parts of the rate-distortion curves [S1].
*   **Global vs. Local Context:** Using global gradients for ranking causes irregularities in the rate-distortion curve because the ranking is dominated by structures relevant only at higher rates. RAVE restricts ranking to the local context $\mathcal{C}_{l+1}$ to ensure smooth transitions [S1].
*   **Naïve Multi-Anchor Strategy:** Defining an arbitrary number of anchors to approximate continuity increases computational cost linearly and deteriorates rate-distortion behavior. RAVE avoids this by using a small number of anchors with interpolation [S1].

## Operating characteristics
*   **Time Complexity:** The gradient computation is performed once per anchor level, making it more efficient than naïve multi-anchor strategies that require recomputing gradients for each level [S1]. Inference is fast as it involves simple selection based on precomputed rankings [S1].
*   **Memory Complexity:** Depends on the number of anchors $L$ and the size of the contexts. The method stores the hierarchy of Gaussians and their precomputed gradient rankings [S1].
*   **Performance:** RAVE reaches state-of-the-art performance on Mip-NeRF 360, slightly outperforming HAC, and is competitive on other datasets like Tanks&Temples and Deep Blending [S1].
*   **Strengths:** Continuous rate adaptation without retraining; smooth rate-distortion curves; computationally lightweight compared to multiple training runs [S1].
*   **Limitations:** Performance degrades significantly in extreme low-bitrate regimes [S1].

## Background
RAVE was proposed to address the large memory requirements and costly training procedures of 3D Gaussian Splatting, particularly in the context of compression [S1]. It draws inspiration from classical scalable video coding and Level of Details for 3DGS [S1]. The method was evaluated on Mip-NeRF 360, Tanks&Temples, and Deep Blending benchmarks, using Scaffold-GS as the backbone architecture [S1].

## Sources
[S1] RAVE: Rate-Adaptive Visual Encoding for 3D Gaussian Splatting, https://doi.org/10.1109/ICASSP55912.2026.11463333, fetched 2026-10-26
