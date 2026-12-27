# Opacity + Gradient Based Pruning
Also called: Combined Opacity and Gradient Pruning
## Overview
Opacity + Gradient Based Pruning is a density control strategy that removes redundant 3D Gaussians by jointly applying opacity-based and gradient-based pruning to effectively eliminate floaters and redundant primitives [S1]. It distinguishes itself from sibling methods by combining both criteria, whereas [Opacity Pruning](14627-opacity-pruning.md) relies solely on opacity and [Size-based Pruning](17737-size-based-pruning.md) relies on scale [G].
## How it works
**Inputs and Outputs:**
- Input: Set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, each with opacity $\alpha_i$ and accumulated gradient magnitude $g_i$ [G].
- Output: Pruned set of Gaussians $\{G_j\}_{j=1}^{N'}$ where $N' < N$ [G].

**Data Structures:**
- Each Gaussian $G_i$ maintains: `opacity` (scalar $\alpha_i \in [0, 1]$), `grad_sum` (scalar $g_i$), and `active` (boolean flag) [G].

**Parameters:**
- $\alpha_{thresh}$: Opacity threshold. Not given in the sources. [G]
- $g_{thresh}$: Gradient threshold. Not given in the sources. [G]
- $p_{remove}$: Proportion of Gaussians to prune. Trimming the Fat and ELMGS remove 75% of Gaussians [S1].

**Steps:**
1. **Compute Gradient Sum:** For each Gaussian $G_i$, accumulate the magnitude of the gradient of the loss with respect to its parameters over the training steps. Let $g_i = \sum_{t=1}^{K} \|\nabla_{\theta_i} \mathcal{L}_t\|$ [G].
2. **Identify Candidates:** Select all Gaussians where $\alpha_i < \alpha_{thresh}$ or $g_i < g_{thresh}$ [G].
3. **Determine Pruning Set:** The set of Gaussians to prune $P$ is the union of low-opacity and low-gradient candidates [S1].
4. **Apply Proportional Pruning:** If $|P|$ exceeds the target removal count, sort $P$ by a combined metric (e.g., $\alpha_i + \lambda g_i$) and remove the worst contributors until the target count is reached [G]. If $|P|$ is smaller, remove all in $P$ [G].
5. **Update Masks:** Set `active` to false for all $G_i \in P$ [G].

**Edge Cases:**
- Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def opacity_gradient_pruning(gaussians, alpha_thresh, grad_thresh, remove_ratio):
    """
    Prune Gaussians based on opacity and gradient thresholds.
    gaussians: list of Gaussian objects with attributes .opacity, .grad_sum, .active
    alpha_thresh: float, opacity threshold
    grad_thresh: float, gradient threshold
    remove_ratio: float, fraction of total Gaussians to remove
    """
    n_total = len(gaussians)
    n_remove = int(n_total * remove_ratio)
    
    candidates = []
    for i, g in enumerate(gaussians):
        # grad_sum is accumulated during training steps [G]
        if g.opacity < alpha_thresh or g.grad_sum < grad_thresh:
            metric = g.opacity + g.grad_sum
            candidates.append((i, metric))
    
    # Sort ascending: lowest combined metric (worst contributors) first
    candidates.sort(key=lambda x: x[1])
    n_prune = min(len(candidates), n_remove)
    for idx in range(n_prune):
        gaussians[candidates[idx][0]].active = False
        
    return gaussians
```
## Subtopics

### [Differentiable Pruning via k-factor](25625-differentiable-pruning-via-k-factor.md)
Differentiable pruning via k-factor is a density control mechanism that identifies and removes anomalous or redundant 3D Gaussians during optimization by monitoring a learned gradient factor $k$. It distinguishes itself from sibling methods by using a differentiable signal derived from the rendering equation to detect optimization instability (noise-induced anomalies) and lack of participation (occlusion-induced redundancy), rather than relying solely on static opacity thresholds or accumulated gradient magnitudes.

## Operating characteristics
- **Performance:** Removes up to 75% of Gaussians while maintaining high visual quality [S1].
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Effectively removes floaters and redundant primitives [S1].
- **Limitations:** Not given in the sources. [G]
- **When to Use:** Not given in the sources. [G]
- **When Not to Use:** Not given in the sources. [G]

## Background
Used by Trimming the Fat [25] and ELMGS [18] [S1]. Kim et al. [30] extended the approach by incorporating spherical harmonic (SH) gradients alongside positional gradients [S1].

## Sources
[S1] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
