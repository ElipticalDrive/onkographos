# Pixel-GS

Also called: AbsGS / Pixel-GS Densification, Better densification triggers, PGS, Pixel-GS Densification, Pixel-aware and Depth-scaled Gradient Densification, Pixel-based densification, Projected area gradient scaling

## Overview
Pixel-GS is a densification strategy for 3D Gaussian Splatting that modifies the gradient-based splitting signal to account for the spatial footprint of each Gaussian primitive [S2][S3, unofficial]. It addresses the baseline's tendency to under-densify regions by scaling the positional gradient by the number of pixels a Gaussian influences and applying a distance-dependent scaling factor to suppress floaters [S1][S4, unofficial]. It recovers detail the baseline misses without simply carpeting the scene in more blobs [S5, unofficial].

## How it works
Pixel-GS operates within the densification loop of 3D Gaussian Splatting training [G]. It replaces the standard densification trigger (average magnitude of positional gradient) with a pixel-weighted gradient scaled by camera distance [S3, unofficial][S1].

**Inputs and Outputs:**
- Input: Current set of 3D Gaussians $\mathcal{G}$, camera poses $\{C_i\}$, input images $\{I_i\}$, accumulated positional gradients $\nabla_{\mathbf{p}}$ for each Gaussian's position $\mathbf{p}$, and per-view pixel coverage counts [G].
- Output: A subset of Gaussians selected for splitting based on the modified score [G].

**Data Structures:**
- Each Gaussian $g_j$ maintains:
  - Position $\mathbf{p}_j \in \mathbb{R}^3$ [G]
  - Covariance $\Sigma_j$ (or scale/rotation parameters) [G]
  - Opacity $\alpha_j$ [G]
  - Accumulated positional gradient magnitude per view [G]
  - Pixel coverage count $N_{\text{pix}, j}$ (number of pixels influenced by $g_j$ across all views) [G]

**Steps:**
1. **Render and Backpropagate:** Render the scene from all training viewpoints [G]. Compute the photometric loss $\mathcal{L}$ and backpropagate to obtain positional gradients $\nabla_{\mathbf{p}_j^{(v)}}$ for each Gaussian $g_j$ in each view $v$ [G].
2. **Accumulate Pixel Influence:** For each Gaussian $g_j$, count the number of pixels $N_{\text{pix}, j}$ it contributes to in the rendered images across all viewpoints [S1][S4, unofficial].
3. **Compute Depth-Aware Gradient Score:** Calculate the densification score $S_j$ for each Gaussian [G]. The score sums the absolute positional gradients across all views, weights the sum by the pixel coverage count, and applies a distance-dependent factor to suppress floaters in the background [S3, unofficial][S1].
   $$ S_j = \left( \sum_{v \in \text{views}} |\nabla_{\mathbf{p}_j^{(v)}}| \right) \cdot N_{\text{pix}, j} \cdot w(d_j) $$
   Where:
   - $|\nabla_{\mathbf{p}_j^{(v)}}|$ is the magnitude of the positional gradient for Gaussian $j$ in view $v$ [G].
   - $N_{\text{pix}, j}$ is the total number of pixels influenced by $g_j$ across all views [S1].
   - $d_j$ is the distance from Gaussian $j$ to the camera [G].
   - $w(d_j)$ is a distance-dependent scaling weight [G].
4. **Select for Splitting:** Compare $S_j$ against a threshold or select the top-$k$ Gaussians with the highest scores [G].
5. **Split:** For each selected Gaussian $g_j$: Clone $g_j$ to create two new Gaussians, perturb the position of the clone slightly, and adjust the scale and opacity of the parent and child to maintain coverage [G] (standard 3DGS splitting procedure).

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_pixel_gs_score(gaussians, pixel_counts, view_grad_magnitudes):
    scores = {}
    for g in gaussians:
        grad_sum = sum(abs(grad) for grad in view_grad_magnitudes[g.id])
        depth = g.depth
        depth_weight = 1.0 / depth if depth > 0 else 1.0
        scores[g.id] = grad_sum * pixel_counts[g.id] * depth_weight
    return scores

def densify_pixel_gs(gaussians, scores, threshold=None, top_k=None):
    candidates = []
    if top_k is not None:
        candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    elif threshold is not None:
        candidates = [(gid, score) for gid, score in scores.items() if score >= threshold]
    for gid, score in candidates:
        g = gaussians[gid]
        clone = g.clone()
        # Perturb clone position along principal axes of covariance [G]
        noise = [random.gauss(0, 0.01) for _ in range(3)]
        clone.position += noise
        g.scale *= 0.5
        g.opacity *= 0.5
        gaussians.append(clone)
```

**Parameters:**
- Threshold for splitting: Not given in the sources. [G] Typically a percentile-based threshold or a fixed count.
- Depth scaling factor $w(d_j)$: Not given in the sources. [G] Inverse depth is a common heuristic.

**Edge Cases and Pitfalls:**
- **Precision:** Summing gradients across views can lead to large values for Gaussians visible in many views. Normalization may be required if scores are compared across different training steps [G].
- **Boundaries:** Gaussians at the edge of the scene may have lower $N_{\text{pix}, j}$ due to partial visibility, potentially leading to under-densification at boundaries [G].
- **Degenerate Input:** If a Gaussian has zero gradient, it will not be split, which is correct behavior [G].

## Subtopics

### [PixelGS Densification Criteria](9689-pixelgs-densification-criteria.md)
PixelGS Densification Criteria modifies the gradient-based densification strategy to account for the spatial footprint of each Gaussian primitive. It differs from sibling methods like Perceptual-GS by explicitly weighting gradients by pixel coverage and applying depth scaling to suppress floaters. Choose this variant when high reconstruction quality is prioritized over model size and rendering speed.

## Operating characteristics
- **Time Complexity:** The additional cost is proportional to the number of Gaussians and views, as pixel coverage must be tracked and gradients summed [G]. This is negligible compared to the rendering and backpropagation steps [G].
- **Memory Complexity:** Requires storing $N_{\text{pix}, j}$ and accumulated gradients for each Gaussian [G]. This is $O(N)$ where $N$ is the number of Gaussians [G].
- **Strengths:** Recovers detail that the baseline misses by weighting gradients by pixel coverage [S3, unofficial]. Suppresses floaters via distance scaling [S1].
- **Limitations:** Higher number of Gaussians increases memory usage and potentially rendering time if not optimized [G].
- **When to use:** When high reconstruction quality is prioritized over model size and rendering speed [G].
- **When not to use:** When memory or rendering speed is constrained, or when the scene is simple and the baseline is sufficient [G].

## Background
Pixel-GS was introduced as part of the evolution of 3D Gaussian Splatting densification strategies [S1]. It differs from the original baseline by changing the densification signal from the average magnitude of the positional gradient to a sum of absolute gradients weighted by pixel coverage [S3, unofficial]. It is related to AbsGS, which also uses absolute gradients but without the pixel coverage weighting [S3, unofficial]. The method is cited in recent surveys of 3D Gaussian Splatting advancements [S1].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S5] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
