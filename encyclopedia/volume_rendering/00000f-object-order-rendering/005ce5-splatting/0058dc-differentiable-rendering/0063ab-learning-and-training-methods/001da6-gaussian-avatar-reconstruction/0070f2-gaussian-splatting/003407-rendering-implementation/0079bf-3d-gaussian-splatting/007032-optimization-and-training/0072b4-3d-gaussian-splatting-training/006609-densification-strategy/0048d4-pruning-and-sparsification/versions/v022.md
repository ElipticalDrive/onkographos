# Pruning and Sparsification


## Overview
Pruning and Sparsification methods reduce the number of 3D Gaussian primitives in a trained model to improve rendering speed, reduce memory footprint, and eliminate redundant or noisy artifacts (floaters) [G]. Unlike [Adaptive Density Control](9188-adaptive-density-control.md), which dynamically adds and removes primitives during training based on gradient magnitude, pruning methods often focus on removing primitives that contribute negligibly to the final image, either through heuristic thresholds (opacity, significance) or principled uncertainty metrics (Fisher Information) [G].

## Shared principles
All methods in this family operate on the set of 3D Gaussian primitives $\mathcal{G} = \{g_1, \dots, g_N\}$ inherited from [Densification Strategy](6234-densification-strategy.md) [G]. The core mechanism involves evaluating a metric per Gaussian to determine if it contributes negligibly to the final rendered image or if its removal would not significantly degrade reconstruction quality [G]. Common metrics include:
1.  **Opacity:** Low opacity $\alpha_k < \alpha_{\min}$ indicates a primitive contributes negligibly to the alpha-compositing process [G].
2.  **Gradient Magnitude:** High accumulated positional gradients indicate a Gaussian is struggling to minimize loss, suggesting it may be redundant or poorly placed, though this is more commonly used for densification [G].
3.  **Significance/Weight:** The accumulated alpha blending coefficient $w_k$ across all training views, representing the Gaussian's actual contribution to the pixel colors [Significance-Aware Pruning](9676-significance-aware-pruning.md).
4.  **Uncertainty/Sensitivity:** A score derived from the Fisher Information matrix or Hessian of the reconstruction error, indicating how sensitive the output is to changes in the Gaussian's parameters [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md).

Pruning is typically executed either periodically during training (e.g., every 100–1000 iterations) or as a final post-processing step [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md). When primitives are removed, buffer compaction or flag-based marking is required to maintain contiguous memory access for the rasterizer [G].

## Subtopics

### [Adaptive Density Control](9188-adaptive-density-control.md)
Adaptive Density Control (ADC) is a dynamic optimization strategy used in 3D Gaussian Splatting (3DGS) to adjust the number and spatial distribution of Gaussian primitives during training. It solves the problem of under-population (missing high-frequency details) and over-population (coarse approximations or redundant primitives) by periodically adding, cloning, splitting, or removing Gaussians based on gradient magnitude, scale, and opacity. Unlike static initialization methods, ADC allows the representation to evolve from a sparse set to a dense, scene-adaptive set. It sets itself apart from its siblings by combining densification (clone/split) and pruning in a single heuristic loop driven by view-space gradients, whereas variants like [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md) use Fisher Information, and [Significance-Aware Pruning](9676-significance-aware-pruning.md) use accumulated alpha weights.

### [Pruning and Opacity Management](9314-pruning-and-opacity-management.md)
Pruning and Opacity Management methods control the population of 3D Gaussian primitives during training by removing or modifying those that contribute negligibly to the rendered image. This family encompasses strategies that manage density and opacity distribution, including recycling low-opacity components into high-opacity ones to prevent unbounded growth.

### [Significance-Aware Pruning](9676-significance-aware-pruning.md)
Significance-Aware Pruning is a method for removing redundant 3D Gaussian primitives during the training of Gaussian Splatting models by evaluating their actual contribution to the rendered image rather than just their geometric size or opacity. It solves the problem where standard opacity or size pruning fails to distinguish between a Gaussian that is physically large but visually insignificant and one that is small but critical for reconstructing fine details. Unlike [Pruning and Opacity Management](9314-pruning-and-opacity-management.md), which relies primarily on opacity thresholds, this method incorporates the accumulated alpha blending coefficients to identify and remove Gaussians that contribute negligibly to the final pixel colors, thereby improving scene compactness without degrading reconstruction quality.

### [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md)
Principled Uncertainty Pruning (PUP) is a post-hoc method for compressing 3D Gaussian Splatting (3D-GS) models by removing Gaussians with high uncertainty regarding their contribution to the reconstruction error. Unlike heuristic methods that rely on opacity or visibility, PUP computes a sensitivity score based on the Fisher Information matrix of the L2 reconstruction loss, specifically approximating the Hessian with respect to spatial parameters. It is distinguished by its multi-round prune-refine pipeline, which allows for aggressive pruning (up to 90%) while maintaining higher visual fidelity and rendering speeds than single-round approaches or competing methods like LightGaussian.

### [TangoGS](10180-tangogs.md)
TangoGS is a density control method for 3D Gaussian Splatting that automatically scales the number of Gaussian primitives to match the complexity of the input capture without per-scene tuning. It solves the problem of fixed hyperparameters in standard Gaussian Splatting by combining a capture-derived "learning allowance" (model sizing) with training-based quality feedback (adaptation). Unlike sibling methods that rely on fixed thresholds or per-capture calibration, TangoGS uses a shared configuration across diverse scene scales, achieving comparable reconstruction quality with significantly fewer Gaussians.

### [Depth-Based Gaussian Pruning](12338-depth-based-gaussian-pruning.md)
Depth-Based Gaussian Pruning is a strategy that varies the pruning threshold based on the relative depth (z-axis value) of 3D Gaussians to preserve points at the far plane in forward-facing scenes. It distinguishes itself from standard uniform pruning by applying the lowest threshold to the farthest Gaussians, thereby compensating for the sparsity of primitives at the scene's depth extremes.

### [Adaptive Pruning](19972-adaptive-pruning.md)
Adaptive Pruning is a sparsification technique that reduces floaters and overfitting by removing primitives that explain only small amounts of data within a single training view. It distinguishes itself from opacity-only methods by evaluating the actual volume rendering blending weight ($T \cdot o$) accumulated across all training views, ensuring that only primitives with significant visual impact are retained.

### GaussianSPA
#### definition
- [S1, unofficial] Proposes an optimizing-sparsifying loop that interleaves standard training with a sparsification operator.
#### step
- [S1, unofficial] Removes redundant primitives while boosting the influence of the remaining collection.

### Hierarchy Compaction
#### definition
- [S2] A process to sparsify the generated tree structure to avoid parent-child settings where the parent's size is only marginally larger than the children's, ensuring proper optimization.
#### step
- [S2] Mark all leaf nodes (output of 3DGS optimization) as relevant.
- [S2] Find the union of cuts in the tree over all training views for the minimum target granularity $\tau_{min} = 3$ pixels.
- [S2] Find the bottom-most nodes in this union cut. These are the highest-detail relevant nodes [S2].
- [S2] Remove all nodes between them and already marked nodes [S2].
- [S2] Raise the target granularity by 2x and repeat the process until $\tau_{max}$ (half the image's resolution) is reached.
#### formula
- [S2] If a node has $K$ children, the blended weight $\alpha'$ generalizes to: $\alpha' = \frac{1}{1 - (1 - \alpha_p) \frac{1}{K}}$.
#### parameter
- [S2] Minimum target granularity $\tau_{min}$: Set to 3 pixels, corresponding to the minimum extent of a primitive 3DGS primitive due to low-pass filtering.

### Simple/MRNF Densification Strategy
#### step
- [S3, unofficial] Execute strategy if `strategy_name` is 'simple' or 'mrnf', `step > 0`, and `step % 200 == 0`.
- [S3, unofficial] Prune dead splats using the same logic as adaptive pruning: `alive = torch.sigmoid(splats['opacities'].data) > prune_threshold`.
- [S3, unofficial] If target splat count `target > 0`, current count `cur_n < target`, and `step < iterations * 3 // 4`, densify.
- [S3, unofficial] Calculate number of splats to add: `n_add = min(target - cur_n, cur_n)`.
- [S3, unofficial] Compute selection probabilities based on scale magnitude: `scale_mag = torch.exp(splats['scales'].data).max(dim=-1).values` and `probs = scale_mag / scale_mag.sum()`.
- [S3, unofficial] Select `n_add` indices using multinomial sampling: `idx_s = torch.multinomial(probs, n_add, replacement=True)`.
- [S3, unofficial] For 'means', add noise scaled by half the max scale magnitude: `noise = torch.randn_like(new_data)`, normalized, then `new_data = new_data + noise * offset_scale[:, None] * 0.5`.
- [S3, unofficial] For 'opacities', subtract 0.5 from the new splats.
- [S3, unofficial] For 'scales', subtract 0.3 from the new splats.
- [S3, unofficial] Concatenate new data to existing splats and duplicate normals.
- [S3, unofficial] If `target > 0`, `cur_n > target`, and `step >= iterations * 3 // 4`, trim splats.
- [S3, unofficial] Remove splats with lowest opacity: `_, remove_idx = torch.topk(opa, n_remove, largest=False)`.

### Triangle Pruning
#### step
- [S4, unofficial] Evaluate pixel coverage for each triangle across the training views.
- [S4, unofficial] Remove triangles with low pixel coverage.
- [S4, unofficial] Repeat pruning until the desired primitive budget (target face count) is met.
#### parameter
- [S4, unofficial] Pruning frequency: Performed every 100 iterations.

## Background
The concept of pruning and sparsification in 3D Gaussian Splatting emerged as a response to the unbounded growth of Gaussian primitives during the densification process [G]. Early implementations relied on simple opacity thresholds ($\alpha < 0.01$) to remove "dead" Gaussians [G].

Subsequent research introduced more sophisticated metrics [G]. Significance-aware pruning [Significance-Aware Pruning](9676-significance-aware-pruning.md) recognized that opacity alone is insufficient, as large, transparent Gaussians can still contribute to the final image through alpha blending [G]. Principled Uncertainty Pruning [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md) applied information-theoretic measures (Fisher Information) to quantify the sensitivity of the reconstruction error to Gaussian parameters, allowing for aggressive compression [G]. Methods like TangoGS [TangoGS](10180-tangogs.md) and Adaptive Pruning [Adaptive Pruning](19972-adaptive-pruning.md) further refined these approaches by integrating pruning into the training loop with dynamic thresholds based on scene complexity or multi-view consistency [G].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
[S3] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
[S4] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
