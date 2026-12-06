# Pruning and Sparsification


## Overview
Pruning and Sparsification refers to the family of techniques used to reduce the number of 3D Gaussian primitives during or after training to mitigate unbounded memory growth, remove redundant "floaters," and improve rendering efficiency without degrading reconstruction quality [G]. It solves the problem of over-population where coarse approximations or noisy primitives persist, setting itself apart from static initialization by dynamically adjusting the Gaussian set $\mathcal{G}$ based on learned metrics such as opacity, gradient magnitude, and significance [G]. Unlike [Adaptive Density Control](9188-adaptive-density-control.md), which balances addition and removal to match local scene complexity, sparsification methods often focus specifically on the removal phase or post-hoc compression, such as [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md) which uses Fisher Information for high-ratio compression [G].

## Shared principles
The core mechanism involves evaluating a metric per Gaussian to determine if it contributes negligibly to the final rendered image or if its removal would improve reconstruction quality [G]. Common principles include:
1.  **Gradient-Based Criteria:** Using accumulated positional gradients $|\nabla_{\mathbf{p}} L_k|$ to identify regions with high reconstruction error, triggering splitting or cloning [G].
2.  **Scale/Size Thresholds:** Using the Gaussian's scale (or covariance determinant) to decide between cloning (for small, under-reconstructed areas) and splitting (for large, over-reconstructed areas) [G].
3.  **Opacity/Pruning:** Removing Gaussians with low opacity $\alpha_k < \alpha_{\min}$ or high transparency to eliminate "floaters" and reduce memory footprint [G].
4.  **Periodic Execution:** Densification and pruning are typically executed at fixed intervals (e.g., every 100–3,000 iterations) rather than every step, to allow gradients to accumulate and stabilize [G].
5.  **Alpha Reset:** Periodically resetting opacity to zero to force the optimizer to re-evaluate the relevance of Gaussians, aiding in the removal of redundant primitives [G].

## Subtopics

### [Adaptive Density Control](9188-adaptive-density-control.md)
Adaptive Density Control (ADC) is a dynamic optimization strategy used in 3D Gaussian Splatting to adjust the number and spatial distribution of Gaussian primitives during training. It solves the problem of under-population (missing high-frequency details) and over-population (coarse approximations or redundant primitives) by periodically adding, cloning, splitting, or removing Gaussians based on gradient magnitude, scale, and opacity. Unlike static initialization or direct pruning methods that only remove primitives, ADC balances addition and removal to match local scene complexity, preventing suboptimal simplification outcomes caused by inefficient spatial distribution.

### [Pruning and Opacity Management](9314-pruning-and-opacity-management.md)
Pruning and Opacity Management refers to the family of techniques used to control the population and significance of 3D Gaussian primitives during the training and optimization of Gaussian Splatting models. It solves the problem of unbounded memory growth and the presence of redundant or noisy primitives ("floaters") that degrade reconstruction quality and rendering efficiency. It sets itself apart from static initialization by dynamically adjusting the Gaussian set $\mathcal{G}$ based on learned metrics such as opacity, gradient magnitude, and temporal sensitivity, often integrating these checks with densification (cloning/splitting) operations.

### [Significance-Aware Pruning](9676-significance-aware-pruning.md)
Significance-Aware Pruning is a method for removing redundant 3D Gaussians during training by evaluating their actual contribution to the rendered image via accumulated alpha blending coefficients, rather than relying solely on opacity or size metrics. It solves the problem of standard opacity pruning removing large, structurally important Gaussians that have low opacity but high transmittance, and standard size pruning causing fragmentation where one large Gaussian is replaced by many small ones. Unlike [Pruning and Opacity Management](9314-pruning-and-opacity-management.md), which removes Gaussians based on a static opacity threshold, this method spares Gaussians that have low opacity but high significance (accumulated weight $w_k$) to the final pixel colors.

### [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md)
Principled Uncertainty Pruning (PUP) is a post-hoc method for compressing pretrained 3D Gaussian Splatting (3D-GS) models by removing Gaussians that contribute negligibly to the reconstruction error. It solves the problem of high storage and memory requirements in complex scenes by applying a multi-round prune-refine pipeline that preserves visual fidelity and foreground details at high compression ratios (up to 90% removal). Unlike heuristic-based siblings such as [Adaptive Density Control](9188-adaptive-density-control.md), PUP uses a principled sensitivity score derived from the Fisher Information matrix of the spatial parameters to identify uncertain Gaussians, enabling significantly higher compression than previous techniques while maintaining superior image quality metrics.

### [TangoGS](10180-tangogs.md)
TangoGS is a density control method for 3D Gaussian Splatting that automatically scales the Gaussian population size to match the capture scale without per-scene tuning. It combines a capture-derived "learning allowance" (model sizing) with training-based quality feedback (adaptation) to determine the final number of Gaussians. Unlike sibling methods that rely on fixed thresholds or per-capture calibration, TangoGS uses a shared configuration across diverse scenes, achieving comparable reconstruction quality to specialized baselines with significantly fewer Gaussians.

### [Depth-Based Gaussian Pruning](12338-depth-based-gaussian-pruning.md)
Depth-Based Gaussian Pruning is a strategy that varies the pruning threshold based on the relative depth (z-axis value) of 3D Gaussians to preserve points at the far plane in forward-facing scenes. It addresses the sparsity of Gaussians at the far end of the scene by applying a lower pruning threshold to distant points, ensuring they are not erroneously removed during adaptive density control. Unlike standard pruning which uses a single global threshold, this method scales the threshold by a depth-dependent multiplier, with the lowest threshold applied to the farthest points.

### [Adaptive Pruning](19972-adaptive-pruning.md)
Adaptive Pruning is a sparsification technique for triangle-based radiance field rendering that reduces floaters and prevents overfitting by removing primitives that explain only small amounts of data within a single view. It distinguishes itself from Gaussian Splatting pruning methods by operating on triangle primitives and utilizing a volume rendering weight threshold combined with multi-view consistency checks to identify and discard overfitted geometry.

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
- [S2] Find the bottom-most nodes in this union cut. These are the highest-detail relevant nodes [S2]. Remove all nodes between them and already marked nodes [S2].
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
The concept of managing Gaussian density originated with the foundational 3D Gaussian Splatting paper by Kerbl et al. (2023), which introduced adaptive density control to handle varying scene complexities [G]. Early implementations relied on opacity thresholds and gradient magnitudes to prune "floaters" and split under-reconstructed regions [G]. Subsequent research expanded these techniques to include significance-aware pruning to preserve structural integrity [Significance-Aware Pruning](9676-significance-aware-pruning.md), principled uncertainty pruning for post-hoc compression [Principled Uncertainty Pruning](9680-principled-uncertainty-pruning.md), and depth-aware strategies for forward-facing scenes [Depth-Based Gaussian Pruning](12338-depth-based-gaussian-pruning.md). Methods like TangoGS have further automated population scaling based on capture characteristics [TangoGS](10180-tangogs.md).

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
[S3] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
[S4] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
