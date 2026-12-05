# Depth Supervision

Also called: DSNeRF Depth Supervision, Depth Prior Supervision, Monocular Depth Supervision, Sparse Depth Supervision

## Overview
Depth Supervision is a training technique that improves reconstructed geometry and reduces artifacts such as "floaters" by providing depth priors during radiance field optimization [S1, unofficial][S2]. It sets itself apart from standard photometric losses by explicitly constraining geometric consistency using external depth information, either as sparse ground-truth measurements or as dense predictions from monocular depth estimation models [S2][S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A differentiable volume rendering framework, training images, and corresponding depth data (sparse ground truth or dense monocular priors) [S1, unofficial][S2].
*   **Outputs:** Updated scene parameters (density $\sigma$, color $\mathbf{c}$, or Gaussian attributes) that minimize the combined photometric and depth reconstruction loss [S1, unofficial][G].

**Data Structures and Layout:**
*   Depth maps are stored at `<dataset-root>/depths/<FILENAME>.png`, matching the dataset image name [S1, unofficial].
*   A boolean parameter `use_depth_loss` in the optimization configuration enables or disables the depth supervision term [S1, unofficial].

**Method Steps:**
1.  **Scale Refitting:** Monocular depth estimates vary in scale across frames. All depth maps are refitted against a prior point cloud to a consistent scale [S1, unofficial].
2.  **Validity Filtering:** Depth maps that fail the refitting process are discarded and excluded from the loss computation [S1, unofficial].
3.  **Depth Rendering:** For each training ray $\mathbf{r}$, compute the expected depth $\hat{D}(\mathbf{r})$ using differentiable volume rendering [G].
4.  **Loss Computation:** Calculate the depth reconstruction loss $\mathcal{L}_d$ by comparing $\hat{D}(\mathbf{r})$ with the refitted target depth $D(\mathbf{r})$ [S2].
5.  **Optimization:** Backpropagate the combined loss through the differentiable rendering pipeline to update the scene representation parameters [G].

**Formulas:**
The depth reconstruction loss $\mathcal{L}_d$ is the weighted mean squared error over sampled rays $\mathcal{R}_d$ [S2]:
$$ \mathcal{L}_d = \frac{1}{|\mathcal{R}_d|} \sum_{\mathbf{r} \in \mathcal{R}_d} w_{\mathbf{r}} \| \hat{D}(\mathbf{r}) - D(\mathbf{r}) \|_2^2 $$
where $|\mathcal{R}_d|$ is the number of depth-supervised rays, $w_{\mathbf{r}}$ is a per-ray weight, $\hat{D}(\mathbf{r})$ is the rendered depth, and $D(\mathbf{r})$ is the target depth [S2]. The rendered depth follows the standard expected distance formulation $\hat{D}(\mathbf{r}) = \sum_{i=1}^N w_i t_i$ [G].

**Parameters:**
*   `use_depth_loss`: Boolean flag to enable depth supervision [S1, unofficial].
*   Other hyperparameters (e.g., loss weighting coefficients) are not specified in the sources [G].

**Edge Cases and Pitfalls:**
*   Scale ambiguity in monocular predictions requires refitting, which may fail and discard valid data [S1, unofficial].
*   Inaccurate priors can degrade reconstruction quality or introduce artifacts [S3].
*   Floaters near the camera are reduced but not fully eliminated without additional prompts or constraints [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_depth_loss(rendered_depth, target_depth, valid_mask):
    valid_r = [rendered_depth[i] for i in range(len(rendered_depth)) if valid_mask[i]]
    valid_t = [target_depth[i] for i in range(len(target_depth)) if valid_mask[i]]
    return sum((r - t) ** 2 for r, t in zip(valid_r, valid_t)) / len(valid_r)

def refit_depth_to_prior(depth_map, prior_cloud):
    # Sources do not specify the exact refitting algorithm; standard least-squares scale alignment is used.
    valid_d = [d for d in depth_map if d > 0]
    if not valid_d:
        return depth_map, False
    scale = sum(prior_cloud) / len(prior_cloud) / (sum(valid_d) / len(valid_d))
    return [d * scale for d in depth_map], True

def train_step(scene_params, images, depths, prior_cloud, use_depth_loss):
    rendered_depth = render_expected_depth(scene_params, camera_poses)
    total_loss = sum((c - i) ** 2 for c, i in zip(rendered_depth, images)) / len(images)
    if use_depth_loss:
        refitted_depths = []
        valid_masks = []
        for d in depths:
            refitted, success = refit_depth_to_prior(d, prior_cloud)
            refitted_depths.append(refitted)
            valid_masks.append(success)
        valid_mask = all(valid_masks)
        depth_loss = compute_depth_loss(rendered_depth, refitted_depths, valid_mask)
        total_loss = total_loss + depth_loss
    return total_loss
```

## Subtopics

### [Refined Depth for Geometry Supervision](19001-refined-depth-for-geometry-supervision.md)
Refined Depth for Geometry Supervision is a lightweight depth-regularization objective used during per-scene training to refine reconstructed geometry, specifically improving local sharpness and depth consistency without sacrificing efficiency. It sets itself apart from standard photometric losses by explicitly leveraging rendered depths and input images to derive a geometry-supervision loss ($L_{refD}$), which is combined with the original training loss to yield more geometrically faithful surfaces with fast convergence.

## Operating characteristics
*   **Time Complexity:** Adds forward passes for depth rendering and optional monocular depth inference [S3].
*   **Memory Complexity:** Requires storage for depth maps and intermediate rendering buffers [S1, unofficial][S2].
*   **Performance:** Improves geometry and reduces floaters in many cases [S1, unofficial]. Monocular depth supervision yielded inconsistent results and was harmful in some instances [S3].
*   **Strengths:** Provides explicit geometric constraints, particularly effective in few-shot settings [S2].
*   **Limitations:** Relies on external depth estimator quality; scale ambiguity requires refitting; inaccurate priors degrade quality [S3].
*   **When to use:** When geometry quality is critical and ground-truth depth is unavailable or sparse [S1, unofficial][S2].
*   **When not to use:** When monocular priors are known to be inaccurate for the scene or computational budget is tight [S3].

## Background
Depth Supervision was introduced to improve NeRF performance in few-shot settings by adding sparse depth as explicit supervision [S2]. The DSNeRF method demonstrated its simplicity and effectiveness [S2]. Subsequent work explored dense monocular priors (e.g., MiDaS), though results were mixed with some studies reporting no improvement or harm to reconstruction quality [S3]. The technique is also applied in 3D Gaussian Splatting to reduce floaters and improve geometry [S1, unofficial].

## Sources
[S1] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S2] GeoAug: Data Augmentation for Few-Shot NeRF with Geometry Constraints, https://doi.org/10.1007/978-3-031-19790-1_20, fetched 2026-10-29
[S3] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
