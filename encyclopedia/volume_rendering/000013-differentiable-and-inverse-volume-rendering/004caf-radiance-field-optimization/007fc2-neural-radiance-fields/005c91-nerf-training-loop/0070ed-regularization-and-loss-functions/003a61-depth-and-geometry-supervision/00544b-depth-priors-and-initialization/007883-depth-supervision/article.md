# Depth Supervision

Also called: DSNeRF Depth Supervision, Depth Prior Supervision, Monocular Depth Supervision, Sparse Depth Supervision, Unsuccessful Experiment: Monocular Depth Supervision

## Overview
Depth Supervision is a training technique that improves reconstructed geometry and reduces artifacts (such as "floaters") by providing depth priors via off-the-shelf depth estimation models or sparse ground-truth depth maps [S1, unofficial][S2]. It sets itself apart from standard photometric losses by explicitly constraining the geometric location of the surface, rather than its shape or color appearance [S1, unofficial]. While effective in Gaussian Splatting contexts [S1, unofficial] and few-shot NeRF settings [S2], its application using monocular priors in single-image reconstruction has shown mixed results, sometimes failing to improve quality or being harmful [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A dataset containing images and corresponding depth maps (either estimated or ground truth); a differentiable volume rendering or splatting framework; a pre-trained monocular depth network (e.g., MiDaS, Depth-Anything) if using estimated priors [S1, unofficial][S3].
*   **Outputs:** Updated model parameters (density $\sigma$, color $\mathbf{c}$, or Gaussian attributes) trained with depth supervision enabled [S1, unofficial][S2].

**Data Structures:**
*   **Depth Map Storage:** Depth images are stored in a specific directory structure relative to the dataset root: `<dataset-root>/depths/<FILENAME>.png`, where `<FILENAME>` matches the corresponding dataset image name [S1, unofficial].
*   **Optimization Parameters:** A boolean flag `use_depth_loss` in `OptimizationParams` enables or disables the depth supervision branch during training [S1, unofficial].

**Algorithm Steps:**
1.  **Depth Alignment (Refitting):** If depth maps are estimated or come from different scales, they must be refitted against a prior point cloud to ensure consistent scaling across frames [S1, unofficial].
2.  **Validation:** Depth maps that fail the refitting process against the prior point cloud are discarded and excluded from supervision [S1, unofficial].
3.  **Rendering:** Render the expected depth $\hat{D}(\mathbf{r})$ for sampled rays $\mathbf{r}$ using the current model state [G].
4.  **Loss Computation:** Compute the depth reconstruction loss $\mathcal{L}_d$ between the rendered depth and the supervised depth $D(\mathbf{r})$ [S2].
5.  **Backpropagation:** Backpropagate the combined loss (photometric + depth) to update model parameters [G].

**Formulas:**
The depth reconstruction loss $\mathcal{L}_d$ is typically a weighted mean squared error over a set of sampled rays $R_d$ [S2]:

$$ \mathcal{L}_d = \frac{1}{|R_d|} \sum_{\mathbf{r} \in R_d} w_{\mathbf{r}} \| \hat{D}(\mathbf{r}) - D(\mathbf{r}) \|_2^2 $$

Where:
*   $|R_d|$ is the number of rays sampled for depth supervision [S2].
*   $w_{\mathbf{r}}$ is the weight associated with ray $\mathbf{r}$ (often derived from rendering weights or ray importance) [S2].
*   $\hat{D}(\mathbf{r})$ is the rendered expected depth along ray $\mathbf{r}$ [G].
*   $D(\mathbf{r})$ is the ground truth or estimated depth value for ray $\mathbf{r}$ [S2].

**Parameters:**
*   `use_depth_loss`: Boolean. Default is `false`. Set to `true` to enable depth supervision [S1, unofficial].
*   **Typical Values:** Not given in the sources [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
*   **Scale Mismatch:** Depth maps from different frames or sources may have inconsistent scales. Failure to refit them against a common prior (e.g., a point cloud) leads to incorrect supervision [S1, unofficial].
*   **Discarded Data:** Depth maps that cannot be successfully refitted are silently discarded [S1, unofficial].
*   **Monocular Prior Noise:** Using monocular depth networks (like MiDaS) can introduce noise. In some single-image reconstruction scenarios, this additional loss term was found to be noisy and harmful to reconstruction quality [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mse(tensor_a, tensor_b):
    return sum((a - b) ** 2 for a, b in zip(tensor_a, tensor_b)) / len(tensor_a)

def is_valid_depth(depth_tensor):
    return [d > 0 for d in depth_tensor]

def compute_depth_loss(rendered_depth, supervised_depth, ray_weights):
    squared_errors = [(r - s) ** 2 for r, s in zip(rendered_depth, supervised_depth)]
    weighted_errors = [w * e for w, e in zip(ray_weights, squared_errors)]
    return sum(weighted_errors) / len(weighted_errors)

def train_step_with_depth_supervision(model, batch, use_depth_loss, prior_point_cloud=None):
    rendered_color = model.render(batch['rays'])
    rendered_depth = model.render_depth(batch['rays'])
    total_loss = 0.0
    total_loss += compute_mse(rendered_color, batch['images'])
    if use_depth_loss and 'depths' in batch and batch['depths'] is not None:
        supervised_depth = batch['depths']
        ray_weights = batch['ray_weights']
        valid_mask = is_valid_depth(supervised_depth)
        if any(valid_mask):
            depth_loss = compute_depth_loss(
                [r for r, v in zip(rendered_depth, valid_mask) if v],
                [s for s, v in zip(supervised_depth, valid_mask) if v],
                [w for w, v in zip(ray_weights, valid_mask) if v]
            )
            total_loss += depth_loss
    # Backpropagate gradients to update model parameters [G]
    return total_loss
```

## Subtopics

### [Refined Depth for Geometry Supervision](19001-refined-depth-for-geometry-supervision.md)
A lightweight depth-regularization objective that refines local sharpness and depth consistency by combining rendered depths and input images. It is chosen when fast convergence and geometrically faithful surfaces are needed without sacrificing efficiency.

## Operating characteristics
*   **Time Complexity:** Adds minimal overhead to the training loop, primarily the computation of the depth loss term and its gradient, which is comparable to the photometric loss [S1, unofficial].
*   **Memory Complexity:** Requires storing depth maps for the dataset. If using monocular priors, the pre-trained network (e.g., MiDaS) must be loaded into memory, increasing VRAM usage [S3].
*   **Measured Performance:** In Gaussian Splatting, it results in better geometry and reduced floaters [S1, unofficial]. In few-shot NeRF, it is a valid strategy to improve performance [S2]. However, in single-image reconstruction, monocular depth supervision was found to be noisy and sometimes harmful [S3].
*   **Strengths:** Explicitly constrains geometry; reduces floaters; effective in few-shot settings [S1, unofficial][S2].
*   **Limitations:** Relies on the quality of depth priors; monocular priors can be noisy or scale-inconsistent; may be harmful if priors are inaccurate [S3].
*   **When to Use:** When geometry quality is critical and depth priors (estimated or ground truth) are available and reliable [S1, unofficial][S2].
*   **When Not to Use:** When depth priors are known to be inaccurate or scale-inconsistent, or in single-image reconstruction where monocular priors have been shown to be harmful [S3].

## Background
Depth Supervision was introduced as a method to address the lack of geometric constraints in NeRF, particularly in few-shot settings [S2]. DSNeRF demonstrated the effectiveness of adding sparse depth supervision [S2]. The technique has been adopted in Gaussian Splatting implementations to reduce artifacts like floaters [S1, unofficial]. However, early experiments with monocular depth priors in single-image reconstruction (e.g., RealFusion) noted that such losses could be noisy and detrimental [S3].

## Sources
[S1] Better Gaussian Splatting in Julia, https://pxl-th.github.io/blog/better-gs-julia/, fetched 2026-10-26 (unofficial)
[S2] GeoAug: Data Augmentation for Few-Shot NeRF with Geometry Constraints, https://doi.org/10.1007/978-3-031-19790-1_20, fetched 2026-10-29
[S3] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
