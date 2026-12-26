# Training Loss Computation with Huber and Masking

Also called: NeRF training loss, RGB and TV loss calculation

## Overview
This method computes the photometric training loss for differentiable volume rendering using a Huber loss base with validity masking [S1, unofficial]. It differs from its parent [Masked and Weighted Losses](15713-masked-and-weighted-losses.md) by specifying the exact Huber formulation and background blending for ground truth alignment, and from [Masked Volume Metrics](1927-masked-volume-metrics.md) by focusing on the optimization objective rather than evaluation metrics [S1, unofficial].

## How it works
**Inputs:** Predicted RGBD tensor from `render_rays_train` (shape $N \times 4$), ground truth RGBA image array, background color `bg`, validity mask `ray_is_valid` (boolean array of size $N$), and `batch_metrics` containing `n_valid_rays` [S1, unofficial].
**Outputs:** Scalar loss value $L_{rgb}$ [S1, unofficial].
**Data Structures:** `batch_metrics` dictionary containing `ray_is_valid` (boolean array) and `n_valid_rays` (scalar integer) [S1, unofficial].

**Steps:**
1. Split the predicted RGBD tensor into RGB and depth components: `pred_rgbs` and `pred_depths` [S1, unofficial].
2. Blend the ground truth RGBA image with the background color to match rendering conditions: `gt_rgbs = blend_rgba(gt_rgba, bg)` [S1, unofficial].
3. Compute the per-ray Huber loss for RGB with $\delta=0.1$, apply the validity mask `ray_is_valid`, and average over valid rays [S1, unofficial].
4. Aggregate loss components using tree reduction [S1, unofficial].

**Formulas:**
The Huber loss for a scalar difference $d$ with threshold $\delta$ is:
$$ L_{Huber}(d, \delta) = \begin{cases} \frac{d^2}{2\delta} & \text{if } |d| \le \delta \\ |d| - \frac{\delta}{2} & \text{if } |d| > \delta \end{cases} $$
where $\delta$ is the Huber threshold [S1, unofficial].
The aggregated loss is:
$$ L_{rgb} = \frac{1}{N_{valid}} \sum_{i=1}^N M_{valid, i} \cdot \frac{1}{3} \sum_{c=1}^3 L_{Huber}(\hat{y}_{rgb, i, c} - \hat{y}_{gt, i, c}, \delta) $$
where $N_{valid} = \sum_{i=1}^N M_{valid, i}$ is the count of valid rays, $M_{valid, i}$ is the validity mask value for ray $i$, and $c$ indexes the RGB channels [S1, unofficial].

**Parameters:**
- $\delta$ (Huber threshold): $0.1$ [S1, unofficial].
- Background color `bg`: Passed directly from the dataset configuration [S1, unofficial].

**Edge cases and pitfalls:**
- If $N_{valid} = 0$, the loss is defined as $0.0$ to prevent NaN gradients [G].
- The Huber loss smooths large errors, but the choice of $\delta$ directly scales the gradient magnitude for errors exceeding the threshold [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_huber_masked_loss(pred_rgbs, gt_rgba, bg_color, ray_is_valid, n_valid_rays):
    # pred_rgbs: list of lists of shape (N, 3)
    # gt_rgba: list of lists of shape (N, 4)
    # bg_color: list of length 3
    # ray_is_valid: list of booleans of length N
    # n_valid_rays: integer
    
    delta = 0.1
    total_loss = 0.0

    for i in range(len(pred_rgbs)):
        # Step 1 & 2: Blend ground truth RGB with background
        alpha = gt_rgba[i][3]
        gt_rgb = gt_rgba[i][:3]
        blended_gt = [gt_rgb[c] * alpha + bg_color[c] * (1.0 - alpha) for c in range(3)]

        # Step 3: Compute per-channel Huber loss and average over channels
        channel_losses = []
        for c in range(3):
            diff_c = pred_rgbs[i][c] - blended_gt[c]
            abs_diff_c = abs(diff_c)
            quadratic_c = min(abs_diff_c, delta)
            linear_c = abs_diff_c - quadratic_c
            loss_c = (quadratic_c ** 2) / (2.0 * delta) + delta * linear_c
            channel_losses.append(loss_c)
        loss_per_ray = sum(channel_losses) / 3.0

        # Masking
        if ray_is_valid[i]:
            total_loss += loss_per_ray

    # Step 4: Aggregation
    if n_valid_rays > 0:
        loss_rgb = total_loss / n_valid_rays
    else:
        loss_rgb = 0.0

    return loss_rgb
```

## Subtopics

### Convergence Hinge Loss
A regularization term used in sparse voxel grid generators (e.g., VoxGRAF) to prevent the model from collapsing to only foreground or only background generation [S2]. It enforces a minimum coverage fraction for both foreground and background masks [S2]. It differs from standard photometric loss by operating on the mask values themselves rather than pixel colors [S2]. Choose this when using a two-generator architecture (foreground/background) that requires balanced spatial coverage [S2].

**Formula:**
Foreground convergence loss:
$$ L_{cvg}^{fg} = \lambda_{cvg}^{fg} \max\left(0, \eta_{fg} - \frac{1}{|S|} \sum_{i \in S} \hat{m}_{mask}^{fg}[i]\right) $$
Background convergence loss:
$$ L_{cvg}^{bg} = \lambda_{cvg}^{bg} \max\left(0, \eta_{bg} - \frac{1}{|S|} \sum_{i \in S} (1 - \hat{m}_{mask}^{bg}[i])\right) $$
where $\hat{m}_{mask}^{fg}[i]$ and $\hat{m}_{mask}^{bg}[i]$ are the predicted foreground and background mask values for sample $i$, and $|S|$ is the number of samples [S2].

**Parameters:**
- $\eta_{fg}$ (min foreground coverage): $0.4$ for AFHQ and FFHQ, $0.1$ for Carla [S2].
- $\eta_{bg}$ (min background coverage): $0.1$ [S2].
- $\lambda_{cvg}^{fg}, \lambda_{cvg}^{bg}$ (weights): $0.1$ [S2].

## Operating characteristics
Not given in the sources.

## Background
Originated from the implementation details of JAX-based NeRF variants (e.g., jaxngp) and sparse voxel synthesis models like VoxGRAF [S1, unofficial][S2]. The convergence hinge loss was introduced in VoxGRAF to stabilize the training of sparse voxel generators [S2].

## Sources
[S1] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S2] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
