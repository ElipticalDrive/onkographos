# LangSplat Training Procedure

Also called: LangSplat Optimization

## Overview
LangSplat is a training method for 3D Gaussian Splatting that incorporates language features into the rendering pipeline, enabling semantic understanding alongside photometric rendering [S1, unofficial]. It distinguishes itself from sibling methods by directly optimizing Gaussian attributes against ground-truth language features extracted from foundation models, rather than relying solely on class labels or distillation without explicit feature-level supervision [S1, unofficial]. Unlike methods that preserve densification for geometric refinement, LangSplat explicitly disables densification and pruning when language feature loss is active, treating the semantic field as a static attribute during optimization [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Initial 3D Gaussian scene parameters, an optional scene checkpoint, a background color, a language feature directory path (`dataset.lf_path`), and hyperparameters (`opt.include_feature`, `opt.lambda_dssim`, `opt.densify_until_iter`, `opt.densify_from_iter`, `opt.densification_interval`, `opt.opacity_reset_interval`, `opt.densify_grad_threshold`, `dataset.feature_level`) [S1, unofficial].
**Outputs:** Updated Gaussian parameters and scene state saved as checkpoints [S1, unofficial].

### Data Structures
The evidence does not specify exact memory layouts or bit-packing for the augmented Gaussian attributes [S1, unofficial]. The rendering pipeline computes both color and semantic features using the standard front-to-back alpha blending rasterization used in 3D Gaussian Splatting [G].

### Training Loop
1. Initialize Gaussians and scene [S1, unofficial].
2. Load checkpoint if provided [S1, unofficial].
3. Set background color [S1, unofficial].
4. Initialize CUDA timing events [S1, unofficial].
5. Loop over iterations [S1, unofficial].
6. Update learning rate [S1, unofficial].
7. Increase spherical harmonic (SH) degree every 1000 iterations [S1, unofficial].
8. Pick a random camera [S1, unofficial].
9. Render scene to get image, language feature, viewspace points, visibility filter, radii [S1, unofficial].
10. Compute loss based on `opt.include_feature` [S1, unofficial]. If true, compute L1 loss between rendered language feature and ground truth language feature [S1, unofficial]. If false, compute L1 and SSIM loss against ground truth image [S1, unofficial].
11. Backpropagate [S1, unofficial].
12. Update EMA loss [S1, unofficial].
13. Log and save [S1, unofficial].
14. Densify and prune if not including feature [S1, unofficial].
15. Step optimizer [S1, unofficial].
16. Save checkpoint [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from torchvision.ops import ssim as compute_ssim

def render(viewpoint_cam, gaussians, pipe, background, opt):
    """Performs standard 3DGS front-to-back alpha blending rasterization for color and language features, returning the required tuple [G]."""
    pass

class EMA:
    def __init__(self, decay=0.99):
        self.decay = decay
        self.val = 0.0
    def update(self, x):
        self.val = self.decay * self.val + (1.0 - self.decay) * x

def train_langsplat(gaussians, viewpoint_cam, pipe, background, opt, dataset, iteration, optimizer, scene, base_lr):
    # Update learning rate [G]
    for param_group in optimizer.param_groups:
        param_group['lr'] = base_lr * (0.1 ** (iteration // 10000))

    # Increase SH degree every 1000 iterations
    if iteration % 1000 == 0:
        gaussians.oneupSHdegree()

    # Render scene
    render_pkg = render(viewpoint_cam, gaussians, pipe, background, opt)
    image, language_feature, viewspace_point_tensor, visibility_filter, radii = render_pkg

    # Compute loss
    if opt.include_feature:
        gt_language_feature, language_feature_mask = viewpoint_cam.get_language_feature(
            language_feature_dir=dataset.lf_path,
            feature_level=dataset.feature_level
        )
        Ll1 = F.l1_loss(language_feature * language_feature_mask, gt_language_feature * language_feature_mask)
        loss = Ll1
    else:
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = F.l1_loss(image, gt_image)
        Lssim = 1.0 - compute_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), window_size=11).squeeze()
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * Lssim

        # Densification and pruning logic
        if iteration < opt.densify_until_iter:
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter],
                radii[visibility_filter]
            )
            gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

            if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                gaussians.densify_and_prune(
                    opt.densify_grad_threshold,
                    0.005,
                    scene.cameras_extent,
                    size_threshold
                )

            if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                gaussians.reset_opacity()

    # Backpropagate and optimize
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Log and save
    ema_loss.update(loss.item())
    print(f"Iter {iteration}: Loss {loss.item()}")
    torch.save(gaussians.state_dict(), f"checkpoint_{iteration}.pth")
```

### Parameters
*   `opt.include_feature` (bool): Whether to train with language feature loss [S1, unofficial].
*   `opt.lambda_dssim` (float): Weight for SSIM loss component [S1, unofficial].
*   `opt.densify_until_iter` (int): Iteration after which densification stops [S1, unofficial].
*   `opt.densify_from_iter` (int): Iteration after which densification begins [S1, unofficial].
*   `opt.densification_interval` (int): Interval between densification steps [S1, unofficial].
*   `opt.opacity_reset_interval` (int): Interval for resetting opacity [S1, unofficial].
*   `opt.densify_grad_threshold` (float): Gradient threshold for densification [S1, unofficial].
*   `dataset.feature_level` (int): Level of language feature to use [S1, unofficial].
*   `dataset.lf_path` (str): Path to language feature directory [S1, unofficial].

### Edge Cases and Pitfalls
*   **Densification Disabled:** When `opt.include_feature` is true, densification and pruning are explicitly disabled to prevent altering the semantic attribute distribution [S1, unofficial].
*   **Checkpoint Loading:** If loading a checkpoint with 12 model parameters, `opt.include_feature` must be true; otherwise, `first_iter` is reset to 0 [S1, unofficial].
*   **Precision:** Language features are typically normalized (e.g., CLIP embeddings divided by their norm) to ensure stable loss computation [S1, unofficial].
*   **Masking:** Language feature masks are used to ignore invalid regions (e.g., background or out-of-bounds pixels) during L1 loss computation [S1, unofficial].

## Operating characteristics
Densification and pruning are disabled when `opt.include_feature` is true [S1, unofficial].

## Background
LangSplat is a training procedure implemented in the LangSplat repository [S1, unofficial]. It builds on [3D Gaussian Splatting](15436-fast-splat.md) to incorporate language features, enabling semantic segmentation and understanding in 3D scenes [S1, unofficial]. The method uses CLIP embeddings as ground-truth language features and optimizes Gaussian attributes to match these features during rendering [S1, unofficial].

## Sources
[S1] minghanqin/LangSplat, https://github.com/minghanqin/LangSplat, fetched 2026-10-27 (unofficial)
