# Multi-stage Training with Pose Prediction

Also called: FineSplat training phases, Training and Inference Protocol, Two-stage Training with Pose-free Inference

## Overview
Multi-stage training with pose prediction addresses the instability of jointly optimizing camera poses and Gaussian attributes in feed-forward 3D Gaussian Splatting (3DGS) [S1, S2, unofficial]. By decoupling the learning of geometry and appearance from the learning of camera parameters, it prevents pose errors from corrupting the initial Gaussian distribution [S1, S2, unofficial]. It sets itself apart from single-stage end-to-end training by establishing a robust geometric prior before allowing pose refinement, and from static initialization methods by actively learning pose-aware corrections through distinct optimization phases [S1, S2, unofficial].

## How it works
The method partitions optimization into sequential stages, decoupling pose and attribute learning before jointly optimizing all parameters [S1, S2, unofficial].

### Inputs and Outputs
*   **Inputs:** RGB images of input views, ground-truth camera poses (for early stages), and target view images (for supervision).
*   **Outputs:** A set of 3D Gaussians (centers, covariances, colors, opacities) and, in later stages, predicted camera poses for target views.

### Data Structures
The Gaussian representation follows standard 3DGS [G]:
*   **Centers:** $\mathbf{c} \in \mathbb{R}^3$
*   **Covariance:** $\mathbf{\Sigma} \in \mathbb{R}^{3 \times 3}$ (parameterized as rotation $\mathbf{R} \in SO(3)$ and scale $\mathbf{s} \in \mathbb{R}^3$)
*   **Color:** SH coefficients $\mathbf{c}_{SH}$
*   **Opacity:** $\alpha \in [0, 1]$

### Training Stages

#### Stage 1: Geometry and Pose Initialization
The goal is to learn a coarse geometric structure and initial pose estimates [S1, S2, S3, unofficial].

1.  **Setup:** Initialize the Gaussian prediction network (e.g., pixel-aligned or patch-aligned decoder) and camera pose estimator [S1, S2, unofficial].
2.  **Forward Pass:**
    *   Input RGB images and ground-truth poses (or initial estimates) [S2, unofficial].
    *   Predict Gaussian attributes and camera poses for target views [S1, S2, unofficial].
    *   Render target views using standard 3DGS differentiable rasterization [G].
3.  **Loss Calculation:**
    *   Compute reconstruction loss between rendered and ground-truth target images [S1, S2, S3, unofficial].
    *   Compute camera loss supervising predicted poses against ground-truth poses (if available) [S1, S2, S3, unofficial].
    *   For RLSplat, include projection loss $\mathcal{L}_{proj}$ to reproject anchor Gaussians toward source patches, incorporating a cheirality penalty [S3, unofficial].
    *   Total Loss: $\mathcal{L} = \mathcal{L}_{recon} + \lambda \mathcal{L}_{perc} + \mathcal{L}_{cam} + \mathcal{L}_{proj} + \mathcal{L}_{locality}$ [S1, S3, unofficial].
4.  **Update:**
    *   Update only the attribute branch’s last $K$ Transformer blocks and Gaussian decoder [S2, unofficial].
    *   For RLSplat, train geometry backbone and decoder with random allocations [S3, unofficial].
    *   For FineSplat, train for 120K iterations, then replace pixel-aligned decoder with patch-aligned and fine-tune for 80K iterations [S1, unofficial].

#### Stage 2: Pose-Corrected Refinement
The goal is to refine Gaussian attributes using ground-truth poses, isolating attribute learning from pose errors [S1, S2, unofficial].

1.  **Setup:** Freeze Stage 1 parameters [S1, S2, unofficial].
2.  **Forward Pass:**
    *   Input RGB images and **ground-truth** camera poses [S1, S2, unofficial].
    *   Predict Gaussian attributes [S1, S2, unofficial].
    *   Render target views [S1, S2, unofficial].
3.  **Loss Calculation:**
    *   Supervise output at every step $i=1 \dots T$ (e.g., $T=4$) [S1, unofficial].
    *   Loss averaged over steps: $\mathcal{L} = \frac{1}{T} \sum_{i=1}^T (\mathcal{L}_2(\hat{I}^{(i)}, I) + \lambda \mathcal{L}_{perc}(\hat{I}^{(i)}, I))$ [S1, unofficial].
    *   Tokens are detached between steps to prevent gradient flow across refinement steps [S1, unofficial].
    *   For InfiniSplat, supervise input and disjoint target views [S2, unofficial].
4.  **Update:**
    *   Train feature projection and refiner [S2, unofficial].
    *   For RLSplat, add policy head initialized to uniform probabilities [S3, unofficial].

#### Stage 3: End-to-End Pose-Free Fine-Tuning
The goal is to enable pose-free inference by jointly optimizing all parameters [S1, S2, unofficial].

1.  **Setup:** Unfreeze all parameters, including camera pose estimator and Gaussian head [S1, S2, unofficial].
2.  **Forward Pass:**
    *   Input RGB images.
    *   Predict context and target cameras **without** ground-truth pose supervision [S1, S2, unofficial].
    *   Render target views [S1, S2, unofficial].
3.  **Loss Calculation:**
    *   No camera loss is used [S1, unofficial].
    *   Supervise Stage-1 Gaussians and final output [S1, unofficial].
    *   Loss averaged over steps $i=0 \dots T$ [S1, unofficial].
4.  **Update:**
    *   Fine-tune full model [S1, S2, unofficial].
    *   For RLSplat, optimize discrete allocations via policy loss $\mathcal{L}_{policy} = -J_{policy}$ [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

def train_multi_stage_pose_prediction(model, dataset, config):
    """
    Implements the multi-stage training protocol for 3D Gaussian Splatting with pose prediction.
    """
    # Standard 3DGS differentiable rasterization [G]
    def render(gaussians, cameras):
        return rasterize_3dgs(gaussians, cameras)

    # AdamW optimizer step with gradient clipping [G]
    def optimizer_step(optimizer, max_norm=1.0):
        nn.utils.clip_grad_norm_(optimizer.parameters(), max_norm)
        optimizer.step()

    # Cosine decay learning rate scheduler with optional warmup [G]
    def update_lr(optimizer, iteration, total_iters, warmup_iters=0, base_lr=1e-4):
        if iteration < warmup_iters:
            lr = base_lr * (iteration / max(warmup_iters, 1e-8))
        else:
            progress = (iteration - warmup_iters) / max(total_iters - warmup_iters, 1e-8)
            lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    # Stage 1: Geometry and Pose Initialization
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.05)
    for iteration in range(120000):
        optimizer.zero_grad()
        input_images, gt_poses, target_images = dataset.sample()
        gaussians, pred_poses = model.encode(input_images, gt_poses)
        rendered = render(gaussians, pred_poses)
        loss = compute_losses(rendered, target_images, pred_poses, gt_poses, model)
        loss.backward()
        optimizer_step(optimizer)
        update_lr(optimizer, iteration, 120000)

    # FineSplat Stage 1 fine-tune: replace decoder and continue
    if config.method == "FineSplat":
        model.replace_decoder("patch_aligned")
        for iteration in range(80000):
            optimizer.zero_grad()
            input_images, gt_poses, target_images = dataset.sample()
            gaussians, pred_poses = model.encode(input_images, gt_poses)
            rendered = render(gaussians, pred_poses)
            loss = compute_losses(rendered, target_images, pred_poses, gt_poses, model)
            loss.backward()
            optimizer_step(optimizer)
            update_lr(optimizer, iteration, 80000)

    # Stage 2: Pose-Corrected Refinement
    # Freeze Stage 1 parameters, train only refiner/feature projection [S1, S2, unofficial]
    for param in model.stage1.parameters():
        param.requires_grad = False
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05)
    for iteration in range(20000):
        optimizer.zero_grad()
        input_images, gt_poses, target_images = dataset.sample()
        gaussians = model.encode(input_images, gt_poses)
        current_gaussians = gaussians
        total_loss = 0
        for step in range(4):
            rendered = render(current_gaussians, gt_poses)
            loss_step = torch.nn.functional.mse_loss(rendered, target_images) + 0.2 * compute_lpips(rendered, target_images)
            total_loss += loss_step
            current_gaussians = model.refine(current_gaussians)
        total_loss /= 4
        total_loss.backward()
        optimizer_step(optimizer)
        update_lr(optimizer, iteration, 20000, warmup_iters=200)

    # Stage 3: End-to-End Pose-Free Fine-Tuning
    for param in model.parameters():
        param.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.05)
    for iteration in range(10000):
        optimizer.zero_grad()
        input_images, _, target_images = dataset.sample()
        gaussians, pred_poses = model.encode(input_images, use_gt_poses=False)
        current_gaussians = gaussians
        total_loss = 0
        for step in range(5):
            rendered = render(current_gaussians, pred_poses)
            loss_step = torch.nn.functional.mse_loss(rendered, target_images) + 0.2 * compute_lpips(rendered, target_images)
            total_loss += loss_step
            current_gaussians = model.refine(current_gaussians)
        total_loss /= 5
        total_loss.backward()
        optimizer_step(optimizer)
        update_lr(optimizer, iteration, 10000, warmup_iters=200)
        
    return model

def compute_losses(rendered, target, pred_poses, gt_poses, model):
    loss_recon = torch.nn.functional.l1_loss(rendered, target)
    loss_cam = torch.nn.functional.mse_loss(pred_poses, gt_poses)
    return loss_recon + loss_cam

def compute_lpips(img1, img2):
    # Standard LPIPS perceptual loss [G]
    return perceptual_loss_network(img1, img2)
```

### Parameters
*   **Learning Rates:**
    *   Stage 1: $2 \times 10^{-5}$ (FineSplat) [S1, unofficial].
    *   Stage 2: $1 \times 10^{-4}$ (FineSplat) [S1, unofficial].
    *   End-to-End: $2 \times 10^{-5}$ (FineSplat) [S1, unofficial].
*   **LR Schedule:**
    *   Stage 1: No warm-up, cosine decay to zero [S1, unofficial].
    *   Stage 2: 200-iteration linear warm-up, constant until 80%, cosine decay [S1, unofficial].
    *   End-to-End: 200-iteration linear warm-up, cosine decay [S1, unofficial].
*   **Optimizer:** AdamW, $\beta_1=0.9, \beta_2=0.95$, weight decay 0.05 (multi-dimensional params only), gradient clipping max norm 1.0 [S1, unofficial].
*   **Loss Weight:** $\lambda = 0.2$ for perceptual loss [S1, unofficial].
*   **Batch Size:** Varies by stage and GPU count (e.g., {4, 2, 1, 1} scenes per GPU for {6, 12, 24, 32} input views) [S1, unofficial].
*   **RLSplat Specifics:**
    *   Gaussian budget: Sampled from $[2048, 16384V]$ where $V$ is number of input views [S3, unofficial].
    *   $K_{anc} = K_{gs} = 16$ [S3, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** Use bfloat16 mixed precision to manage memory and speed [S1, unofficial].
*   **Pose Errors:** If Stage 1 poses are poor, Stage 2 refinement may fail to converge if not properly isolated [S1, unofficial].
*   **Cheirality:** Ensure projection loss includes cheirality penalty to prevent Gaussians behind the camera [S3, unofficial].
*   **Token Detachment:** In multi-step refinement, tokens must be detached between steps to prevent gradient flow across refinement steps [S1, unofficial].

## Subtopics

### RLSplat Training
RLSplat introduces a resource-linear budget control mechanism. It trains in two stages: Base Training (40,000 steps) with random allocations and full budget range $[2048, 16384V]$ to expose the decoder to diverse allocations, and Policy Training (5,000 steps) where a policy head is added and the model is fine-tuned with policy loss $\mathcal{L}_{policy} = -J_{policy}$ [S3, unofficial]. Budgets are skewed toward the lower end during policy training [S3, unofficial]. It uses projection loss $\mathcal{L}_{proj}$ with cheirality penalty and locality regularizers $\mathcal{L}_{vor}, \mathcal{L}_{offset}$ [S3, unofficial].

### InfiniSplat v2 Training
InfiniSplat v2 uses a two-branch architecture (geometry and attribute). Stage I trains the attribute branch with GT poses, supervising input and sampled target renderings with masked L1 and LPIPS losses [S2, unofficial]. Stage II freezes the reconstructor and trains the feature projection and refiner, using input-view losses for feedback and disjoint target views for supervision [S2, unofficial]. Inference supports pose-free mode using predicted cameras normalized by $s_{norm}$ [S2, unofficial].

### FineSplat Training
FineSplat uses a three-stage process. Stage 1 trains a pixel-aligned decoder for 120K iterations, then replaces it with a patch-aligned decoder for 80K iterations [S1, unofficial]. Stage 2 freezes Stage 1 and trains with GT poses, supervising output at every step $T=4$ with detached tokens [S1, unofficial]. End-to-end fine-tuning unfreezes all parameters, uses predicted cameras, and supervises Stage-1 Gaussians [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is significantly longer than single-stage methods due to multiple stages (e.g., 200K+ iterations for FineSplat) [S1, unofficial].
*   **Memory Complexity:** Requires sufficient GPU memory for mixed precision training and multi-step refinement (e.g., storing intermediate Gaussians for $T$ steps) [S1, unofficial].
*   **Performance:** Improves novel-view synthesis quality, especially at low Gaussian budgets, by ensuring stable pose and geometry initialization [S3, unofficial].
*   **Strengths:** Robust to initial pose errors, enables pose-free inference, improves detail reconstruction [S1, S2, S3, unofficial].
*   **When to Use:** When high-quality novel-view synthesis is required, especially with limited Gaussian budgets or uncalibrated input views [S1, S3, unofficial].
*   **When Not to Use:** When training time is constrained or input views are well-calibrated and abundant [S1, unofficial].

## Background
Multi-stage training with pose prediction originated from the challenges of feed-forward 3D Gaussian Splatting, where joint optimization of poses and attributes leads to instability [S1, S2, S3, unofficial]. FineSplat [S1, unofficial] and InfiniSplat v2 [S2, unofficial] introduced decoupled training phases to separate pose and attribute learning. RLSplat [S3, unofficial] extended this with a policy-based allocation strategy. These methods build on the principles of progressive and multi-stage training [9966-progressive-and-multi-stage-training.md].

## Sources
[S1] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
[S3] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.27712, fetched 2026-10-26 (unofficial)
