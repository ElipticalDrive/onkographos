# Test-Time Two-Stage Optimization

Also called: Test-time pose and appearance optimization

## Overview
Test-time two-stage optimization is a post-training procedure that refines camera poses and appearance embeddings on a held-out test set to handle unconstrained image collections with varying lighting and transient objects [S1, unofficial]. It decouples geometric alignment from photometric appearance fitting to prevent overfitting to test-time transients and avoid local minima from noisy initial poses [S1, unofficial][S2, unofficial].

## How it works
The method operates in two distinct stages [S1, unofficial]. Stage 1 optimizes camera poses and appearance embeddings while freezing all other network parameters [S1, unofficial]. Stage 2 optimizes appearance embeddings while freezing the optimized poses [S1, unofficial]. This separation ensures that geometric errors are resolved before appearance-specific features are learned, and prevents information leakage during evaluation [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Pre-trained NeRF model parameters $\Theta$ (frozen) [S1, unofficial].
    *   Test image set $I_{test} = \{I_1, \dots, I_N\}$ [S1, unofficial].
    *   Initial camera poses $P_{init}$ (derived from Procrustes alignment of training poses to ground-truth training poses, applied to ground-truth test poses) [S1, unofficial].
    *   Appearance embeddings $E$ (initialized randomly or zeroed) [S1, unofficial].
*   **Outputs:**
    *   Refined camera poses $P^*$ [S1, unofficial].
    *   Refined appearance embeddings $E^*$ [S1, unofficial].

### Data Structures
*   **Pose Parameters:** For each test image $i$, a 6-DoF pose vector $p_i \in \mathbb{R}^6$ (rotation axis-angle or quaternion + translation vector) [S1, unofficial].
*   **Appearance Embeddings:** A learnable vector $e_i \in \mathbb{R}^d$ per test image [S1, unofficial].
*   **Ray Sampling:** 1024 rays per iteration, sampled uniformly across the test image resolution [S1, unofficial].
*   **NeRF Sampling:** 128 points for the coarse model and 128 points for the fine model per ray [S1, unofficial].

### Steps

#### Stage 1: Pose Optimization
1.  **Freeze Weights:** Freeze all NeRF network weights $\Theta$ [S1, unofficial].
2.  **Initialize:** Initialize pose parameters $P$ using Procrustes analysis. Compute an alignment matrix $M$ from trained poses to ground-truth training poses, then apply $M$ to ground-truth test poses to initialize $P$ [S1, unofficial]. Initialize appearance embeddings $E$ randomly or to zero [S1, unofficial].
3.  **Optimize:** Minimize the photometric loss $\mathcal{L}_{rgb}$ with respect to $P$ and $E$ [S1, unofficial].
    *   **Learning Rate:** $1 \times 10^{-4}$ for poses, $5 \times 10^{-3}$ for appearance embeddings [S1, unofficial].
    *   **Iterations:** 20,000 iterations [S1, unofficial].
    *   **Sampling:** 1024 rays/iteration, 128 coarse + 128 fine points/ray [S1, unofficial].

#### Stage 2: Appearance Optimization
1.  **Freeze Poses:** Freeze the optimized pose parameters $P^*$ from Stage 1 [S1, unofficial].
2.  **Re-initialize Embeddings:** Re-initialize appearance embeddings $E$ to prevent them from retaining Stage 1 biases [S1, unofficial].
3.  **Split Data:** Divide test images into a training subset (left half) and an evaluation subset (right half) to prevent information leakage [S1, unofficial].
4.  **Optimize:** Minimize $\mathcal{L}_{rgb}$ with respect to $E$ only, using the training subset [S1, unofficial].
    *   **Learning Rate:** $1 \times 10^{-1}$ for appearance embeddings [S1, unofficial].
    *   **Epochs:** 20 epochs [S1, unofficial].
    *   **No Decay:** No learning rate decay is applied [S1, unofficial].
5.  **Evaluate:** Compute metrics (PSNR, SSIM, LPIPS) only on the evaluation subset [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def test_time_two_stage_optimization(neural_nerf, test_images, initial_poses, train_poses, gt_train_poses):
    """
    Implements the two-stage test-time optimization for NeRF.
    
    Args:
        neural_nerf: Pre-trained NeRF model (weights frozen).
        test_images: List of test images [I_1, ..., I_N].
        initial_poses: Initial camera poses for test images.
        train_poses: Poses of training images.
        gt_train_poses: Ground-truth poses of training images.
        
    Returns:
        refined_poses: Optimized camera poses.
        refined_embeddings: Optimized appearance embeddings.
        psnr, ssim, lpips: Evaluation metrics on the right half.
    """
    
    # --- Stage 1: Pose Optimization ---
    
    # 1. Initialize parameters
    # Procrustes alignment from train poses to GT train poses, applied to GT test poses
    poses = procrustes_align(initial_poses, train_poses, gt_train_poses)
    
    # Initialize appearance embeddings (random or zero)
    embeddings = np.random.randn(len(test_images), neural_nerf.embedding_dim)
    
    # Freeze NeRF weights
    neural_nerf.freeze_weights()
    
    # Optimizers for Stage 1
    optimizer_pose = Adam(poses, lr=1e-4)
    optimizer_embed = Adam(embeddings, lr=5e-3)
    
    # Stage 1 Hyperparameters
    num_iterations_stage1 = 20000
    rays_per_iter = 1024
    points_coarse = 128
    points_fine = 128
    
    for i in range(num_iterations_stage1):
        # Sample rays
        rays = sample_rays(test_images, rays_per_iter)
        
        # Render using current poses and embeddings
        rendered_colors = neural_nerf.render(rays, poses, embeddings, 
                                             points_coarse=points_coarse, 
                                             points_fine=points_fine)
        
        # Compute photometric loss against ground truth
        gt_colors = get_gt_colors(rays, test_images)
        loss = l1_loss(rendered_colors, gt_colors)
        
        # Backpropagate
        optimizer_pose.zero_grad()
        optimizer_embed.zero_grad()
        loss.backward()
        
        optimizer_pose.step()
        optimizer_embed.step()
        
    refined_poses = poses
    
    # --- Stage 2: Appearance Optimization ---
    
    # 1. Freeze poses (detach from computation graph or freeze optimizer)
    
    # 2. Re-initialize embeddings
    embeddings = np.random.randn(len(test_images), neural_nerf.embedding_dim)
    
    # 3. Split data to prevent leakage
    mid_idx = len(test_images) // 2
    train_images = test_images[:mid_idx]
    eval_images = test_images[mid_idx:]
    
    # Optimizer for Stage 2
    optimizer_embed_stage2 = Adam(embeddings, lr=1e-1)
    
    # Stage 2 Hyperparameters
    num_epochs_stage2 = 20
    
    for epoch in range(num_epochs_stage2):
        # Sample rays from training subset only
        rays = sample_rays(train_images, rays_per_iter)
        
        # Render with fixed poses, optimized embeddings
        rendered_colors = neural_nerf.render(rays, refined_poses, embeddings,
                                             points_coarse=points_coarse, 
                                             points_fine=points_fine)
        
        gt_colors = get_gt_colors(rays, train_images)
        loss = l1_loss(rendered_colors, gt_colors)
        
        optimizer_embed_stage2.zero_grad()
        loss.backward()
        optimizer_embed_stage2.step()
        
    refined_embeddings = embeddings
    
    # --- Evaluation ---
    # Evaluate only on the right half (eval_images) to report metrics
    eval_rays = sample_rays(eval_images, rays_per_iter)
    eval_rendered = neural_nerf.render(eval_rays, refined_poses, refined_embeddings,
                                       points_coarse=points_coarse, 
                                       points_fine=points_fine)
    eval_gt = get_gt_colors(eval_rays, eval_images)
    
    psnr = compute_psnr(eval_rendered, eval_gt)
    ssim = compute_ssim(eval_rendered, eval_gt)
    lpips = compute_lpips(eval_rendered, eval_gt)
    
    return refined_poses, refined_embeddings, psnr, ssim, lpips

# --- Helper Definitions ---

def procrustes_align(P_test, P_train, P_train_gt):
    """
    Computes the optimal rigid transformation (rotation R, translation t) 
    that aligns P_train to P_train_gt using Procrustes analysis, 
    then applies [R|t] to P_test. Returns aligned poses. [G]
    """
    # Standard SVD-based rigid alignment: compute R, t minimizing ||R*P_train + t - P_train_gt||_F
    # Returns P_test transformed by the computed R and t.
    pass

def initialize_embeddings(num_images, dim):
    """Initializes a tensor of shape (num_images, dim) with random or zero values."""
    pass

class Adam:
    """Standard Adam optimizer [G]."""
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.state = {}
    def zero_grad(self):
        for p in self.params:
            p.grad = None
    def step(self):
        # Standard Adam update step [G]
        pass

def sample_rays(images, num_rays):
    """Randomly selects pixel coordinates from images and casts rays using the current camera model."""
    pass

def get_gt_colors(rays, images):
    """Extracts ground-truth pixel colors corresponding to the sampled ray origins."""
    pass

def l1_loss(pred, target):
    """Computes the mean L1 loss: mean(|pred - target|)."""
    pass

def compute_psnr(pred, target):
    """Computes Peak Signal-to-Noise Ratio [G]."""
    pass

def compute_ssim(pred, target):
    """Computes Structural Similarity Index [G]."""
    pass

def compute_lpips(pred, target):
    """Computes Learned Perceptual Image Patch Similarity [G]."""
    pass
```

### Edge Cases and Pitfalls
*   **Information Leakage:** If appearance embeddings are optimized on the entire test set and evaluated on the same set, the model may overfit to transient objects or noise, inflating metrics [S1, unofficial]. Solution: Split test images into training and evaluation halves [S1, unofficial].
*   **Local Minima in Pose:** Poor initial poses can cause the optimizer to converge to incorrect geometries [S1, unofficial]. Solution: Use Procrustes analysis for initialization [S1, unofficial].
*   **Transient Objects:** Standard NeRFs cannot handle transient objects (e.g., moving people) well [S1, unofficial]. Appearance embeddings help model these variations, but they must be decoupled from pose to avoid confusing transient appearance changes with camera motion [S1, unofficial].

## Subtopics

### Stage I: Geometric Warmup
A decoupled optimization phase used in 3D Gaussian Splatting (3DGS) variants (e.g., CADSplat) to align camera poses and CAD shape to silhouettes before photometric optimization [S2, unofficial]. It prevents local minima from noisy initialization by splitting Stage I into two sub-phases:
1.  **Pose-Only (Iterations 0–3,000):** Optimize only camera pose delta. Deformation network is disabled. Per-splat means and normal-aligned rotations are frozen [S2, unofficial].
2.  **Pose-Plus-Deformation (Iterations 3,000–6,000):** Enable deformation network. Jointly optimize pose and deformation using mask alignment loss $L_{mask} = \|A - M_{GT}\|_1$, where $A$ is the rendered alpha channel and $M_{GT}$ is the ground-truth object mask [S2, unofficial].
*   **Parameters:** Pose correction learning rate $5 \times 10^{-4}$, deformation learning rate $1.6 \times 10^{-5}$, optimizer Adam [S2, unofficial].
*   **When to choose:** When using 3DGS with CAD models and sparse views, where joint learning of pose, deformation, and color from noisy initialization leads to local minima [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(I \cdot R \cdot P)$, where $I$ is iterations, $R$ is rays per iteration, and $P$ is points per ray [G]. Stage 1 takes 20k iterations, Stage 2 takes 20 epochs [S1, unofficial].
*   **Memory Complexity:** $O(N \cdot d)$ for appearance embeddings, where $N$ is number of test images and $d$ is embedding dimension [G]. NeRF weights are frozen, so no gradient storage is allocated for them [S1, unofficial].
*   **Strengths:** Handles unconstrained image collections with varying lighting and transients [S1, unofficial].
*   **Limitations:** Requires significant test-time compute. Sensitive to initialization quality [S1, unofficial].
*   **When to use:** Post-processing for high-quality novel view synthesis on held-out test sets with unknown poses or varying appearance [S1, unofficial].
*   **When not to use:** Real-time rendering, online SLAM, or when poses are already accurately known [S1, unofficial].

## Background
Test-time two-stage optimization was introduced in the context of unconstrained NeRF training to address the limitations of methods like BARF (which only optimizes poses) and NeRF-W (which only optimizes appearance) [S1, unofficial]. It allows for the simultaneous refinement of geometry and appearance, which is critical for real-world image collections [S1, unofficial]. The approach builds on the principle of differentiable rendering, where gradients can be backpropagated through the ray marching process to update pose and appearance parameters [G].

## Sources
[S1] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)
[S2] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
