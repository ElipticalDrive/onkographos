# Principled Uncertainty Pruning

Also called: Fisher Information-based pruning score, PUP 3D-GS, PUP 3D-GS Pruning Score & Pipeline, Principled Uncertainty Pruning for 3D Gaussian Splatting

## Overview
Principled Uncertainty Pruning (PUP) is a post-hoc compression method for pretrained 3D Gaussian Splatting (3D-GS) models that removes Gaussians with low sensitivity to reconstruction error [S1]. Unlike heuristic-based pruning that relies on opacity or visibility thresholds, PUP computes a principled uncertainty score from the Fisher Information matrix of spatial parameters [S1]. It employs a multi-round prune-refine pipeline to achieve up to 90% compression while preserving visual fidelity and foreground details better than single-round approaches [S1].

## How it works
**Inputs:** A converged 3D-GS model (set of Gaussians $\mathcal{G}$), training views (images $\mathcal{I}$ and camera poses $\Phi$) [S1].
**Outputs:** A pruned set of Gaussians $\mathcal{G}'$ and a fine-tuned model [S1].

**Data Structures:**
*   **Gaussian Parameters:** Each Gaussian $k$ has a mean $\mu_k \in \mathbb{R}^3$ and scale parameters (typically represented as a diagonal covariance or 3 scale values $s_k \in \mathbb{R}^3$) [S1]. The method focuses exclusively on these 6 spatial parameters per Gaussian [S1].
*   **Fisher Matrix:** For each Gaussian, a $6 \times 6$ block of the Fisher Information matrix is computed [S1].
*   **Pruning Score:** A scalar value per Gaussian, defined as the log-determinant of its corresponding Fisher block [S1].

**Step-by-Step Method:**

1.  **Compute Reconstruction Loss:** Calculate the L2 error over the training images [S1].
    $$L_2 = \frac{1}{2} \sum_{\phi \in \mathcal{P}_{gt}} \|I_{\mathcal{G}}(\phi) - I_{gt}\|_2^2$$
    where $I_{\mathcal{G}}(\phi)$ is the rendered image at pose $\phi$ using Gaussians $\mathcal{G}$, and $I_{gt}$ is the ground truth image [S1].

2.  **Approximate Hessian via Fisher Information:**
    The full Hessian of the loss with respect to Gaussian parameters $\mathcal{G}$ is:
    $$\nabla_{\mathcal{G}}^2 L_2 = \sum_{\phi \in \mathcal{P}_{gt}} \nabla_{\mathcal{G}} I_{\mathcal{G}}(\phi) \nabla_{\mathcal{G}} I_{\mathcal{G}}(\phi)^T + (I_{\mathcal{G}}(\phi) - I_{gt}) \nabla_{\mathcal{G}}^2 I_{\mathcal{G}}(\phi)$$
    On a converged model, the residual term $(I_{\mathcal{G}} - I_{gt})$ approaches zero, causing the second-order term to vanish [S1]. The Hessian is approximated by the Fisher Information matrix:
    $$\nabla_{\mathcal{G}}^2 L_2 \approx \sum_{\phi \in \mathcal{P}_{gt}} \nabla_{\mathcal{G}} I_{\mathcal{G}}(\phi) \nabla_{\mathcal{G}} I_{\mathcal{G}}(\phi)^T$$

3.  **Compute Block-Wise Fisher Matrix:**
    Instead of computing the full $N \times N$ Hessian (where $N$ is the number of Gaussians), compute a block-diagonal approximation focusing only on the spatial parameters (mean $\mu$ and scale $s$) for each Gaussian [S1]. This results in a $6 \times 6$ matrix $F_k$ for each Gaussian $k$ [S1].
    *   Exclude rotation parameters to reduce memory usage (a $10 \times 10$ matrix increases memory by 2.78×) [S1].
    *   Exclude RGB color parameters, as they correlate with visibility rather than reconstruction error sensitivity [S1].

4.  **Calculate Pruning Score:**
    The sensitivity score (uncertainty) for Gaussian $k$ is the log-determinant of its Fisher block:
    $$\text{Score}_k = \log \det(F_k)$$
    This score represents the entropy of the second-order Laplace approximation of the posterior distribution for that Gaussian's parameters [S1]. Lower scores indicate higher uncertainty (the parameter can be perturbed more without affecting loss), making the Gaussian a candidate for removal [S1].

5.  **Multi-Round Prune-Refine Pipeline:**
    *   **Round 1:** Prune the bottom 80% of Gaussians based on $\text{Score}_k$ [S1]. Fine-tune the remaining 20% for 5,000 iterations to recover quality [S1].
    *   **Round 2:** Prune the bottom 50% of the *remaining* Gaussians [S1]. Fine-tune for another 5,000 iterations [S1].
    *   Total pruning: ~90%. Total fine-tuning: 10,000 steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def principled_uncertainty_pruning(gaussians, training_views, num_rounds=2, round1_prune_pct=0.8, round2_prune_pct=0.5, fine_tune_iters=5000):
    """
    gaussians: List of Gaussian objects, each with attributes:
               - mean: (3,) array
               - scale: (3,) array
    training_views: List of tuples (image, camera_pose)
    """
    import math
    import numpy as np

    # Step 1: Compute Fisher Information Matrix blocks for all Gaussians
    fisher_blocks = []
    for g in gaussians:
        fisher_block = np.zeros((6, 6))
        
        # Accumulate gradients over all training views
        for image, pose in training_views:
            # [G] Compute gradient of rendered image w.r.t. Gaussian spatial parameters 
            # via automatic differentiation through the differentiable splatting function.
            dI_d_mean, dI_d_scale = compute_splatting_gradients(g, pose)
            
            # Flatten gradients for the 6 spatial params
            grad_vec = np.concatenate([dI_d_mean.flatten(), dI_d_scale.flatten()])
            
            # Outer product for Fisher approximation
            fisher_block += np.outer(grad_vec, grad_vec)
            
        fisher_blocks.append(fisher_block)
        
    # Step 2: Compute Pruning Scores (Log Determinant)
    scores = []
    for block in fisher_blocks:
        try:
            log_det = math.log(np.linalg.det(block))
        except ValueError:
            log_det = -float('inf') # Handle singular matrices
        scores.append(log_det)
        
    scores = np.array(scores)
    
    # Step 3: Multi-Round Pruning
    current_gaussians = gaussians
    current_fisher_blocks = fisher_blocks
    current_scores = scores
    
    for round_idx in range(num_rounds):
        prune_pct = round1_prune_pct if round_idx == 0 else round2_prune_pct
            
        # Determine threshold to prune bottom percentage (lowest scores)
        threshold = np.percentile(current_scores, prune_pct * 100)
        
        # Identify Gaussians to keep (scores > threshold)
        keep_mask = current_scores > threshold
        
        # Prune
        current_gaussians = [g for g, m in zip(current_gaussians, keep_mask) if m]
        current_fisher_blocks = [b for b, m in zip(current_fisher_blocks, keep_mask) if m]
        current_scores = current_scores[keep_mask]
        
        # Fine-tune remaining Gaussians
        # [G] Update Gaussian parameters via gradient descent on L2 loss for fine_tune_iters steps
        current_gaussians = fine_tune(current_gaussians, training_views, fine_tune_iters)
        
        # Recompute Fisher blocks for the next round
        fisher_blocks = []
        scores = []
        for g in current_gaussians:
            fisher_block = np.zeros((6, 6))
            for image, pose in training_views:
                # [G] Compute gradient of rendered image w.r.t. Gaussian spatial parameters 
                # via automatic differentiation through the differentiable splatting function.
                dI_d_mean, dI_d_scale = compute_splatting_gradients(g, pose)
                grad_vec = np.concatenate([dI_d_mean.flatten(), dI_d_scale.flatten()])
                fisher_block += np.outer(grad_vec, grad_vec)
            fisher_blocks.append(fisher_block)
            try:
                scores.append(math.log(np.linalg.det(fisher_block)))
            except ValueError:
                scores.append(-float('inf'))
                
        current_fisher_blocks = fisher_blocks
        current_scores = np.array(scores)
        
    return current_gaussians
```

**Parameters:**
*   **Pruning Percentages:** 80% in Round 1, 50% in Round 2 [S1].
*   **Fine-Tuning Iterations:** 5,000 per round [S1].
*   **Patch Size:** Sensitivity scores can be computed over image patches (2×2, 4×4, or 8×8 pixels) [S1]. Default is 4×4 [S1].
*   **Parameters Included:** Only mean (3) and scale (3) [S1].

**Edge Cases and Pitfalls:**
*   **Convergence Requirement:** The method assumes the scene is fully converged [S1]. The Fisher approximation relies on a small L1 residual; pruning before convergence degrades accuracy [S1].
*   **Memory Constraints:** Including rotation parameters expands the Fisher matrix to $10 \times 10$, increasing memory by 2.78× [S1]. This may cause out-of-memory errors on 16GB GPUs (e.g., RTX A4000) [S1].
*   **Color Parameters:** Using RGB color parameters for the score degrades quality, as it correlates with visibility rather than error sensitivity [S1].

## Operating characteristics
*   **Memory Complexity:** Memory requirement scales linearly with the number of Gaussians $N$, specifically proportional to $N \times 36$ bytes for the $6 \times 6$ float32 matrix per Gaussian [S1].
*   **Performance:** On the Mip-NeRF 360 dataset, PUP achieves an average PSNR of 26.67, SSIM of 0.7862, and LPIPS of 0.2719 after 90% pruning [S1]. Rendering speed increases by 3.56× on average [S1]. On the Deep Blending playroom scene, it reduces Gaussians from 2.65M to 0.265M, accelerating rendering from 76.65 FPS to 318.06 FPS (4.15× speed-up) [S1].
*   **Strengths:** Preserves fine details and foreground information better than LightGaussian [S1]. Multi-round pruning outperforms single-round pruning with the same total fine-tuning steps [S1].
*   **Limitations:** Requires a converged model [S1]. Memory requirement scales linearly with $N$, proportional to $N \times 36$ bytes [S1].

## Background
Principled Uncertainty Pruning (PUP) was introduced by Alex Hanson, Allen Tu, Vasu Singla, Mayuka Jayawardhana, Matthias Zwicker, and Tom Goldstein from the University of Maryland, College Park [S1]. It addresses the high storage and memory requirements of 3D Gaussian Splatting by providing a mathematically principled approach to pruning, leveraging the Fisher Information matrix to estimate parameter uncertainty [S1].

## Sources
[S1] PUP 3D-GS: Principled Uncertainty Pruning for 3D Gaussian Splatting, https://doi.org/10.1109/CVPR52734.2025.00558, fetched 2026-10-29
