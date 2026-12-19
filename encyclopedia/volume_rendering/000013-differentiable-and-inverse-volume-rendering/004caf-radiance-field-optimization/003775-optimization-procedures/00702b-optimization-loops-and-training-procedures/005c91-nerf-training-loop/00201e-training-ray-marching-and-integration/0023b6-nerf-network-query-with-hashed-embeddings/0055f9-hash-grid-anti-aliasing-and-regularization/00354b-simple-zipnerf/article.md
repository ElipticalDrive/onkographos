# Simple-ZipNeRF


## Overview
Simple-ZipNeRF is a regularized variant of ZipNeRF designed to mitigate floater artifacts in novel view synthesis when trained with sparse input views [S1]. It solves the problem of translucent floaters caused by over-parameterization in hash-grid encodings by introducing an auxiliary "augmented" model with reduced capacity [S1]. This auxiliary model provides depth priors to regularize the main model, enforcing simpler geometric solutions [S1]. It differs from its siblings by specifically targeting the hash-table size reduction mechanism within the ZipNeRF architecture, whereas [Instant-NGP with Scale-Space Augmentation](20284-instant-ngp-with-scale-space-augmentation.md) uses scale-space blur and [Instant-NGP](20344-instant-ngp.md) relies on standard capacity limits [S1].

## How it works
Simple-ZipNeRF employs a dual-model training procedure consisting of a main ZipNeRF model and an augmented ZipNeRF model [S1]. The augmented model acts as a regularizer by providing reliable depth estimates that supervise the main model's geometry [S1].

### Inputs and Outputs
*   **Inputs:** Sparse set of input images (e.g., 4–36 views), camera poses, and intrinsics [S1].
*   **Outputs:** Radiance field parameters for the main model; the augmented model is disabled at inference [S1].

### Data Structures
The method builds on the hash-grid structure of ZipNeRF [S1].
*   **Main Model:** Uses the standard ZipNeRF hash tables with size $T = 2^{21}$ [S1].
*   **Augmented Model:** Uses a reduced hash table size $T_s = 2^{11}$ [S1]. All other architectural components (MLP layers, query counts) remain identical to the main model [S1].

### Training Procedure
The training loop minimizes a combined loss function involving photometric and consistency terms [S1].

1.  **Forward Pass (Main Model):** Render color $C_m$ and depth $D_m$ for a ray using the main ZipNeRF model with hash table size $T = 2^{21}$ [S1].
2.  **Forward Pass (Augmented Model):** Render color $C_a$ and depth $D_a$ for the same ray using the augmented ZipNeRF model with hash table size $T_s = 2^{11}$ [S1].
3.  **Reliability Check:** Determine if the depth estimate $D_a$ from the augmented model is reliable by reprojecting the 3D point corresponding to $D_a$ into the closest training view and checking for photometric consistency [S1].
4.  **Loss Calculation:** Compute the total loss $\mathcal{L}$ [S1]:
    $$ \mathcal{L} = \lambda_m \mathcal{L}_m + \lambda_a \mathcal{L}_a + \lambda_{aug} \mathcal{L}_{aug} + \lambda_{sd} \mathcal{L}_{sd} + \lambda_{cf} \mathcal{L}_{cf} + \lambda_{mc} \mathcal{L}_{mc} $$
    Where:
    *   $\mathcal{L}_m$: Photometric loss for the main model [S1].
    *   $\mathcal{L}_a$: Photometric loss for the augmented model [S1].
    *   $\mathcal{L}_{aug}$: Consistency loss between the main and augmented models [S1].
    *   $\mathcal{L}_{sd}$: Sparse depth loss (supervising main depth with sparse depth from COLMAP) [S1].
    *   $\mathcal{L}_{cf}$: Color consistency loss [S1].
    *   $\mathcal{L}_{mc}$: Mass concentration loss (to increase opacity and reduce transparency) [S1].
    *   Weights: $\lambda_m = 1, \lambda_a = 1, \lambda_{aug} = 10, \lambda_{sd} = 0, \lambda_{cf} = 0, \lambda_{mc} = 0$ [S1].
5.  **Optimization:** Update parameters for both models using gradient descent [S1]. The augmented model is introduced after 5,000 iterations [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class HashGridNeRF:
    def __init__(self, hash_table_size):
        self.hash_table_size = hash_table_size
        # [G] Hash grid and MLP parameters initialized to zeros

    def query(self, rays):
        # [G] Standard hash-grid encoding: hash voxel vertices, trilinear interpolation, MLP forward pass
        # Returns color and depth for each ray
        return color, depth

def sample_rays(batch_size, training_views):
    # [G] Uniformly sample rays from training views
    return rays

def compute_photometric_loss(pred_color, gt_color):
    # [G] Mean absolute error
    return sum(abs(p - g) for p, g in zip(pred_color, gt_color)) / len(pred_color)

def compute_consistency_loss(color_m, color_a):
    # [G] Mean absolute error between main and augmented colors
    return sum(abs(c1 - c2) for c1, c2 in zip(color_m, color_a)) / len(color_m)

def check_depth_reliability(depth, rays, training_views):
    # [G] Reproject 3D points from depth to closest training view and check photometric consistency
    # Returns boolean mask of reliable pixels
    return reliable_mask

def train_step(rays, gt_color, main_model, aug_model, iteration, training_views):
    # Forward pass main model
    color_m, depth_m = main_model.query(rays)
    loss_m = compute_photometric_loss(color_m, gt_color)

    # Forward pass augmented model (enabled after 5000 iterations) [S1]
    if iteration >= 5000:
        color_a, depth_a = aug_model.query(rays)
        loss_a = compute_photometric_loss(color_a, gt_color)
        loss_aug = compute_consistency_loss(color_m, color_a)

        # Reliability check for depth supervision [S1]
        reliable_mask = check_depth_reliability(depth_a, rays, training_views)

        # Sparse depth loss is disabled [S1]
        # Total loss with weights: lambda_m=1, lambda_a=1, lambda_aug=10 [S1]
        total_loss = 1.0 * loss_m + 1.0 * loss_a + 10.0 * loss_aug
        # [G] Gradient update for both models
        return total_loss
    else:
        return loss_m
```

### Edge Cases and Pitfalls
*   **Sparse Depth Unreliability:** Sparse depth loss ($\mathcal{L}_{sd}$) is not used because COLMAP often fails to reconstruct sparse scenes or provides noisy depth [S1].
*   **Blur vs. Quantitative Metrics:** The reduced hash table in the augmented model introduces blur [S1]. While this visually reduces floaters, it may not improve (and can worsen) quantitative metrics like PSNR/SSIM due to the loss of high-frequency detail [S1].
*   **Performance Saturation:** The augmentation does not help when the base model has very few input images (performance too low) or a very large number of views (performance saturated) [S1]. It is most effective when the base model's performance is moderately good [S1].
*   **Persistent Floaters:** Some translucent floaters persist even with Simple-ZipNeRF, particularly in regions visible in only one training view where reliable depth supervision is unavailable [S1].

## Operating characteristics
*   **Training Time:** Simple-ZipNeRF takes approximately twice the training time of standard ZipNeRF because it employs a single augmented model with the same number of queries as the main model [S1]. On an NVIDIA RTX 2080 Ti, ZipNeRF takes ~2.0 hours while Simple-ZipNeRF takes ~4.2 hours for comparable scenes [S1].
*   **Memory Usage:** Training memory is higher due to the second model [S1]. ZipNeRF uses ~6.7 GB, while Simple-ZipNeRF uses ~8.6 GB on an NVIDIA RTX 2080 Ti [S1].
*   **Inference Time and Memory:** At inference time, the augmented model is disabled [S1]. Simple-ZipNeRF takes exactly the same time and memory as the base ZipNeRF model [S1].
*   **Performance:**
    *   **MipNeRF360 (12 views):** PSNR 17.60, SSIM 0.5245, LPIPS 0.4876 [S1].
    *   **MipNeRF360 (20 views):** PSNR 21.03, SSIM 0.6456, LPIPS 0.3421 [S1].
    *   **MipNeRF360 (36 views):** PSNR 24.19, SSIM 0.7458, LPIPS 0.2390 [S1].
    *   **NeRF-Synthetic (4 views):** PSNR 11.50, SSIM 0.7715, LPIPS 0.3878 [S1].
    *   **NeRF-Synthetic (8 views):** PSNR 15.88, SSIM 0.8063, LPIPS 0.2461 [S1].
    *   **NeRF-Synthetic (12 views):** PSNR 20.51, SSIM 0.8531, LPIPS 0.1532 [S1].
*   **Strengths:** Significantly reduces floater artifacts in sparse input scenarios [S1].
*   **Limitations:** Increased training time and memory; potential loss of high-frequency detail; ineffective at extreme sparsity or saturation [S1].

## Background
Simple-ZipNeRF is part of the "Simple Radiance Fields" (Simple-RF) family of models, which regularize radiance fields to choose simpler solutions over complex ones [S1]. The method was introduced by Nagabhushan Somraj, Sai Harsha Mupparaju, Adithyan Karanayil, and Rajiv Soundararajan in the paper "Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions" [S1]. It addresses the specific issue of floater artifacts in ZipNeRF when trained with sparse inputs, a problem less prevalent in denser datasets [S1].

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
