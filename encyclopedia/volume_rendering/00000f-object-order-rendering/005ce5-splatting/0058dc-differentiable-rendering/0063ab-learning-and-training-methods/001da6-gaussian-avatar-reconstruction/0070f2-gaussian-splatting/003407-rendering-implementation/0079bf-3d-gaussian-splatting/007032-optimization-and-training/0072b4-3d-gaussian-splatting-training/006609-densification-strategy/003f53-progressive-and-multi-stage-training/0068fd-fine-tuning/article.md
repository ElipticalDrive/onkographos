# Fine-tuning

Also called: 3DGS Fine-tuning, Fine-tuning Strategy, Gaussian Splatting Fine-tuning, Per-scene optimization

## Overview
Fine-tuning in 3D Gaussian Splatting (3DGS) refers to a per-scene optimization process that refines an initial Gaussian representation to achieve high-fidelity reconstruction or adaptation to specific visual modes [S1, S3]. It addresses the problem of initializing a scene with sparse, generative, or stylized data by treating the reconstruction as a continuous optimization task supervised by rendered images [S1, S3]. It sets itself apart from static initialization methods by iteratively adjusting geometry, color, and opacity parameters to minimize rendering loss, and from general training strategies by focusing on the refinement phase after an initial point cloud or feed-forward prediction is established [S1, S3].

## How it works
The fine-tuning process varies depending on the initialization source (generative point cloud vs. feed-forward network) and the target domain (photorealism vs. stylization) [S1, S3, S5]. The core mechanism involves initializing a set of 3D Gaussians and then optimizing their attributes using differentiable rasterization [S3].

### Inputs and Outputs
*   **Inputs:**
    *   Initial set of 3D Gaussian primitives $\mathcal{G}_0$, defined by geometry (means $\mu$, covariances $\Sigma$), opacities $\alpha$, and color attributes (spherical harmonics coefficients $c$) [S3].
    *   A set of training images with known camera poses: scanned color frames for photorealism [S1], stylized views for appearance adaptation [S5], or volumetric integration renders for multi-mode data [S4, unofficial].
    *   For generative initialization: an input point cloud $X$ and a pre-trained generation framework [S1].
    *   For feed-forward initialization: a pre-trained network (e.g., EVolSplat) [S3].
*   **Outputs:**
    *   Optimized set of 3D Gaussians $\mathcal{G}^*$ with refined geometry and color attributes [S3].
    *   Rendered images matching the input supervision data [S1, S3].

### Data Structures
The 3D Gaussian primitive $i$ is defined by:
*   Mean position: $\mu_i \in \mathbb{R}^3$ [G]
*   Covariance matrix: $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (parameterized by rotation $R_i \in SO(3)$ and scale $s_i \in \mathbb{R}^3$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$) [G]
*   Opacity: $\alpha_i \in [0, 1]$ [G]
*   Spherical Harmonics coefficients: $c_{i, l, m} \in \mathbb{R}$ for degree $l$ and order $m$ [S3].

### Steps

#### Phase 1: Initialization (Variant Dependent)
1.  **Generative Point Cloud Initialization [S1]:**
    *   Input a point cloud $X$ of an unseen object into a PointNet-like encoder $\epsilon$ to obtain a latent vector $z$ [S1].
    *   Use a hypernetwork conditioned on $z$ to output NeRF weights, which are used to reconstruct a mesh via the marching cubes method [S1].
    *   Sample volume density along rays to obtain a voxel representation [S1].
    *   Predict colors for all vertices from the rendered nearest novel view using predefined novel camera poses [S1].
    *   Treat the reconstructed mesh as a single-scene NeRF for the subsequent optimization [S1].
2.  **Feed-Forward Initialization [S3]:**
    *   Pass input views through a pre-trained feed-forward network to predict a set of 3D Gaussian primitives $\mathcal{G}_{init}$ directly, generating both geometry and color attributes [S3].
    *   This step provides a redundant but high-quality starting point that will be refined during optimization [S3].

#### Phase 2: Optimization
1.  **Setup:**
    *   Initialize the optimizer (e.g., Adam) with a learning rate $\eta$ (typically $1 \times 10^{-3}$) [S3].
    *   Enable growing and pruning mechanisms during fine-tuning to manage the number of Gaussians [S3].
2.  **Rendering:**
    *   For each training image, render the scene using differentiable Gaussian rasterization to compute the rendered color and opacity for each pixel [S3].
3.  **Loss Computation:**
    *   Compute the image-space loss $\mathcal{L}$ between the rendered image and the ground truth supervision data [S1, S3][S4, unofficial].
    *   The total loss combines L1 loss, SSIM loss, and entropy loss: $\mathcal{L} = \lambda_1 \mathcal{L}_{L1} + \lambda_2 \mathcal{L}_{SSIM} + \lambda_e \mathcal{L}_{entropy}$ [S3].
4.  **Backpropagation and Update:**
    *   Backpropagate the loss through the rasterizer to compute gradients for $\mu, \Sigma, \alpha, c$ [S3].
    *   Update the Gaussian parameters using the optimizer [S1, S3].
5.  **Densification/Pruning:**
    *   During fine-tuning, the number of Gaussians is significantly reduced from the initial feed-forward prediction as redundant primitives are pruned or merged [S3].
    *   Standard 3DGS densification (splitting/cloning) may be applied based on gradient magnitudes or opacity thresholds [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fine_tune_gaussians(initial_gaussians, training_images, camera_poses, num_iterations, lr=1e-3, lambda_l1=0.8, lambda_ssim=0.2, lambda_entropy=0.01, densify_interval=100):
    """
    Fine-tunes a set of 3D Gaussians using differentiable rendering.
    """
    # Initialize optimizer state for all Gaussian parameters (mu, sigma, alpha, sh_coeffs)
    params = get_all_parameters(initial_gaussians)
    
    for iteration in range(num_iterations):
        # 1. Select a training image and its pose (deterministic cycling)
        idx = iteration % len(training_images)
        gt_image = training_images[idx]
        pose = camera_poses[idx]
        
        # 2. Render the scene from the current pose using differentiable Gaussian rasterization
        rendered_image, rendered_alpha = rasterize_gaussians(initial_gaussians, pose)
        
        # 3. Compute Loss
        # L1 Loss: mean absolute difference between rendered and ground truth
        l1_loss = sum(abs(rendered_image - gt_image)) / N
        # SSIM Loss: structural similarity index
        ssim_loss = 1 - compute_ssim(rendered_image, gt_image)
        # Entropy Loss: encourages confident opacity values
        entropy_loss = -sum(rendered_alpha * log(rendered_alpha + 1e-8))
        
        # Combined Loss: L = lambda_1 * L_L1 + lambda_2 * L_SSIM + lambda_e * L_entropy
        loss = lambda_l1 * l1_loss + lambda_ssim * ssim_loss + lambda_entropy * entropy_loss
        
        # 4. Backpropagate
        gradients = compute_gradients(loss, params)
        
        # 5. Update parameters
        params = update_parameters(params, gradients, lr)
        
        # 6. Densification/Pruning (if enabled)
        if iteration % densify_interval == 0:
            initial_gaussians = apply_densification_and_pruning(initial_gaussians, gradients)
            
    return initial_gaussians

def rasterize_gaussians(gaussians, pose):
    # Standard differentiable Gaussian rasterization projects 3D Gaussians to 2D screen space,
    # sorts by depth, and alpha-blends color and opacity per pixel.
    # Not given in the sources.

def compute_ssim(img1, img2):
    # Computes Structural Similarity Index using local window statistics.
    # Not given in the sources.

def apply_densification_and_pruning(gaussians, gradients):
    # Splits Gaussians with large covariances and high gradients,
    # clones small Gaussians in high-gradient regions,
    # and prunes Gaussians with opacity below a threshold.
    # Not given in the sources.
```

### Parameters
*   **Learning Rate:** $1 \times 10^{-3}$ is typical for Adam optimizer [S3].
*   **Number of Transfer Functions:** In image-space fine-tuning for volumetric data, 5 transfer functions are typically selected [S4, unofficial].
*   **Images per Radiance Field:** 64 images are rendered for supervision in volumetric fine-tuning [S4, unofficial].

### Edge Cases and Pitfalls
*   **Overfitting:** Fine-tuning on a small number of views can lead to overfitting, resulting in artifacts in novel views [S1].
*   **Redundancy:** Feed-forward initialization may produce redundant Gaussians, requiring effective pruning during fine-tuning to reduce memory consumption [S3].
*   **Style Consistency:** When fine-tuning for stylization, naive 2D stylization can break multi-view consistency; fine-tuning must preserve 3D geometry while adapting appearance [S5].

## Subtopics

### Image-space Gaussian Fine-tuning
A fine-tuning process for volumetric data that accounts for different visual modes by generating multiple radiance fields using different transfer functions [S4, unofficial]. It selects a series of transfer functions $\{TF_h\}$, where each $TF_h$ is non-zero only within specific value intervals of the physical field $F$ [S4, unofficial]. It generates radiance fields $RF_h = TF_h(F)$ for each mode $h$, renders 64 images through volumetric integration for each, and computes image-space loss to backpropagate and update the Gaussian set $G_h$ [S4, unofficial]. After fine-tuning, the Gaussians $G_h$ for each mode can be concatenated or separately rendered [S4, unofficial]. In practice, 5 transfer functions are selected for each volume [S4, unofficial].

### Ada-GS
A baseline method that trains vanilla 3D Gaussian Splatting directly on 2D stylized images [S5]. It preserves better details than GS-Ada but requires training from scratch for every new style image, limiting practical usability compared to methods like GSS [S5].

## Operating characteristics
*   **Time Complexity:** Fine-tuning is iterative and depends on the number of iterations and the number of Gaussians [S3]. Feed-forward initialization can accelerate convergence compared to random initialization [S3].
*   **Memory Complexity:** Memory usage is proportional to the number of Gaussians [S3]. Fine-tuning with pruning can significantly reduce the number of Gaussians from the initial feed-forward prediction, lowering memory consumption [S3].
*   **Strengths:** Allows for high-fidelity reconstruction from sparse or generative initializations; adapts to specific visual modes (e.g., stylization, volumetric data) [S1, S3][S4, unofficial][S5].
*   **Limitations:** Requires per-scene optimization, which can be computationally expensive; prone to overfitting if not regularized [S1, S5].

## Background
Fine-tuning in 3DGS is inspired by traditional NeRF fine-tuning methods, such as LOLNeRF and Code-NeRF, which optimize a single-scene NeRF using scanned color frames [S1]. The concept has been adapted to explicit Gaussian representations, where the initial point cloud or feed-forward prediction is refined through differentiable rendering [S1, S3]. Variants like Image-space Gaussian Fine-tuning extend this to volumetric data with multiple visual modes [S4, unofficial], while Ada-GS applies it to stylized content [S5].

## Sources
[S1] GPN: Generative Point-Based NeRF, https://doi.org/10.1007/978-3-031-82021-2_20, fetched 2026-10-30
[S2] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S4] Variable Basis Mapping for Real-Time Volumetric Visualization, https://doi.org/10.48550/arxiv.2601.09417, fetched 2026-10-26 (unofficial)
[S5] Gaussian Splatting in Style, https://doi.org/10.1007/978-3-031-85187-2_15, fetched 2026-10-26
