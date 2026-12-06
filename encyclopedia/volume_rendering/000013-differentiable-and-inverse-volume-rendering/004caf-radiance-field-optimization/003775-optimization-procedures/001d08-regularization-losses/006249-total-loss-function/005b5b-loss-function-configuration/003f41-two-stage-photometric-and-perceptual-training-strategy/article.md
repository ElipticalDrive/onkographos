# Two-Stage Photometric and Perceptual Training Strategy

Also called: Multi-view and Voxel Transformer Joint Fine-tuning, SplatVoxel Two-Stage Training

## Overview
A two-stage optimization procedure for feed-forward neural radiance fields (specifically SplatVoxel) that decouples the learning of geometric density and high-level semantic features to improve multi-view consistency and reduce aliasing [S1]. It sets itself apart from joint optimization methods by pre-training the multi-view transformer backbone on photometric loss before jointly fine-tuning it with a voxel transformer, using a combined Mean Squared Error (MSE) and Learned Perceptual Image Patch Similarity (LPIPS) loss [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view static scene images (e.g., from DL3DV dataset) [S1].
*   **Output:** Optimized parameters for the multi-view Transformer backbone and the voxel Transformer [S1].

**Data Structures:**
*   **Multi-view Transformer Backbone:** Processes input views to generate latent representations.
*   **Voxel Transformer:** Refines features using voxel grid attributes.
*   **Gaussian Primitives:** Predicted around sparsified fine-level voxel grids. The predicted primitives $\mathbf{G}'_j$ are computed via a fine-level MLP taking the concatenation of the fine-level transformer latents $\mathbf{O}_j$ and fine-level voxel attributes $\mathbf{E}_j$ [S1]:
    $$ \mathbf{G}'_j = \text{MLP}_{fine}([\mathbf{O}_j, \mathbf{E}_j]) $$
    where $\mathbf{G}'_j \in \mathbb{R}^l$ and $l$ is the number of rendering parameters [S1].

**Loss Function:**
The training objective combines photometric and perceptual losses [S1]:
$$ \mathcal{L} = \mathcal{L}_{\text{MSE}}(\hat{I}, I) + \lambda \mathcal{L}_{\text{LPIPS}}(\hat{I}, I) $$
where $\hat{I}$ is the ground-truth target image, $I$ is the rendered target image from the predicted Gaussian primitives, and $\lambda$ is the perceptual weighting factor [S1].

**Parameters:**
*   **Batch Size:** 128 [S1].
*   **Total Iterations:** 300,000 [S1].
*   **LPIPS Weight ($\lambda$):**
    *   For the multi-view transformer: $\lambda = 0.5$ [S1].
    *   For the voxel transformer: $\lambda = 4.0$ [S1].

**Steps:**
1.  **Stage 1 (Backbone Pre-training):** Train the multi-view Transformer backbone exclusively for 200,000 iterations using the loss function defined above with $\lambda = 0.5$ [S1].
2.  **Stage 2 (Joint Fine-tuning):** Jointly fine-tune both the multi-view Transformer and the voxel Transformer for an additional 100,000 iterations. In this stage, the LPIPS weight is set to $\lambda = 4.0$ for the voxel transformer component [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Configuration
batch_size = 128
total_iterations = 300_000
stage1_iterations = 200_000
stage2_iterations = 100_000
lambda_mv = 0.5  # Multi-view transformer LPIPS weight
lambda_voxel = 4.0  # Voxel transformer LPIPS weight

# Initialize models
multi_view_transformer = initialize_multi_view_transformer()
voxel_transformer = initialize_voxel_transformer()

# Stage 1: Train multi-view backbone
for iteration in range(stage1_iterations):
    # 1. Sample batch of multi-view images
    images = sample_batch(batch_size)
    
    # 2. Forward pass through multi-view transformer
    latents = multi_view_transformer(images)
    
    # 3. Render images from latents (using Gaussian primitives)
    rendered_images = render_from_latents(latents)
    
    # 4. Compute Loss with lambda = 0.5
    loss = compute_mse_loss(rendered_images, images) + \
           lambda_mv * compute_lpips_loss(rendered_images, images)
    
    # 5. Backpropagate and update multi-view transformer
    multi_view_transformer.backward(loss)
    multi_view_transformer.step()

# Stage 2: Joint fine-tuning
for iteration in range(stage2_iterations):
    # 1. Sample batch of multi-view images
    images = sample_batch(batch_size)
    
    # 2. Forward pass through multi-view transformer
    mv_latents = multi_view_transformer(images)
    
    # 3. Forward pass through voxel transformer (using mv_latents and voxel attributes)
    # Note: Voxel attributes E_j are derived from scene geometry/grid
    voxel_latents = voxel_transformer(mv_latents, voxel_attributes)
    
    # 4. Render images from combined outputs
    rendered_images = render_from_combined_outputs(mv_latents, voxel_latents)
    
    # 5. Compute Loss with lambda = 4.0 for voxel component
    # The source implies the lambda applies to the perceptual term in the joint phase
    loss = compute_mse_loss(rendered_images, images) + \
           lambda_voxel * compute_lpips_loss(rendered_images, images)
    
    # 6. Backpropagate and update both transformers
    multi_view_transformer.backward(loss)
    voxel_transformer.backward(loss)
    multi_view_transformer.step()
    voxel_transformer.step()
```

## Subtopics

### [Two-Stage Feature and Density Grid Training](17744-two-stage-feature-and-density-grid-training.md)
A variant for optimizing neural radiance fields by decoupling geometric density and high-level semantic features into two distinct phases. It solves multi-view inconsistency and aliasing caused by up-sampling low-resolution feature maps. Unlike joint optimization, it pre-trains the density grid on RGB images and uses a pre-trained VGG network to guide feature learning, ensuring semantic consistency before style transfer.

### Joint Denoiser and Payload Training
A method for optimizing stochastic Gaussian splatting denoising components jointly under a single photometric objective (L1 with small SSIM/LPIPS and auxiliary terms) on the final output [S2, unofficial]. It freezes host Gaussian geometry and color, using a deterministic tile-rendered image as a clean target [S2, unofficial]. Gradients flow through the stochastic renderer, spatial filter, trust predictors, and EMA-gate composition in a single graph, with history states detached for efficiency [S2, unofficial]. Temporal learning is trained on synthetic camera chains with a curriculum up to 128 frames [S2, unofficial]. The payload trains per scene, while the shared component adapts via short fine-tuning (15k steps on source, 4k on transferred scenes) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires 300,000 total iterations [S1]. Stage 1 takes 200,000 iterations, and Stage 2 takes 100,000 iterations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Trained on the DL3DV dataset for cross-dataset generalization [S1].
*   **Strengths:** Improves multi-view consistency and reduces aliasing in feed-forward 3D Gaussian Splatting models [S1].
*   **Limitations:** Requires a significant number of training iterations (300K) [S1].
*   **When to use:** When training feed-forward neural radiance fields (like SplatVoxel) on multi-view static scenes where multi-view consistency is critical [S1].
*   **When not to use:** When computational resources for 300K iterations are unavailable or when real-time training is required [S1].

## Background
The method was introduced in the paper "Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting" [S1]. It addresses the limitations of standard feature-grid NeRF approaches by decoupling density and feature learning [S1]. The approach is designed for feed-forward networks and leverages multi-view static scene datasets [S1].

## Sources
[S1] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
[S2] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
