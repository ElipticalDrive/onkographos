# ZeroGS


## Overview
ZeroGS is a pipeline for training 3D Gaussian Splatting (3DGS) from hundreds of unposed and unordered images without requiring Structure-from-Motion (SfM) tools like COLMAP [S1, unofficial]. It differs from its siblings by leveraging a pretrained foundation model (Spann3R) to predict dense 3D Gaussians and pointmaps directly from image pairs, followed by an incremental registration process that refines camera poses and updates a training buffer [S1, unofficial]. Unlike ACE0, which predicts sparse points using CNNs, ZeroGS predicts dense primitives using transformers and optimizes via rendering loss rather than reprojection error [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of unposed, unordered images. The process initializes with one seed image and a pretrained model [S1, unofficial].
*   **Output:** A set of 3D Gaussians $\{G_k\}$ and camera poses for all registered images, optimized to render novel views [S1, unofficial].

**Data Structures:**
*   **Training Buffer:** A collection of registered images and their associated 3D Gaussians/pointmaps [S1, unofficial].
*   **Spatial Feature Memory:** Used by the Spann3R backbone to store fused features for global coordinate regression [S1, unofficial].

**Method Steps:**
1.  **Initialization:** Initialize the pipeline from a pretrained model (Spann3R) and a single seed image [S1, unofficial].
2.  **Batch Prediction:** For a batch of image pairs $(I_i, I_j)$, predict 3D Gaussians $G_k$ and pointmaps $X_k$ using the Spann3R network [S1, unofficial].
    *   The network uses a Vision Transformer (ViT) shared encoder $V$ and transformer decoders $D_{ref}, D_{tgt}$ [S1, unofficial].
    *   Features are computed as:
        $$ f_{ie}, f_{je} = V(I_i, I_j) $$
        $$ f_{id} = D_{ref}(f_{ie}, f_{je}) $$
        $$ f_{jd} = D_{tgt}(f_{je}, f_{ie}) $$
    *   Pointmaps are projected via heads $H_{ref}, H_{tgt}$:
        $$ X_{i,i}, X_{j,i} = H_{ref}(f_{id}), H_{tgt}(f_{jd}) $$
    *   Unlike standard DUSt3R, Spann3R regresses points in the global coordinate frame of the seed image without aligning pairwise dense pointmaps [S1, unofficial].
3.  **Coarse Pose Estimation:** Compute initial camera poses using RANSAC and a Perspective-n-Point (PnP) solver on the 2D-3D correspondences derived from the predicted pointmaps [S1, unofficial].
4.  **Pose Refinement:** Refine the coarse camera poses by minimizing a point-to-camera ray consistency loss between the 3D points and camera centers across multiple views [S1, unofficial].
5.  **Rendering and Loss:** Rasterize the 3D Gaussians using the refined poses to render images. Compute an RGB loss (rendering loss) and back-propagate gradients to update the model [S1, unofficial].
6.  **Incremental Registration:** At the end of each training epoch, register new images from the unprocessed set by adding them to the training buffer using RANSAC and PnP [S1, unofficial].
7.  **Iteration:** Repeat steps 2-6 until all images are registered or no more images can be registered [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ZeroGS_pipeline(images, pretrained_model, seed_image):
    # Initialize with seed image and pretrained model
    model = pretrained_model
    training_buffer = {seed_image: model.predict(seed_image)}
    registered_images = {seed_image}
    unregistered_images = set(images) - registered_images

    while unregistered_images:
        # Select a batch of unregistered images to pair with registered ones
        batch = select_batch(unregistered_images, training_buffer)

        # Predict Gaussians and pointmaps for image pairs
        predictions = model.predict_batch(batch)

        # Estimate coarse poses using RANSAC and PnP on 2D-3D matches
        coarse_poses = estimate_poses_ransac_pnp(predictions)

        # Refine poses by minimizing point-to-camera ray consistency loss
        refined_poses = refine_poses_ray_consistency(predictions, coarse_poses)

        # Render images using 3D Gaussians and refined poses
        rendered_images = rasterize_3dgs(predictions.gaussians, refined_poses)

        # Compute RGB loss and backpropagate
        loss = compute_rgb_loss(rendered_images, batch.target_images)
        model.backward(loss)

        # Register new images to the buffer
        new_registered = register_new_images(predictions, refined_poses, unregistered_images)
        training_buffer.update(new_registered)
        registered_images.update(new_registered)
        unregistered_images -= new_registered

    return training_buffer.gaussians, registered_images.poses

def select_batch(unregistered, buffer):
    # Pair unregistered images with registered ones in the buffer
    return [(u, r) for u in unregistered for r in buffer.keys()]

def estimate_poses_ransac_pnp(predictions):
    # Standard RANSAC and Perspective-n-Point solver on 2D-3D correspondences from pointmaps
    return ransac_pnp_solver(predictions.pointmaps)

def refine_poses_ray_consistency(predictions, coarse_poses):
    # Gradient descent to minimize point-to-camera ray consistency loss
    poses = coarse_poses
    for _ in range(10):
        loss = compute_ray_consistency_loss(predictions.points, poses)
        poses = poses - lr * compute_gradient(loss)
    return poses

def rasterize_3dgs(gaussians, poses):
    # Differentiable rasterization of 3D Gaussians given camera poses [G]
    return alpha_blend_rasterizer(gaussians, poses)

def compute_rgb_loss(rendered, targets):
    # Mean squared error between rendered and target images
    return mean_squared_error(rendered, targets)

def register_new_images(predictions, poses, unregistered):
    # Register images that pass RANSAC/PnP consistency check
    return [img for img in unregistered if check_registration(predictions, poses, img)]
```

**Parameters:**
*   **GPU Memory:** Runs on a 24GB consumer-level GPU for hundreds of images [S1, unofficial].
*   **Batch Size:** Images are registered in batches rather than individually [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Limits:** Aligning dense pointmaps to a global frame for >2 images (as done in DUSt3R post-processing) is time-consuming and can exceed GPU memory limits [S1, unofficial]. ZeroGS avoids this by using Spann3R to regress points in the global coordinate frame of a seed image without aligning dense pointmaps [S1, unofficial].
*   **Textureless Areas:** 3DGS may struggle to identify Gaussians in textureless areas; the incremental training and rendering loss help mitigate this [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Fits within 24GB VRAM for hundreds of images [S1, unofficial].
*   **Performance:** Recovers more accurate camera poses than state-of-the-art pose-free NeRF/3DGS methods and renders higher quality images than 3DGS with COLMAP poses on LLFF, MipNeRF360, and Tanks-and-Temples datasets [S1, unofficial].
*   **Strengths:** Handles unposed/unordered images; no COLMAP required; high fidelity [S1, unofficial].
*   **Limitations:** Requires a pretrained foundation model; incremental registration may stall if no images can be registered [S1, unofficial].

## Background
ZeroGS was proposed to address the limitation of traditional SfM (e.g., COLMAP) which requires posed images and limits completeness on unordered or densely captured datasets [S1, unofficial]. It builds on the DUSt3R and Spann3R foundation models, adapting them for 3DGS training [S1, unofficial]. It differs from ACE0 by using transformers and dense predictions, and from InstantSplat/Splatt3R by using a global coordinate frame regression and incremental batch registration [S1, unofficial].

## Sources
[S1] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
