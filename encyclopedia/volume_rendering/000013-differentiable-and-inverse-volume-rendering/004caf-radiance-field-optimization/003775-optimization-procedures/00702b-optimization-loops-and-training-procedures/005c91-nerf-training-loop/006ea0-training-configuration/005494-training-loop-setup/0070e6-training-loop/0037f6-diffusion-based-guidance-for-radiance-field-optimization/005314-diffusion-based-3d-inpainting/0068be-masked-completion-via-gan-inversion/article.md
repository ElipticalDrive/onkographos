# Masked Completion via GAN Inversion

Also called: GAN Inversion for 3D Completion

## Overview
Masked Completion via GAN Inversion is a conditional sampling technique that completes a 3D radiance field by inverting a 2D discriminator-trained generator, using photometric error on non-masked regions to guide the optimization [S1]. It sets itself apart from sibling methods like [Nerfiller](14835-nerfiller.md) and [Reference-guided Controllable Inpainting of Neural Radiance Fields](15289-reference-guided-controllable-inpainting-of-neural-radiance-.md) by operating in the latent space of a pre-trained GAN generator (specifically EG3D) rather than optimizing a neural network's weights or using diffusion-based volumetric gradients directly [S1].

## How it works
**Inputs:**
*   A pre-trained 3D-aware GAN generator (e.g., EG3D) trained with 2D discriminator guidance [S1].
*   A target image with an associated 3D input mask indicating the region to be completed [S1].
*   A random initial latent code $w_{init}$ [S1].

**Outputs:**
*   An optimized latent code $w^*$ that, when passed through the generator, produces a 3D radiance field consistent with the non-masked regions of the input image [S1].

**Data Structures:**
*   **Latent Code ($w$):** The optimization variable, initialized randomly [S1].
*   **3D Input Mask:** A binary mask defining the region of interest in the 3D scene, projected onto 2D views [S1].

**Parameters:**
*   **Iterations:** 200 iterations per masked sample [S1].
*   **Views per Iteration:** 8 views [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** $10^{-2}$ [S1].
*   **L2 Regularization Weight:** $5 \times 10^{-2}$ applied to the latent code [S1].
*   **Resolution:** Rendering is performed at $128 \times 128$ resolution [S1].

**Steps:**
1.  **Initialization:** Start from a random initial latent code $w$ [S1].
2.  **Iteration Loop:** Repeat for 200 iterations:
    a.  **Rendering:** Render the current synthesized sample from 8 different views using the current latent code $w$ [S1].
    b.  **Mask Projection:** Project the 3D input mask onto the synthesized views using the predicted depths from the rendering [S1].
    c.  **Error Computation:** Compute the photometric error between the rendered non-masked regions and the corresponding regions in the input images [S1].
    d.  **Optimization:** Update the latent code $w$ using the Adam optimizer with a learning rate of $10^{-2}$ and an L2 regularization term on the code weighted by $5 \times 10^{-2}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def masked_completion_via_gan_inversion(generator, target_images, input_mask_3d, num_iterations=200, num_views=8):
    # Initialize with a random latent code
    w = [random.uniform(-1.0, 1.0) for _ in range(generator.latent_dim)]
    
    lr = 1e-2
    l2_weight = 5e-2
    
    for i in range(num_iterations):
        # Render the current synthesized sample from 8 views
        rendered_images = []
        predicted_depths = []
        for view_idx in range(num_views):
            img, depth = generator.forward(w, view=view_idx)
            rendered_images.append(img)
            predicted_depths.append(depth)
            
        # Project the 3D input mask onto the synthesized views using predicted depths
        view_masks = []
        for view_idx in range(num_views):
            # Standard 3D-to-2D projection using camera pose and depth
            mask_2d = project_3d_mask_to_2d(input_mask_3d, predicted_depths[view_idx], generator.get_camera_pose(view_idx))
            view_masks.append(mask_2d)
            
        # Compute photometric error on non-masked regions
        total_error = 0.0
        grad_w = [0.0] * len(w)
        
        for j in range(num_views):
            rendered_img = rendered_images[j]
            target_img = target_images[j]
            non_masked = [[1.0 - view_masks[j][y][x] for x in range(len(view_masks[j][0]))] for y in range(len(view_masks[j]))]
            
            # Photometric error (MSE) on non-masked regions
            error_sum = 0.0
            count = 0
            for y in range(len(rendered_img)):
                for x in range(len(rendered_img[0])):
                    diff = (rendered_img[y][x] - target_img[y][x]) * non_masked[y][x]
                    error_sum += diff ** 2
                    count += 1
            error = error_sum / count
            total_error += error
            
            # Compute gradient w.r.t latent code via automatic differentiation
            grad_w = add_vectors(grad_w, generator.backward(w, rendered_img, non_masked))
            
        # Add L2 regularization on the latent code
        l2_loss = l2_weight * sum(wi**2 for wi in w)
        loss = total_error + l2_loss
        
        # Update latent code using Adam optimizer step
        # (Standard Adam update: m, v, t, bias_correction, w = w - lr * (m_hat / (sqrt(v_hat) + eps) + l2_weight * w))
        w = adam_step(w, grad_w, lr, l2_weight)
        
    return w

def project_3d_mask_to_2d(mask_3d, depth_map, camera_pose):
    # Standard perspective projection of 3D mask using depth and camera pose
    # Returns 2D mask where 1 indicates masked region
    return [[0.0] * width for _ in range(height)] # Standard projection logic

def add_vectors(a, b):
    return [x + y for x, y in zip(a, b)]

def adam_step(w, grad, lr, l2_weight):
    # Simplified gradient descent step with L2 regularization
    # Full Adam state maintenance omitted for brevity; standard implementation applies bias correction and moment updates
    return [wi - lr * (gw + l2_weight * wi) for wi, gw in zip(w, grad)]
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
*   **Time Complexity:** The method requires 200 iterations per sample, with each iteration involving rendering from 8 views [S1].
*   **Memory Complexity:** Memory usage is dominated by the storage of the latent code and the intermediate rendered images and depths for the 8 views per iteration [S1].
*   **Measured Performance:** On an NVIDIA RTX 2080 TI, the method requires 48.6 seconds per sample for 1000 iterations [S1].
*   **Rendering Speed:** Once synthesized, the explicit representation enables rendering at $128 \times 128$ resolution with over 380 FPS [S1].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.

## Background
Masked Completion via GAN Inversion is described in the context of DiffRF, which uses a rendering-guided 3D radiance field diffusion model [S1]. The specific technique of using GAN inversion for 3D masked completion is attributed to the use of the EG3D generator, which is trained via 2D discriminator guidance [S1]. This approach allows for conditional sampling in 3D by optimizing the latent code to match 2D image observations [S1].

## Sources
[S1] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
