# Progressively Iterative Restoration (PIRE)


## Overview
Progressively Iterative Restoration (PIRE) is a self-training-like optimization procedure designed to restore masked or corrupted regions in Neural Radiance Fields (NeRF) by iteratively refining the model using its own predictions [S1]. It solves the problem of incomplete scene reconstruction in the presence of missing data by leveraging multi-view consistency to predict unlabeled patches, allowing masked regions to converge to high-quality restoration status [S1]. Unlike standard NeRF training which ignores masked areas, PIRE progressively fills these gaps by using rendering results from previous stages as initial values for subsequent stages, distinguishing it from methods that rely solely on static masks or transductive learning with unlabeled data [S1].

## How it works
PIRE operates by dividing the total training budget into discrete stages, where each stage refines the NeRF model by incorporating predictions for previously masked regions as ground truth for the next iteration [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Corrupted images $I_i$ containing masked regions [S1].
    *   Total training epochs $T$ [S1].
    *   Iterative stage number $t$ (number of stages into which $T$ is divided equally) [S1].
    *   Dynamic weight parameter $\alpha^{(1)}$ (initial weight for the loss function) [S1].
    *   Camera intrinsic matrix $\mathbf{K}$ and camera pose $\xi$ [S1].
    *   Patch splitting/masking pattern $\mathbf{v}$ used to partition images [S1].
*   **Outputs:**
    *   Restored clean images $\hat{I}_i$ [S1].
    *   Final NeRF model $F_{\theta^{(t)}}$ with parameters $\theta^{(t)}$ [S1].

### Data Structures and Layouts
The method partitions each input image $I_i$ into two disjoint sets of square patches [S1]:
1.  **True Patch Set ($\mathcal{P}_{true}$):** Patches containing valid, uncorrupted ground truth data [S1]. These remain constant throughout all stages [S1].
2.  **Masked Patch Set ($\mathcal{P}_{mask}^{(j)}$):** Patches that are initially corrupted or masked [S1]. In stage $j$, this set contains the current best estimate of the content for these regions [S1]. Initially, $\mathcal{P}_{mask}^{(0)}$ contains the corrupted pixels [S1].

The NeRF model $F_\theta$ is a standard differentiable radiance field that maps 3D coordinates and viewing directions to color and density [S1]. It is trained using a two-stage hierarchical sampling technique: uniform sampling in the first stage and importance sampling in the second stage based on predicted density [S1].

### Formulas
The core optimization objective is to minimize the restoration loss [S1]:
$$ \min_{\Theta} \mathcal{L}(F_\Theta, I, M) $$
where $\mathcal{L}$ measures restoration quality based on mask regions $M$ and contaminated images $I$ [S1].

The volume rendering integral for a ray $\mathbf{r}$ is approximated by [S1]:
$$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i(1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i \quad (1) $$
where:
*   $N$ is the number of samples along the ray [S1].
*   $\delta_i = t_{i+1} - t_i$ is the distance between adjacent samples [S1].
*   $\mathbf{c}_i$ and $\sigma_i$ are the predicted color and density at the $i$-th sample [S1].
*   $T_i$ is the accumulated transmittance [S1]. The source defines it as $T_i = \sum_{j=1}^{i-1} \sigma_j \delta_j$ [S1], which represents accumulated optical density; standard NeRF implementations use $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [G].

The Mean Square Error (MSE) loss used to update MLP parameters $\Theta$ combines coarse and fine predictions [S1]:
$$ \mathcal{L}_{mse} = \sum_{\mathbf{r} \in \mathcal{R}} \|(\hat{C}^c(\mathbf{r}) - C(\mathbf{r}))\|_2^2 + \|(\hat{C}^f(\mathbf{r}) - C_i(\mathbf{r}))\|_2^2 \quad (3) $$
where $\mathcal{R}$ is a batch of rays, $C(\mathbf{r})$ is the ground truth color, and $\hat{C}^c, \hat{C}^f$ are coarse and fine predicted colors [S1].

In the dynamic weighted loss $\mathcal{L}_{DW}$, the weight $\alpha$ controls the influence of the restored masked regions [S1]. The weight is updated as [S1]:
$$ \alpha^{(j)} = \alpha^{(j-1)} + \Delta\delta \quad (4) $$
where $\Delta\delta$ is a weight increment parameter [S1].

### Parameters
*   $T$: Total number of training epochs [S1].
*   $t$: Number of iterative stages. In experiments, $t=5$ [S1].
*   $\alpha^{(1)}$: Initial dynamic weight parameter [S1].
*   $\Delta\delta$: Increment for the dynamic weight [S1].

### Pseudocode
The following pseudocode implements PIRE as described in Algorithm 1 of the source [S1]. It assumes standard differentiable rendering and gradient descent operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressively_iterative_restoration(
    corrupted_images, total_epochs, num_stages, initial_alpha,
    weight_delta, camera_intrinsics, camera_poses, patch_mask_pattern
):
    # Initialize NeRF MLP parameters theta
    theta = initialize_parameters()
    # Split corrupted image into true and initial masked patches
    P_true, P_mask = patch_mask_pattern(corrupted_images)
    alpha = initial_alpha
    epochs_per_stage = total_epochs // num_stages

    for stage in range(1, num_stages + 1):
        # Predict masked regions using model from previous stage
        # F_theta^(stage-1) renders P_true and P_mask to get predictions
        P_pred = render_patches(P_true, P_mask, theta, camera_intrinsics, camera_poses)
        # Update masked patches with predictions for next stage
        _, P_mask = P_pred
        # Train for the current stage
        for _ in range(epochs_per_stage):
            # Compute dynamic weighted loss gradient
            loss = compute_dynamic_weighted_loss(P_true, P_mask, theta, alpha)
            theta = apply_gradient_descent(loss, theta)
        # Update dynamic weight for next stage
        alpha = alpha + weight_delta
        # Assemble restored image
        restored_image = assemble_image(P_true, P_mask)

    return restored_image, theta

def render_patches(P_true, P_mask, theta, K, poses):
    # Render rays for true and masked patches using volume rendering integral
    C_true = volume_render(P_true, theta, K, poses)
    C_mask = volume_render(P_mask, theta, K, poses)
    return C_true, C_mask

def volume_render(patches, theta, K, poses):
    # Standard NeRF volume rendering integral: sum T_i(1 - exp(-sigma_i delta_i)) c_i
    colors = []
    for patch in patches:
        rays = patch_to_rays(patch, K, poses)
        for r in rays:
            samples = sample_along_ray(r, theta)
            color = sum(T_i * (1 - exp(-sigma_i * delta_i)) * c_i for T_i, sigma_i, delta_i, c_i in samples)
            colors.append(color)
    return colors

def compute_dynamic_weighted_loss(P_true, P_mask, theta, alpha):
    # MSE loss on true patches + alpha * MSE loss on masked patches
    loss_true = mean_squared_error(P_true, volume_render(P_true, theta, K, poses))
    loss_mask = mean_squared_error(P_mask, volume_render(P_mask, theta, K, poses))
    return loss_true + alpha * loss_mask

def apply_gradient_descent(loss, theta):
    # Standard gradient descent update
    gradients = compute_gradients(loss, theta)
    return theta - learning_rate * gradients

def assemble_image(P_true, P_mask):
    # Combine true and updated masked patches into a single image
    return combine_patches(P_true, P_mask)
```

### Edge Cases and Pitfalls
*   **Boundary Conditions:** The patch splitting pattern $\mathbf{v}$ must be consistent across stages [S1]. If the mask pattern changes, the alignment between $\mathcal{P}_{true}$ and $\mathcal{P}_{mask}$ may break [S1].
*   **Degenerate Input:** If the initial masked regions are too large or the initial model predictions are poor, the self-training loop may converge to incorrect local minima [S1]. The dynamic weight $\alpha$ helps mitigate this by gradually introducing the masked regions into the loss function [S1].

## Subtopics

### Dynamic-Weighted Loss
A loss function variant that increases the weight of masked regions over time [S1]. It sets apart from standard MSE by adaptively focusing on restored areas [S1]. Choose when the quality of restored regions is critical and initial predictions are noisy [S1]. [Link to [Dynamically-weighted Loss](6267-method-specific-training-configurations.md)].

### Patch-Based Entropy Restoration (PERE)
A complementary method that assigns weights to patches based on entropy [S1]. PIRE differs by using iterative self-training rather than static entropy weighting [S1]. Choose PERE for initial patch weighting, PIRE for iterative refinement [S1]. [Link to [Patch-Based Entropy for Ray Emitting](24447-patch-based-entropy-for-ray-emitting.md)].

## Operating characteristics
*   **Time Complexity:** The method requires $t$ stages of training, where each stage runs for $T/t$ epochs [S1]. The total computational cost is approximately equivalent to training for $T$ epochs, but with the overhead of rendering predictions for masked regions at the start of each stage [S1].
*   **Memory Complexity:** Requires storing the NeRF model parameters and the intermediate predictions for masked patches [S1]. No significant additional memory overhead compared to standard NeRF training, assuming predictions are rendered on-the-fly or stored efficiently [S1].
*   **Measured Performance:** In experiments with $t=5$ stages, PIRE significantly improves the restoration of masked regions compared to methods using only PERE or standard NeRF training with masks [S1]. It achieves results close to vanilla NeRF on non-masked data [S1].
*   **Strengths:** Effectively restores large or complex masked regions by leveraging multi-view consistency [S1]. Converges to high-quality restoration status [S1].
*   **Limitations:** Requires multiple training stages, increasing total training time [S1]. Performance depends on the quality of initial predictions [S1].
*   **When to use:** Use when dealing with NeRFs trained on images with significant occlusions or corruptions, and multi-view information is available [S1].
*   **When not to use:** Avoid if computational resources are extremely limited and only a single pass of training is feasible [S1].

## Background
PIRE was introduced in the paper "NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields" [S1]. The authors observed that previous methods using only Patch-Based Entropy Restoration (PERE) left masked areas partially restored or unrestored [S1]. PIRE was proposed as a self-training-like approach to solve this problem, leveraging the rendering results of the NeRF model from previous stages as initial values for subsequent stages [S1]. It distinguishes itself from transductive learning by focusing on multi-view information to predict unlabeled patches [S1].

## Sources
[S1] NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields., https://doi.org/10.1109/tnnls.2026.3651302, fetched 2026-10-27
