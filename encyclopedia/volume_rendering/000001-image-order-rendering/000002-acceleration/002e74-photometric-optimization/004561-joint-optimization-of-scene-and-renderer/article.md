# Joint Optimization of Scene and Renderer


## Overview
Joint optimization of scene and renderer simultaneously refines per-view scene attributes and neural renderer weights rather than optimizing them in separate, sequential stages [S1]. It employs a leave-one-out strategy to maintain view consistency across training views [S1]. Training requires 12–14 hours for 100,000 iterations on an RTX8000 GPU [S1].

## How it works
The method defines a set of per-view scene attributes and a neural renderer, then minimizes a photometric loss between rendered and ground-truth images while jointly updating both sets of parameters [S1].

### Inputs and Outputs
*   **Inputs:** A set of input views containing images, camera poses, and initial depth/normal estimates [S1].
*   **Outputs:** Optimized per-view scene attributes (color, depth, normal, uncertainty, and a 6-component latent feature vector) and optimized neural renderer weights [S1].

### Data Structures
The scene representation is defined per pixel per view [S1]. The optimized attributes are:
1.  **Color:** RGB values.
2.  **Depth:** Per-pixel depth value.
3.  **Normal:** 3D unit normal vector.
4.  **Uncertainty:** Scalar uncertainty value [S1].
5.  **Latent Feature Vector:** A 6-component vector extending the input color channels [S1].

These attributes are lifted to 3D space using the depth maps and splatted into the target view's coordinate system [S1]. The neural renderer takes these stacked features as input [S1].

### Initialization
1.  **Latent Features:** Initialized to 0.5 for all pixels [S1].
2.  **Depth:** Initialized using generated per-view meshes from Hedman et al. [HPP∗ 18] [S1].
3.  **Neural Renderer:** Initialized using the method of Zhang et al. [ZDM19] [S1].
4.  **Multi-view Harmonization Coefficients ($\mu_i$):** If used, initialized to 1.0 [S1].

### Optimization Steps
1.  **View Selection:** Select 9 views randomly from the best 13 available views [S1].
2.  **Leave-One-Out Strategy:** At each iteration, randomly hold out one view to serve as the ground truth target [S1].
3.  **3D Lifting and Splatting:** Lift all pixels from the remaining input views to 3D using their depth maps. Splat these 3D points (with their attributes) into the coordinate system of the held-out target view [S1].
4.  **Batching:** Stack the splatted features from all input views into a batch [S1].
5.  **Rendering:** Feed the batch through the neural renderer to produce the predicted image $I$ [S1].
6.  **Loss Computation:** Compute the photometric loss. The primary loss is L1:
    $$ L = \| I - I_{gt} \|_1 $$
    where $I_{gt}$ is the ground truth image of the held-out view [S1].
7.  **Regularization and Constraints:**
    *   **Feature Scaling:** Feed the latent features through a sigmoid function to scale them to the unit range $[0, 1]$ before feeding them to the next module [S1].
    *   **Normal Renormalization:** Renormalize normal vectors in each iteration to avoid numerical instabilities [S1].
    *   **Harmonization (Optional):** If optimizing for exposure fluctuations, add a regularization term $L_\mu$ and a photoconsistency loss $L_{photo}$:
        $$ L_\mu = \lambda \sum_{i=1}^{N} (\mu_i - 1.0)^2 $$
        $$ L_{photo} = \sum_{m \neq n} \| M I_n - R(I_m) \|^2 $$
        where $\mu_i$ is the brightness coefficient for view $i$, $M$ is a mask of pixels containing content, and $R(I_m)$ is the reprojected image from view $m$ [S1].
8.  **Parameter Update:** Use the ADAM optimizer to update all parameters (scene attributes and renderer weights) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def l1_loss(pred, gt):
    return np.mean(np.abs(pred - gt))

def adam_step(params, grads, lr, t, m, v, beta1=0.9, beta2=0.999, eps=1e-8):
    for p, g in zip(params, grads):
        m[p] = beta1 * m[p] + (1 - beta1) * g
        v[p] = beta2 * v[p] + (1 - beta2) * (g ** 2)
        m_hat = m[p] / (1 - beta1 ** t)
        v_hat = v[p] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return m, v

def joint_optimization(ground_truth_images, camera_poses, best_views, N_views, H, W, use_harmonization=False, lambda_mu=0.2):
    # Initialization [S1]
    latent_features = np.full((N_views, H, W, 6), 0.5)
    depth = np.zeros((N_views, H, W)) # Initialized from per-view meshes [S1]
    normals = np.zeros((N_views, H, W, 3))
    uncertainty = np.zeros((N_views, H, W))
    colors = np.array(ground_truth_images)
    mu = np.ones(N_views) if use_harmonization else None

    # Neural renderer initialized per Zhang et al. [S1]
    params = [latent_features, depth, normals, uncertainty, colors]
    if mu is not None: params.append(mu)
    m = {p: np.zeros_like(p) for p in params}
    v = {p: np.zeros_like(p) for p in params}

    # View selection [S1]
    selected_views = np.random.choice(best_views, size=9, replace=False)

    for iteration in range(1, 100001):
        # Leave-one-out strategy [S1]
        target_view_idx = np.random.choice(selected_views)
        input_view_indices = [v for v in selected_views if v != target_view_idx]

        # 3D lifting and splatting [S1]
        # Lift pixels to 3D using depth maps of corresponding input views and splat them to the target view
        # (Exact lifting and splatting implementation not given in sources)
        batch_features = []

        # Stack and scale features [S1]
        batch_features = np.stack(batch_features, axis=0)
        batch_features = sigmoid(batch_features)

        # Rendering [S1]
        # Feed batch through neural renderer to produce predicted image
        # (Renderer implementation not given in sources)
        predicted_image = np.zeros_like(ground_truth_images[0])

        # Loss computation [S1]
        if use_harmonization and mu is not None:
            gt_image = mu[target_view_idx] * ground_truth_images[target_view_idx]
            l_photo = 0.0
            for m_idx in input_view_indices:
                if m_idx != target_view_idx:
                    # Reproject and mask not given in sources
                    reprojected = np.zeros_like(ground_truth_images[0])
                    mask = np.ones_like(reprojected)
                    l_photo += np.mean((mask * gt_image - mask * reprojected) ** 2)
            l_mu = lambda_mu * np.sum((mu - 1.0) ** 2)
            loss = l1_loss(predicted_image, gt_image) + l_photo + l_mu
        else:
            loss = l1_loss(predicted_image, ground_truth_images[target_view_idx])

        # Update [S1]
        grads = compute_gradients(loss, params) # Placeholder for gradient computation
        m, v = adam_step(params, grads, lr=0.0001, t=iteration, m=m, v=v)

        # Renormalize normals to avoid numerical instabilities [S1]
        normals = normalize(normals)
```

### Parameters
*   **Learning Rates:**
    *   `lrCNN` (Renderer): 0.0001 [S1].
    *   `lrFeatures`: 0.001 [S1].
    *   `lrNormal`, `lrDepth`: 0.0001 [S1].
    *   `lrU` (Uncertainty): 0.01 [S1].
*   **Harmonization Weight ($\lambda$):** 0.2 [S1].
*   **Training Iterations:** 100,000 for standard scenes; 20,000 for small scenes (e.g., Hugo, Tree) [S1].
*   **Patch Size:** 150x150 [S1].

### Edge Cases and Pitfalls
*   **Numerical Instabilities:** Normal vectors can become unstable during optimization. Mitigation: Renormalize normals in every iteration [S1].
*   **Degenerate Solutions:** In harmonization, coefficients $\mu_i$ may collapse to 0. Mitigation: Add regularization term $L_\mu$ [S1].
*   **Overfitting:** Optimizing per-view attributes can lead to overfitting to specific views. Mitigation: Use leave-one-out strategy and multi-view consistency losses [S1].
*   **Precision:** Features are scaled to unit range via sigmoid to match color ranges [S1].

## Subtopics

### [Multi-view Style-Transfer](11496-multi-view-style-transfer.md)
Multi-view Style-Transfer (MVST) is a method to jointly optimize input image colors to match a given style while maintaining photo-consistency across multiple views. It leverages the differentiability of point-based reprojection to enforce multi-view consistency through a photo-consistency loss, distinguishing it from single-view style transfer methods. The loss function combines photo-consistency, style loss, and content loss: $L_{mvst} = L_{photo} + L_{style} + L_{content}$.

### Multi-View Harmonization
Multi-view harmonization is a technique to handle exposure and camera parameter fluctuations between views by optimizing a brightness coefficient per view [S1]. It models fluctuation as an additional coefficient $\mu_i$ per view, multiplied with the color of the corresponding input image [S1]. It is initialized to 1.0 and optimized with regularization to prevent degenerate solutions [S1].

### Full Scene Material and Lighting Optimization
This variant jointly optimizes all materials and lights in the scene under full global illumination [S2]. The loss function combines L1 difference between rendered and input images (downsized to 1/8), Gram matrix difference for crop pairs, and mean RGB color per object mask [S2]. The optimization is bound to a plausible texture manifold allowed by the node graph, acting as a prior to ensure high-quality textures without baking in lighting cues [S2].

### Stage II: Photometric Finetuning
This stage optimizes view-dependent color (Spherical Harmonics), per-splat scales, and opacities to capture photorealism, while jointly updating pose and deformation [S3, unofficial]. It uses a masked photometric loss combining L1 and D-SSIM on RGB channels, rendered with a random background to prevent memorization of environmental artifacts [S3, unofficial]. The loss is $L_{photo} = L_{rgb} + \lambda_{mask} L_{mask} + \lambda_{SH} L_{SH}$ [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Training for 100,000 iterations takes 12–14 hours on an RTX8000 GPU [S1]. Small scenes require 20,000 iterations (~3 hours) [S1].
*   **Memory Complexity:** Depends on the number of views and resolution, as features are stored per pixel per view [S1].
*   **Performance:** Achieves high-quality free-viewpoint rendering after optimization [S1].
*   **Strengths:** Joint optimization allows the renderer to adapt to scene imperfections and vice versa, leading to better convergence than sequential optimization [S1].
*   **Limitations:** High computational cost; sensitive to initialization; risk of overfitting if not regularized [S1].
*   **When to Use:** When high-fidelity novel view synthesis is required and sufficient computational resources are available [S1].
*   **When Not to Use:** For real-time applications or when computational resources are limited [S1].

## Background
The method originates from the work of Kopanas et al. [S1], who introduced per-view optimization for point-based neural rendering. It builds on earlier work in neural rendering and differentiable rendering [S1]. The approach addresses the limitations of fixed scene representations in neural rendering pipelines [S1].

## Sources
[S1] Point-Based Neural Rendering with Per-View Optimization, https://www.youtube.com/watch?v=TupOewenSAk, fetched 2026-10-31
[S2] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
[S3] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
