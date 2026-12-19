# Simple-RF
Also called: Simple Radiance Fields

## Overview
Simple-RF is a regularization framework for sparse-input radiance field optimization that mitigates floaters and duplication artifacts by supervising a high-capability "main" model with depth estimates from a lower-capability "augmented" model [S1]. It differs from sibling methods by enforcing an Occam’s razor principle—constraining the model to learn simpler solutions over complex ones [S1]. Unlike [3D Gaussian Splatting](15507-3d-gaussian-splatting-initialization-training-schedule.md) which requires specialized initialization for sparse inputs, Simple-RF is applicable to various explicit (TensoRF, ZipNeRF) and implicit (NeRF) representations without modifying the inference pipeline [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A sparse set of $M$ input images $\{I_k\}_{k=1}^M$ with known camera poses [S1].
- **Outputs:** A trained main radiance field model $F_{main}$ capable of novel view synthesis [S1]. The augmented models are discarded after training [S1].

**Data Structures:**
The method operates on two parallel model instances for a given base architecture (e.g., NeRF, TensoRF, ZipNeRF) [S1]:
1.  **Main Model ($F_{main}$):** The full-capability radiance field [S1].
2.  **Augmented Model ($F_{aug}$):** A reduced-capability version of the same architecture [S1].

The specific reduction depends on the base architecture [S1]:
-   **For NeRF:** Reduce the degree of positional encoding (PE) and disable view-dependent radiance features (force view-independent color) [S1].
-   **For TensoRF:** Reduce the number of decomposed tensor components and their resolutions [S1].
-   **For ZipNeRF:** Reduce the size of the hash table [S1].

**Volume Rendering Preliminaries:**
Both models query a radiance field $F = F_1 \bullet F_2$ at a point $p_i$ along a ray to obtain view-independent density $\tilde{\tau}_i$ (or $\sigma_i$) and latent feature $h_i$, then compute view-dependent color $c_i$ using viewing direction $v$ [S1]:
$$
\tilde{\tau}_i, h_i = F_1 (p_i)
$$
$$
c_i = F_2 (h_i, v)
$$
The volume rendering weight $w_i$ for sample $i$ is computed as [S1]:
$$
w_i = \exp \left( -\sum_{j=1}^{i-1} \delta_j \tilde{\tau}_j \right) \cdot (1 - \exp (-\delta_i \tilde{\tau}_i))
$$
where $\delta_j$ is the distance between adjacent samples [S1]. The rendered color is $c = \sum_{i=1}^N w_i c_i$, and the expected depth is $z = \sum_{i=1}^N w_i z_i$, where $z_i$ is the depth of sample $p_i$ [S1].

**Algorithm Steps:**

1.  **Initialization:** Initialize $F_{main}$ and $F_{aug}$ with the same architecture but with $F_{aug}$ parameters modified to reduce capacity as defined above [S1].
2.  **Forward Pass (Training):** For each training image $I_k$ with pose $P_k$, shoot rays through each pixel [S1]. Sample $N$ 3D points $p_1, \dots, p_N$ along each ray [S1]. Query both $F_{main}$ and $F_{aug}$ to obtain densities, features, and colors [S1]. Render predicted colors $\hat{c}_{main}$ and $\hat{c}_{aug}$ using volume rendering [S1]. Compute expected depths $z_{main}$ and $z_{aug}$ from the weights and sample depths [S1].
3.  **Reliability Check (Reprojection):** Select a "nearest" training view $I_{near}$ (different from $I_k$) that has a good geometric overlap with the current ray [S1]. Reproject the pixels of $I_k$ onto $I_{near}$ using the estimated depth $z_{aug}$ (or $z_{main}$) [S1]. Compare the reprojected pixel colors with the actual colors in $I_{near}$ [S1]. Calculate a reprojection error metric (e.g., photometric difference) [S1].
4.  **Depth Supervision Loss ($L_{aug}$):** Determine which model provides more accurate depth based on the reprojection error [S1]. If $F_{aug}$'s reprojection error is lower than $F_{main}$'s, $z_{aug}$ is considered reliable [S1]. Apply a depth supervision loss $L_{aug}$ from the more reliable model to the other [S1]. If neither is reliable or the error is high, $L_{aug}$ is not applied or weighted to zero [S1].
5.  **Photometric Loss:** Compute the standard photometric loss $L_{ph} = \|c - \hat{c}\|^2$ against the ground truth pixel color $\hat{c}$ [S1].
6.  **Optimization Step:** Minimize the total loss $L = L_{ph} + \lambda L_{aug}$ (where $\lambda$ is a weighting factor) using gradient descent [S1]. Update parameters for both $F_{main}$ and $F_{aug}$ in tandem [S1].
7.  **Inference:** Discard $F_{aug}$ [S1]. Use only $F_{main}$ for novel view synthesis [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mean_squared_error(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

def adam_step(parameters, gradients, lr, t):
    # Simplified Adam update for demonstration
    for param, grad in zip(parameters, gradients):
        param -= lr * grad
    return parameters

def generate_rays(image_shape, camera_pose):
    # Returns list of (origin, direction) for each pixel
    rays = []
    for y in range(image_shape[0]):
        for x in range(image_shape[1]):
            origin = camera_pose['origin']
            direction = normalize(camera_pose['view_matrix'] @ [x, y, 0, 1])
            rays.append((origin, direction))
    return rays

def sample_points(ray_origin, ray_direction, num_samples, near, far):
    depths = [near + i * (far - near) / num_samples for i in range(num_samples)]
    points = []
    for d in depths:
        points.append([ray_origin[i] + ray_direction[i] * d for i in range(3)])
    return points, depths

def query_radiance_field(model, points, directions):
    # Returns densities, features, colors
    densities = [model.query_density(p) for p in points]
    features = [model.query_feature(p) for p in points]
    colors = [model.query_color(f, v) for f, v in zip(features, directions)]
    return densities, features, colors

def volume_render(densities, colors, depths):
    N = len(densities)
    weights = []
    transmittance = 1.0
    for i in range(N):
        delta = depths[i] - (depths[i-1] if i > 0 else 0)
        tau = densities[i]
        w = transmittance * (1 - math.exp(-delta * tau))
        weights.append(w)
        transmittance *= math.exp(-delta * tau)
    color = sum(w * c for w, c in zip(weights, colors))
    depth = sum(w * d for w, d in zip(weights, depths))
    return color, depth, weights

def find_nearest_view(current_pose, training_views):
    # Returns view with smallest distance between origins
    best_view = min(training_views, key=lambda v: math.dist(v['origin'], current_pose['origin']))
    return best_view

def reproject_depth(depth_map, current_pose, target_pose):
    # Projects 3D points from current depth to target view
    projected_colors = []
    for u, v in depth_map:
        point_3d = unproject(u, v, depth_map[u,v], current_pose)
        projected_uv = project(point_3d, target_pose)
        projected_colors.append(interpolate_color(target_pose['image'], projected_uv))
    return projected_colors

def photometric_error(reprojected, target_image):
    return mean_squared_error(reprojected, target_image.flatten())

def train_simple_rf(main_model, aug_model, training_images, num_epochs, lr):
    optimizer_main = {'params': main_model.parameters(), 'lr': lr}
    optimizer_aug = {'params': aug_model.parameters(), 'lr': lr}

    for epoch in range(num_epochs):
        for image, pose in training_images:
            rays = generate_rays(image.shape, pose)
            origins, directions = zip(*rays)

            # Forward pass
            d_main, _, c_main = query_radiance_field(main_model, origins, directions)
            d_aug, _, c_aug = query_radiance_field(aug_model, origins, directions)

            # Volume rendering
            depths = [pose['near'] + i * (pose['far'] - pose['near']) / len(rays) for i in range(len(rays))]
            c_render_main, z_main, _ = volume_render(d_main, c_main, depths)
            c_render_aug, z_aug, _ = volume_render(d_aug, c_aug, depths)

            # Photometric loss
            loss_ph = mean_squared_error(c_render_main, image.flatten())

            # Reliability check
            nearest_view = find_nearest_view(pose, training_images)
            err_main = photometric_error(reproject_depth(z_main, pose, nearest_view['pose']), nearest_view['image'])
            err_aug = photometric_error(reproject_depth(z_aug, pose, nearest_view['pose']), nearest_view['image'])

            # Depth supervision
            loss_aug = 0.0
            if err_aug < err_main:
                loss_aug = mean_squared_error(z_main, z_aug)
            else:
                loss_aug = mean_squared_error(z_aug, z_main)

            # Optimization
            total_loss = loss_ph + loss_aug
            grad_main = compute_gradients(total_loss, main_model)
            grad_aug = compute_gradients(total_loss, aug_model)
            optimizer_main['params'] = adam_step(optimizer_main['params'], grad_main, lr, epoch)
            optimizer_aug['params'] = adam_step(optimizer_aug['params'], grad_aug, lr, epoch)
```

**Parameters:**
-   $N$: Number of 3D points sampled along a ray. Not given in the sources.
-   $\lambda$: Weight for the depth supervision loss $L_{aug}$. Not given in the sources.
-   Reprojection threshold: A tolerance for reprojection error to determine "accuracy." Not given in the sources.

**Edge Cases and Pitfalls:**
-   **Inference Overhead:** Augmented models are strictly training-time constructs. They must be discarded before inference to avoid performance overhead [S1].
-   **Unreliable Supervision:** If the augmented model's depth is inaccurate (high reprojection error), applying $L_{aug}$ can degrade the main model. The reliability check is critical [S1].
-   **Over-Simplification:** Naïvely reducing capacity can lead to sub-optimal solutions in complex regions. Since lower-capability models cannot learn complex solutions where necessary, the tandem training uses the higher-capability model as the main model while the augmented model provides guidance on where simpler solutions are sufficient [S1].
-   **Sparse Inputs:** The method is specifically designed for sparse input settings where standard radiance fields suffer from floaters and duplication [S1].

## Subtopics

### [NeRF with Softplus Activation and Importance Sampling](3524-nerf-with-softplus-activation-and-importance-sampling.md)
Adapts NeRF with Softplus and importance sampling for stable optimization. Choose when gradient stability is the primary concern, rather than geometric regularization from simpler models.

### [Gradient Scaling for Near-Camera Training](7379-gradient-scaling-for-near-camera-training.md)
Addresses near-camera floaters via gradient scaling. Choose when floaters are localized near the camera plane.

### [PlaNeRF](7394-planerf.md)
Enforces planar geometry for urban scenes. Choose for large-scale urban reconstruction with flat surfaces.

### [Hard Sample Mining for NeRF Optimization](7722-hard-sample-mining-for-nerf-optimization.md)
Accelerates training by pruning easy samples. Choose when computational efficiency is the bottleneck.

### [Lambertian Augmentation](8108-lambertian-augmentation.md)
Disables view-dependent radiance in a sub-model to mitigate shape-radiance ambiguity. This is a specific component of Simple-NeRF's augmented model design.

### [GeCoNeRF](8905-geconerf.md)
Enforces feature-level geometric consistency. Choose when view-dependent specular effects must be preserved while ensuring geometric consistency.

### [SinNeRF Loss and Annealing Strategy](11022-sinnerf-loss-and-annealing-strategy.md)
Defines loss scheduling for single-image NeRF. Choose for single-image reconstruction scenarios.

## Operating characteristics
-   **Time Complexity:** Training time increases due to the simultaneous training of two models ($F_{main}$ and $F_{aug}$) and the additional reprojection step for reliability checking. The reprojection step involves rendering from a second viewpoint, effectively doubling the forward pass cost per iteration plus the reprojection cost.
-   **Memory Complexity:** Memory usage increases by the size of the augmented model's parameters. Since the augmented model is a reduced-capacity version, the overhead is less than doubling, but still significant.
-   **Measured Performance:** Simple-RF achieves significant improvement in performance on sparse input datasets including NeRF-LLFF, RealEstate-10K, MipNeRF360, and NeRF-Synthetic [S1]. It mitigates floaters and duplication artifacts effectively.
-   **Scaling:** The method scales to various radiance field representations (NeRF, TensoRF, ZipNeRF) by adapting the augmentation strategy to the specific architecture's components [S1].
-   **Strengths:** No inference overhead; applicable to multiple explicit and implicit models; addresses root causes of sparse-input artifacts (overfitting to complex solutions).
-   **Limitations:** Requires careful tuning of the augmentation strategy for each base model; relies on the assumption that simpler solutions are more reliable in certain regions, which may not hold for all scene types.

## Background
Simple-RF was introduced in the paper "Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions" by Nagabhushan Somraj, Sai Harsha Mupparaju, Adithyan Karanayil, and Rajiv Soundararajan [S1]. The work is motivated by the observation that radiance fields trained with sparse inputs often overfit, leading to artifacts like floaters (due to high-frequency components) and duplication (due to shape-radiance ambiguity). The method applies Occam’s razor principle, regularizing the field to choose simpler solutions where possible. It builds on the principles of [Radiance-field optimization](44-radiance-field-optimization.md) and addresses limitations of prior methods like [3DGS](15507-3d-gaussian-splatting-initialization-training-schedule.md) which require separate initialization studies for sparse inputs.

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
