# Simple-RF
Also called: Simple Radiance Fields

## Overview
Simple-RF is a regularization framework for sparse-input radiance fields that mitigates floaters and duplication artifacts by supervising a high-capability "main" model with depth estimates from lower-capability "augmented" models [S1]. It differs from sibling methods like [NeRF with Softplus Activation and Importance Sampling](3524-nerf-with-softplus-activation-and-importance-sampling.md) or [GeCoNeRF](8905-geconerf.md) by not modifying the network architecture's forward pass for view synthesis, but rather by introducing a parallel, reduced-capacity auxiliary network that provides geometric priors only during training [S1]. Unlike [3DGS](15507-3d-gaussian-splatting-initialization-training-schedule.md) which requires specific initialization studies for sparse inputs, Simple-RF is applicable to various explicit (TensoRF, iNGP, ZipNeRF) and implicit (NeRF) models without modifying the inference pipeline [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of $M$ input images with known camera poses [S1].
*   **Outputs:** A trained main radiance field model $F_{main}$ capable of novel view synthesis. The augmented models are discarded after training [S1].

**Data Structures:**
The method operates on two parallel radiance field representations for each base architecture (e.g., NeRF, TensoRF, ZipNeRF):
1.  **Main Model ($F_{main}$):** The full-capacity model [S1].
2.  **Augmented Model ($F_{aug}$):** A reduced-capacity version of the main model [S1]. The reduction strategy depends on the base architecture:
    *   **Simple-NeRF:** Reduces the degree of positional encoding and disables view-dependent radiance features [S1].
    *   **Simple-TensoRF:** Reduces the number and resolutions of decomposed tensor components [S1].
    *   **Simple-ZipNeRF:** Reduces the size of the hash table [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize $F_{main}$ and $F_{aug}$ with the same architecture parameters, then apply the specific capacity-reduction modifications to $F_{aug}$ [S1].
2.  **Forward Pass (Rendering):** For each training image, shoot rays through the scene [S1]. Sample $N$ 3D points $p_1, \dots, p_N$ along each ray, where $p_1$ is closest to the camera and $p_N$ is farthest [S1].
3.  **Field Query:** Query both $F_{main}$ and $F_{aug}$ at each point $p_i$ to obtain density $\sigma_i$ and latent feature $h_i$, then compute color $c_i$ using viewing direction $v$ [S1]:
    $$ \sigma_i, h_i = F_1 (p_i), \quad c_i = F_2 (h_i, v) $$
    *(Note: $F_1$ produces density and latent features; $F_2$ produces color from latent features and view direction)* [S1].
4.  **Volume Rendering:** Compute the rendered color $c$ for each pixel by integrating along the ray using weights $w_i$ [S1]:
    $$ w_i = \exp \left( -\sum_{j=1}^{i-1} \delta_j \sigma_j \right) \cdot (1 - \exp (-\delta_i \sigma_i)) $$
    $$ c = \sum_{i=1}^{N} w_i c_i $$
    where $\delta_i$ is the distance between $p_i$ and $p_{i+1}$ [S1].
5.  **Depth Estimation:** Compute the expected ray termination length (depth) $z$ for each pixel from both models [S1]:
    $$ z = \sum_{i=1}^{N} w_i z_i $$
    where $z_i$ is the depth of sample point $p_i$ [S1].
6.  **Reliability Check (Reprojection):** To determine if the depth estimates from $F_{aug}$ are accurate, reproject pixels using the estimated depth $z_{aug}$ onto a different nearest training view [S1]. Compare the reprojected pixels with the corresponding images in that nearest training view to calculate a reprojection error [S1].
7.  **Depth Supervision Loss ($L_{aug}$):** Determine which model (main or augmented) provides more reliable depth based on the reprojection error [S1]. Apply the depth supervision loss from the more reliable model to the other model [S1].
8.  **Photometric Loss:** Compute the standard photometric loss $L_{ph}$ between the rendered color $c$ and the ground truth pixel color $\hat{c}$ [S1]:
    $$ L_{ph} = \| c - \hat{c} \|_2 $$
9.  **Optimization:** Update both $F_{main}$ and $F_{aug}$ using their respective combined losses (photometric loss plus conditional depth supervision from the other model) [S1].
10. **Inference:** Discard $F_{aug}$. Use only $F_{main}$ for novel view synthesis [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_simple_rf(input_images, camera_poses, main_model, aug_model, N=128, lr=1e-4, lambda_depth=1.0, threshold=0.05):
    optimizer_main = Optimizer(main_model.parameters(), lr)
    optimizer_aug = Optimizer(aug_model.parameters(), lr)

    for epoch in range(100):
        for image, pose in zip(input_images, camera_poses):
            rays = generate_rays(pose, image.shape)
            points = sample_points_along_rays(rays, N)

            sigma_main, h_main = main_model.query(points)
            c_main = main_model.decode_color(h_main, rays.directions)

            sigma_aug, h_aug = aug_model.query(points)
            c_aug = aug_model.decode_color(h_aug, rays.directions)

            deltas = compute_deltas(points)
            transmittance_main = compute_transmittance(sigma_main, deltas)
            weights_main = transmittance_main * (1.0 - torch.exp(-deltas * sigma_main))
            rendered_color_main = torch.sum(weights_main * c_main, dim=0)

            transmittance_aug = compute_transmittance(sigma_aug, deltas)
            weights_aug = transmittance_aug * (1.0 - torch.exp(-deltas * sigma_aug))
            rendered_color_aug = torch.sum(weights_aug * c_aug, dim=0)

            loss_ph_main = compute_mse(rendered_color_main, image)
            loss_ph_aug = compute_mse(rendered_color_aug, image)

            depth_main = torch.sum(weights_main * points.depths, dim=0)
            depth_aug = torch.sum(weights_aug * points.depths, dim=0)

            nearest_idx = find_nearest_view(pose, camera_poses)
            nearest_image = input_images[nearest_idx]
            nearest_pose = camera_poses[nearest_idx]

            reprojected = reproject_pixels(depth_aug, pose, nearest_pose)
            reprojection_error = compute_mse(reprojected, nearest_image)

            if reprojection_error < threshold:
                loss_depth = compute_mse(depth_main, depth_aug)
                loss_total_main = loss_ph_main + lambda_depth * loss_depth
                loss_total_aug = loss_ph_aug
            else:
                loss_depth = compute_mse(depth_aug, depth_main)
                loss_total_main = loss_ph_main
                loss_total_aug = loss_ph_aug + lambda_depth * loss_depth

            optimizer_main.zero_grad()
            loss_total_main.backward()
            optimizer_main.step()

            optimizer_aug.zero_grad()
            loss_total_aug.backward()
            optimizer_aug.step()

# Helper definitions
def generate_rays(pose, shape):
    # Cast rays from camera pose through each pixel center
    return Rays(pose=pose, shape=shape)

def sample_points_along_rays(rays, N):
    # Sample N points uniformly along each ray within the bounding volume
    return Points(rays=rays, N=N)

def compute_deltas(points):
    # Compute distances between consecutive samples; pad last with 0.0
    deltas = [points[i+1].depth - points[i].depth for i in range(len(points)-1)] + [0.0]
    return torch.tensor(deltas)

def compute_transmittance(sigma, deltas):
    # Accumulate transmittance T_i = exp(-sum_{j=1}^{i-1} delta_j * sigma_j)
    T = [1.0]
    for s, d in zip(sigma, deltas):
        T.append(T[-1] * math.exp(-s * d))
    return torch.tensor(T[:-1])

def compute_mse(pred, target):
    return torch.mean((pred - target) ** 2)

def find_nearest_view(pose, poses):
    return min(range(len(poses)), key=lambda i: torch.norm(pose - poses[i]))

def reproject_pixels(depth, current_pose, target_pose):
    # Project 3D points (depth * ray_direction + camera_origin) from current view to 2D in target view
    return project_to_2d(depth, current_pose, target_pose)

class Optimizer:
    def __init__(self, params, lr): self.params = params; self.lr = lr
    def zero_grad(self):
        for p in self.params: p.grad = None
    def step(self):
        for p in self.params:
            if p.grad is not None: p.data -= self.lr * p.grad
```

**Parameters:**
*   $N$: The number of 3D points sampled along a ray for volume rendering [S1].
*   $\lambda_{depth}$: Weight for the depth supervision loss $L_{aug}$ [S1, implied].
*   $THRESHOLD$: Reprojection error threshold for determining depth reliability [S1, not given].

**Edge Cases and Pitfalls:**
*   **Inference Overhead:** Augmented models are not used during inference, ensuring no performance overhead for novel view synthesis [S1].
*   **Sub-optimal Solutions:** Naïvely reducing the capacity of radiance fields may lead to sub-optimal solutions in certain regions; hence, the augmented model is used only for supervision, not as the final model [S1].
*   **Sharp Discontinuities:** Augmented models that learn only smooth depth transitions may fail to learn sharp depth discontinuities at object boundaries [S1].
*   **Reliability Estimation:** The reliability of depth estimates must be gauged by reprojection; using inaccurate depth estimates for supervision can degrade performance [S1].

## Subtopics

### [NeRF with Softplus Activation and Importance Sampling](3524-nerf-with-softplus-activation-and-importance-sampling.md)
Adapts NeRF with Softplus and importance sampling for stable optimization. Choose when stable training with uniform weights is needed.

### [Gradient Scaling for Near-Camera Training](7379-gradient-scaling-for-near-camera-training.md)
Prevents background collapse by scaling gradients near the camera. Choose when near-camera floaters are prevalent.

### [PlaNeRF](7394-planerf.md)
Unsupervised 3D plane regularization for urban scenes. Choose for large-scale urban reconstruction with flat surfaces.

### [Hard Sample Mining for NeRF Optimization](7722-hard-sample-mining-for-nerf-optimization.md)
Accelerates training by backpropagating only hard samples. Choose for memory/compute efficiency.

### [Lambertian Augmentation](8108-lambertian-augmentation.md)
Disables view-dependent radiance in coarse NeRF to mitigate shape-radiance ambiguity. Choose when duplication artifacts are caused by view-dependent color.

### [GeCoNeRF](8905-geconerf.md)
Enforces geometric consistency via depth-guided warping and feature-level consistency. Choose for few-shot NeRF with specular effects.

### [SinNeRF Loss and Annealing Strategy](11022-sinnerf-loss-and-annealing-strategy.md)
Composite objective with annealing for single-image NeRF. Choose for single-image reconstruction.

## Operating characteristics
*   **Time Complexity:** Training time increases due to the parallel training of the augmented model and the reprojection reliability check [S1]. The reprojection step adds computational overhead per iteration [S1].
*   **Memory Complexity:** Memory usage increases by the size of the augmented model, which is smaller than the main model but still significant [S1].
*   **Measured Performance:** Simple-RF achieves significant improvement in performance on datasets including forward-facing scenes (NeRF-LLFF), unbounded forward-facing scenes (RealEstate-10K), unbounded 360° scenes (MipNeRF360), and bounded 360° scenes (NeRF-Synthetic) in the few-shot setting [S1].
*   **Scaling:** The method is applicable to various explicit models (TensoRF, iNGP, ZipNeRF) and implicit models (NeRF) [S1].
*   **Strengths:** Mitigates floaters and duplication artifacts in sparse input settings; no inference overhead; applicable to multiple radiance field architectures [S1].
*   **Limitations:** Requires careful design of augmented models for each architecture; reliability check adds complexity; may not handle sharp depth discontinuities well if the augmented model is too smooth [S1].
*   **When to Use:** Sparse input radiance field reconstruction where floaters and duplication artifacts are problematic [S1].
*   **When Not to Use:** When inference speed is critical and the overhead of training augmented models is unacceptable (though inference itself is unaffected); when the scene has sharp depth discontinuities that the augmented model cannot capture [S1].

## Background
Simple-RF was introduced in the paper "Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions" by Nagabhushan Somraj, Sai Harsha Mupparaju, Adithyan Karanayil, and Rajiv Soundararajan [S1]. The method is based on Occam’s razor principle, regularizing radiance fields to choose simpler solutions over complex ones [S1]. It addresses the shortcomings of radiance fields with sparse input views, such as undesired depth discontinuities (floaters) and shape-radiance ambiguity (duplication artifacts) [S1]. The method was evaluated on NeRF-LLFF, RealEstate-10K, MipNeRF360, and NeRF-Synthetic datasets [S1].

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
