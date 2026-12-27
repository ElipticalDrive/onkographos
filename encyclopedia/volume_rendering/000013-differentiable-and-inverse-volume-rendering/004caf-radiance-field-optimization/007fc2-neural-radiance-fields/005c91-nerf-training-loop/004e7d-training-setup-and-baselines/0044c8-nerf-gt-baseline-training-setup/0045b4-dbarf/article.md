# DBARF

Also called: DBARF (Deep Bundle-Adjusting Generalizable Neural Radiance Fields), Deep Bundle-Adjusting Generalizable Neural Radiance Fields

## Overview
DBARF jointly optimizes Generalizable Neural Radiance Fields (GeNeRFs) and relative camera poses in a self-supervised manner without requiring accurate initial poses [S2]. It differs from BARF, which relies on coarse-to-fine training with positional encodings absent in GeNeRFs, by using a RAFT-like recurrent network to implicitly minimize feature consistency errors, bypassing direct gradient descent on the cost function [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of unposed images $\{I_i\}$ for a scene [S2].
*   **Outputs:** Optimized relative camera poses $\{P_{ij}\}$, depth maps $\{D_i\}$, and rendered novel views [S2].

**Data Structures:**
*   **Scene Graph:** A graph where nodes are images and edges connect "nearby" views [S2]. Constructed once per scene using SuperPoint keypoints and SuperGlue matches, filtered by epipolar constraints, and sorted by inlier count [S2].
*   **Feature Maps:** Extracted using a ResNet-like backbone with a Feature Pyramid Network (FPN) [S2].
*   **Cost Map:** A 2D map representing feature inconsistency between the target view and nearby views [S2].

**Algorithm Steps:**
1.  **Scene Graph Construction:** For a target view $i$, select nearby views $\mathcal{N}(i)$ from the precomputed scene graph based on the number of inlier matches [S2].
2.  **Feature Extraction:** Extract image features $\mathbf{F}_i$ for the target view and $\mathbf{F}_j$ for each nearby view $j \in \mathcal{N}(i)$ using the FPN backbone [S2].
3.  **3D Point Sampling:** For each target pixel $\mathbf{u}_i$, sample a patch $\mathcal{S}(\mathbf{u}_i)$ from the target view [S2]. Compute 3D points $\mathbf{X}_{\mathcal{S}(\mathbf{u}_i)}$ using the predicted depth map $D_i$ for the target view [S2].
4.  **Initialization:** Initialize relative poses $\mathbf{P}_{ij}^0$ and depth $D_i^0$ randomly [S2].
5.  **Cost Map Computation:** Compute the initial cost map $\mathcal{C}^0$ using the feature difference between the warped nearby features and the target features [S2]:
    $$
    \mathcal{C} = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \| \chi (\mathbf{K}_j \mathbf{P}_{ij} \mathbf{X}_{\mathcal{S}(\mathbf{u}_i)}, \mathbf{F}_j) - \chi (\mathcal{S}(\mathbf{u}_i), \mathbf{F}_i) \|
    $$
    where $\mathbf{K}_j$ is the intrinsics matrix, $\mathbf{P}_{ij} = \mathbf{P}_j \mathbf{P}_i^{-1}$ is the relative pose, $\chi$ is differentiable bilinear interpolation, and $\mathbf{X}_{\mathcal{S}(\mathbf{u}_i)}$ are 3D points derived from $D_i$ [S2].
6.  **Recurrent Pose and Depth Optimization:** Use a GRU (following RAFT-like architecture) to predict corrections $\Delta \mathbf{P}_{ij}$ and $\Delta D_i$ based on the cost map [S2]. Update poses and depth for $t$ iterations:
    $$
    \mathbf{P}_{ij}^{t+1} = \mathbf{P}_{ij}^t + \Delta \mathbf{P}_{ij}, \quad \mathbf{D}_i^{t+1} = \mathbf{D}_i^t + \Delta \mathbf{D}_i
    $$
    The cost map is updated after each iteration using the current poses and depth [S2].
7.  **Volume Rendering:** Use the optimized poses and features in a GeNeRF (e.g., IBRNet) to predict volume density and pixel color [S2]. Render the target image using volume rendering [S2].
8.  **Joint Training:** The pose optimizer and GeNeRF are jointly learned [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dbarf_training(images, scene_graph, ge_nerf, feature_backbone, pose_estimator, 
                   num_nearby_views, num_recurrent_iters, beta, lr_extractor, lr_ge_nerf, lr_pose, alpha):
    """
    DBARF Training Loop.
    images: List of input images.
    scene_graph: Precomputed scene graph defining nearby views for each image.
    ge_nerf: Generalizable NeRF model (e.g., IBRNet).
    feature_backbone: ResNet-like FPN for feature extraction.
    pose_estimator: GRU-based network for pose/depth correction.
    num_nearby_views: Number of nearby views to use (5 for pretraining, 10 for fine-tuning) [S2].
    num_recurrent_iters: Number of recurrent iterations for pose optimization (4) [S2].
    beta: Coefficient for loss weighting schedule (-1e5) [S2].
    alpha: Weight for SSIM vs L1 in photometric loss [S2].
    """
    # Standard gradient descent optimizers [G]
    opt_extractor = Optimizer(feature_backbone.parameters(), lr=lr_extractor)
    opt_ge_nerf = Optimizer(ge_nerf.parameters(), lr=lr_ge_nerf)
    opt_pose = Optimizer(pose_estimator.parameters(), lr=lr_pose)
    
    total_iterations = 200000  # Pretraining iterations [S2]
    for iteration in range(total_iterations):
        for target_img, nearby_indices in scene_graph.batches(images):
            nearby_imgs = [images[idx] for idx in nearby_indices[:num_nearby_views]]
            
            # 1. Feature Extraction [S2]
            F_target = feature_backbone(target_img)
            F_nearby = [feature_backbone(img) for img in nearby_imgs]
            
            # 2. Initialization [S2]
            P_ij = random_uniform_relative_poses(len(nearby_imgs))
            D_target = random_uniform_depth(target_img.shape)
            
            # 3. Recurrent Pose Optimization [S2]
            for t in range(num_recurrent_iters):
                # Compute 3D points from depth [S2]
                X_S = depth_to_3d_points(D_target, target_img.intrinsics)
                
                # Compute Cost Map [S2]
                C = compute_cost_map(F_target, F_nearby, P_ij, X_S, target_img.intrinsics)
                
                # Predict corrections using GRU [S2]
                delta_P, delta_D = pose_estimator(C, F_target, F_nearby, P_ij, D_target)
                
                # Update poses and depth [S2]
                P_ij = P_ij + delta_P
                D_target = D_target + delta_D
            
            # 4. Volume Rendering [S2]
            rendered_img = ge_nerf.render(target_img, P_ij, F_target, F_nearby)
            
            # 5. Loss Computation [S2]
            L_depth = compute_depth_smoothness_loss(D_target, target_img)
            L_photo = compute_photometric_loss(rendered_img, target_img, nearby_imgs, P_ij, alpha)
            L_rgb = compute_rgb_loss(rendered_img, target_img)
            
            weight = 2 ** (beta * iteration)
            L_final = weight * (L_depth + L_photo) + (1 - weight) * L_rgb
            
            # 6. Backpropagation [G]
            opt_extractor.zero_grad()
            opt_ge_nerf.zero_grad()
            opt_pose.zero_grad()
            L_final.backward()
            opt_extractor.step()
            opt_ge_nerf.step()
            opt_pose.step()

def compute_cost_map(F_target, F_nearby, P_ij, X_S, K):
    """
    Computes the feature consistency cost map.
    Matches Eq. 11 in [S2].
    """
    cost_sum = 0.0
    for j, F_j in enumerate(F_nearby):
        # Project 3D points to nearby view coordinates [S2]
        proj_coords = K @ (P_ij[j] @ X_S)
        # Sample features from nearby view using bilinear interpolation [G]
        F_j_warped = bilinear_interpolate(F_j, proj_coords)
        # Sample features from target view patch [G]
        F_target_patch = bilinear_interpolate(F_target, X_S)
        # Compute L2 norm difference [S2]
        cost_sum += norm(F_j_warped - F_target_patch)
    return cost_sum / len(F_nearby)

def compute_depth_smoothness_loss(D, I):
    """
    Edge-aware depth smoothness loss. Matches Eq. 13 in [S2].
    """
    dD_x, dD_y = gradient(D, axis=0), gradient(D, axis=1)
    dI_x, dI_y = gradient(I, axis=0), gradient(I, axis=1)
    return abs(dD_x) * exp(-abs(dI_x)) + abs(dD_y) * exp(-abs(dI_y))

def compute_photometric_loss(rendered_img, target_img, nearby_imgs, P_ij, alpha):
    """
    Warped photometric loss. Matches Eq. 14 in [S2].
    """
    loss_sum = 0.0
    for j, nearby_img in enumerate(nearby_imgs):
        # Warp nearby image to target view using P_ij [S2]
        warped_img = warp_image(nearby_img, P_ij[j], target_img.intrinsics)
        # SSIM Loss [S2]
        ssim_val = structural_similarity(warped_img, target_img)
        # L1 Loss [S2]
        l1_val = norm(warped_img - target_img)
        loss_sum += alpha * (1 - ssim_val) / 2 + (1 - alpha) * l1_val
    return loss_sum / len(nearby_imgs)

def compute_rgb_loss(rendered_img, target_img):
    """
    Photometric error between rendered and ground truth.
    """
    return norm(rendered_img - target_img)

# Helper definitions [G]
def bilinear_interpolate(feature_map, coords):
    # [G] Standard differentiable bilinear interpolation of feature map at normalized coordinates
    return feature_map[coords]

def gradient(tensor, axis):
    return tensor[1:] - tensor[:-1] if axis == 0 else tensor[:, 1:] - tensor[:, :-1]

def norm(tensor):
    return sqrt(sum(p**2 for p in tensor.flatten()))

def warp_image(img, pose, intrinsics):
    # [G] Standard projective warping using pose and intrinsics
    return img

def structural_similarity(a, b):
    # [G] Standard SSIM computation
    return 1.0

def random_uniform_relative_poses(n):
    return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] * n

def random_uniform_depth(shape):
    return [[1.0]*shape[1] for _ in range(shape[0])]

def depth_to_3d_points(depth, intrinsics):
    # [G] Standard back-projection of depth map to 3D points using inverse intrinsics
    return depth

class Optimizer:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
    def zero_grad(self):
        pass
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p -= self.lr * p.grad
```

**Parameters:**
*   **Learning Rate (Feature Extractor):** $1 \times 10^{-3}$ (pretraining), $5 \times 10^{-4}$ (fine-tuning) [S2].
*   **Learning Rate (GeNeRF):** $5 \times 10^{-4}$ (pretraining), $2 \times 10^{-4}$ (fine-tuning) [S2].
*   **Learning Rate (Pose Optimizer):** $2 \times 10^{-4}$ (pretraining), $1 \times 10^{-5}$ (fine-tuning) [S2].
*   **Nearby Views:** 5 during pretraining, 10 during fine-tuning and evaluation [S2].
*   **Pose Update Iterations:** 4 per batch [S2].
*   **Training Iterations:** 200,000 pretraining, 60,000 fine-tuning [S2].
*   **Beta Coefficient:** $-1 \times 10^{5}$ [S2].

**Edge Cases and Pitfalls:**
*   Direct gradient descent on camera poses with GeNeRFs fails because image features can be outliers (e.g., due to occlusion), causing erroneous gradients [S2].
*   ResNet features create non-smooth cost maps that coarse-to-fine strategies cannot fix due to the lack of positional encodings in GeNeRFs [S2].
*   NeRF randomly samples points during training, losing spatial information of features if the cost function is taken directly as input [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the number of nearby views, recurrent iterations, and GeNeRF inference [S2]. The recurrent optimization adds a fixed overhead per batch (4 iterations) [S2].
*   **Memory Complexity:** Requires storing feature maps for target and nearby views, and intermediate cost maps during recurrent updates [S2].
*   **Training Hardware:** Single 24G NVIDIA RTX A5000 GPU [S2].
*   **Strengths:** Handles unposed images effectively; bypasses gradient issues associated with direct optimization in GeNeRFs [S2].
*   **Limitations:** Scene graph construction is a one-time preprocessing step per scene [S2].

## Background
DBARF was proposed in 2023 by the authors of the paper "DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields" [S2]. It addresses the limitations of BARF, which uses positional encodings for coarse-to-fine training, a technique not applicable to GeNeRFs like IBRNet that operate directly on features [S2]. The method is inspired by RAFT for optical flow and BANet for cost volume processing [S2].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00011, fetched 2026-10-29
