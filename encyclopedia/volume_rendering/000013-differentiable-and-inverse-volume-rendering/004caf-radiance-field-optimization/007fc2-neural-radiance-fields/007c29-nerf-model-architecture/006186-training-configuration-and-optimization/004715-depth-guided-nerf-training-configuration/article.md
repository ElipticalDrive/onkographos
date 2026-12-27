# Depth-Guided NeRF Training Configuration

Also called: Depth-Guided NeRF, DäRF Training Configuration

## Overview
This configuration defines the training protocol for Neural Radiance Fields (NeRF) that incorporate depth priors [S1]. It distinguishes itself from standard NeRF training by integrating a depth loss term and modifying the network architecture with dropout layers [S1]. The exact baseline role for other methods is not given in the sources.

## How it works
**Inputs:**
*   Camera poses and intrinsics [S1].
*   RGB images [S1].
*   Ground truth depth maps [S1].
*   Positional encoding parameters for the NeRF MLP [S1].

**Outputs:**
*   Optimized NeRF weights (MLP parameters) [S1].
*   Depth scale parameter [S1].

**Data Structures:**
*   **NeRF MLP:** Standard multi-layer perceptron with positional encoding. The first eight fully connected ReLU-activated layers are followed by dropout layers [S1].
*   **Depth Scale:** A scalar parameter used to align predicted depth with ground truth depth [S1].

**Parameters:**
*   **Depth Loss Weight ($\lambda$):** $0.007$ for most scenes; $0.02$ for scene 710 [S1].
*   **Uncertainty Weight ($\gamma$):** $1$ [S1].
*   **Optimizer:** Adam [S1].
*   **Initial Learning Rate:** $5 \times 10^{-4}$ [S1].
*   **Learning Rate Schedule:** Reduce to $5 \times 10^{-5}$ after $80\%$ of total steps [S1].
*   **Weight Decay:** $1 \times 10^{-6}$ [S1].
*   **Total Training Steps:** $500,000$ [S1].
*   **Depth Scale Learning Rate:** $1 \times 10^{-7}$ [S1].
*   **Dropout Probability:** $0.1$ [S1].
*   **Depth Threshold ($\tau$):** Calculated as $\tau = (\text{max\_depth} - \text{min\_depth}) \cdot 0.0001$ [S1]. For ScanNet, $\text{max\_depth} = 10$ and $\text{min\_depth} = 0.001$ [S1].

**Steps:**
1.  **Initialize** the NeRF MLP weights and the depth scale parameter [S1].
2.  **Modify Architecture:** Insert dropout layers with probability $p=0.1$ after each of the first eight fully connected ReLU-activated layers in the positional encoding branch [S1].
3.  **Sample Rays:** For each training step, sample rays through the scene and query points along these rays using stratified or importance sampling [G].
4.  **Render:** Compute the predicted color and depth for each ray using the NeRF MLP and volume rendering [S1].
5.  **Compute Photometric Loss:** Calculate the Mean Squared Error (MSE) or L1 loss between rendered pixel colors and ground truth RGB images [G].
6.  **Compute Depth Loss:**
    *   Identify pixels with valid ground truth depth indices $k \in \{1, \dots, K\}$ [S1].
    *   Calculate the threshold $\tau$ based on the scene's depth range [S1].
    *   Compute the depth loss using the uncertainty weight $\gamma$ and weight $\lambda$ [S1]. The exact loss formula is not given in the sources, but evaluation metrics include RMSE, Log-RMSE, AbsRel, and SqRel [S1].
7.  **Combine Losses:** The exact combination formula is not given in the sources, but the depth loss is weighted by $\lambda$ and uncertainty by $\gamma$ [S1].
8.  **Update Weights:** Use the Adam optimizer with the specified learning rates and weight decay to update the NeRF weights and the depth scale parameter [S1].
9.  **Schedule:** After $80\%$ of the total $500,000$ steps, reduce the main learning rate to $5 \times 10^{-5}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_depth_guided_nerf(camera_poses, intrinsics, rgb_images, depth_maps, scene_id):
    mlp_weights = initialize_weights()
    depth_scale = 1.0
    mlp_lr = 5e-4
    depth_scale_lr = 1e-7
    weight_decay = 1e-6
    total_steps = 500000
    schedule_step = int(total_steps * 0.8)
    lambda_depth = 0.02 if scene_id == 710 else 0.007
    gamma = 1.0
    dropout_prob = 0.1

    for step in range(total_steps):
        rays, points = sample_rays(camera_poses, intrinsics)
        colors, depths = forward_pass(mlp_weights, points, rays, dropout_prob)

        gt_colors = get_ground_truth_colors(rays, rgb_images)
        gt_depths = get_ground_truth_depths(rays, depth_maps)

        photometric_loss = mean_squared_error(colors, gt_colors)

        valid_mask = [d > 0 for d in gt_depths]
        if any(valid_mask):
            max_depth = 10.0
            min_depth = 0.001
            tau = (max_depth - min_depth) * 0.0001
            depth_loss = compute_depth_loss(depths, gt_depths, valid_mask, tau, lambda_depth, gamma)
        else:
            depth_loss = 0.0

        total_loss = photometric_loss + depth_loss

        grads_mlp, grads_scale = compute_gradients(total_loss, mlp_weights, depth_scale)
        current_mlp_lr = mlp_lr if step < schedule_step else 5e-5
        mlp_weights = [w - current_mlp_lr * (g + weight_decay * w) for w, g in zip(mlp_weights, grads_mlp)]
        depth_scale = depth_scale - depth_scale_lr * grads_scale

    return mlp_weights, depth_scale

def initialize_weights():
    return [0.0] * num_params

def sample_rays(poses, intrinsics):
    # Stratified or importance sampling of rays through the scene [G]
    return rays, points

def forward_pass(weights, points, rays, dropout_prob):
    # Query MLP with positional encoding
    # Apply dropout with probability dropout_prob after each of the first 8 fully connected ReLU layers [S1]
    return colors, depths

def get_ground_truth_colors(rays, images):
    return [image[ray.pixel] for ray in rays]

def get_ground_truth_depths(rays, depth_maps):
    return [depth_map[ray.pixel] for ray in rays]

def mean_squared_error(pred, gt):
    return sum((p - g)**2 for p, g in zip(pred, gt)) / len(pred)

def compute_depth_loss(pred, gt, mask, tau, lam, gamma):
    # Computes depth loss using uncertainty threshold tau, weight lambda, and uncertainty weight gamma [S1]
    # Exact formula not provided in sources [S1]
    return sum((p - g)**2 for i, (p, g) in enumerate(zip(pred, gt)) if mask[i]) * lam

def compute_gradients(loss, params):
    # Standard backpropagation to compute gradients [G]
    return grad_params
```

## Subtopics

### DS-NeRF Depth Loss Integration
Integrates the depth loss implementation from the official DS-NeRF code base into the training pipeline [S2]. This variant requires re-training on specific train/test splits (e.g., LLFF) because original publication results used different splits or unreleased configurations [S2]. It is chosen when leveraging the specific depth consistency formulation proposed in DS-NeRF [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources, though training runs for $500,000$ steps [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Requires ground truth depth maps for the depth loss term [S1].
*   **When to use:** When depth information is available and can improve reconstruction, especially in scenarios with sparse views or noisy poses [S1, S2].
*   **When not to use:** When depth data is unavailable or unreliable [S1].

## Background
This configuration originates from the DäRF (Depth-guided NeRF) method, which integrates depth priors into NeRF training [S1]. It builds upon the original NeRF architecture [S1]. The configuration has been adopted and adapted by subsequent works such as SPARF, which integrates DS-NeRF's depth loss [S2].

## Sources
[S1] Depth-Guided NeRF Training via Earth Mover’s Distance, https://link.springer.com/chapter/10.1007/978-3-031-73039-9_1, fetched 2026-10-27
[S2] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
