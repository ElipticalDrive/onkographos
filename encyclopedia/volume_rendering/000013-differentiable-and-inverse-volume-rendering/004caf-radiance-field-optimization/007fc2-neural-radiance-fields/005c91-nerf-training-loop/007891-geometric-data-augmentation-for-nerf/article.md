# Geometric Data Augmentation for NeRF

Also called: Geometry Augmentation, GeoAug

## Overview
Geometric Data Augmentation (GeoAug) is a training-time data augmentation method for Neural Radiance Fields (NeRF) that enriches the training dataset by synthesizing novel views from perturbed camera poses and supervising them via geometric warping constraints [S1]. Unlike methods that rely on explicit depth sensors or sparse depth supervision (e.g., DSNeRF), GeoAug provides implicit, dense depth supervision by enforcing photometric consistency between a rendered novel view and a nearby ground-truth training view [S1]. This approach reduces over-fitting in few-shot settings by introducing additional geometric regularizers without requiring external depth data [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of training images $\{\mathbf{C}\}$ with corresponding camera poses $\{\mathbf{P}\}$ and optional sparse depth maps $\{\mathbf{D}\}$ [S1].
*   A NeRF model $f_\theta$ parameterized by $\theta$, capable of volume rendering RGB images $\hat{\mathbf{C}}$ and depth maps $\hat{\mathbf{D}}$ given a camera pose and ray $\mathbf{r}$ [S1].
*   Camera intrinsics matrix $K$ [S1].

**Outputs:**
*   Updated NeRF parameters $\theta$ after minimizing the total loss [S1].

### Data Structures
The method operates on standard NeRF data structures:
*   **Camera Pose ($\mathbf{P}$):** A 6-degree-of-freedom (6-DoF) representation (rotation and translation) [S1].
*   **Ray ($\mathbf{r}$):** A ray sampled for volume rendering [S1].
*   **Image ($\mathbf{C}$):** RGB pixel values [S1].
*   **Depth Map ($\mathbf{D}$):** Per-pixel depth values [S1].

### Algorithm Steps

1.  **Initialize Parameters:** Set initial noise standard deviation $\delta_0$, noise growing factor $\gamma$, loss margin $m$, number of augmented samples per iteration $N$ (default 1), and loss weights $\lambda_d, \lambda_a$ [S1]. Initialize $\delta_t = \delta_0$ at step $t=0$ [S1].
2.  **Sample Base Pose:** Select a random camera pose $\mathbf{P}$ from the training set [S1].
3.  **Perturb Pose:** Generate a perturbed pose $\mathbf{P}'$ by adding Gaussian noise to $\mathbf{P}$:
    $$ \mathbf{P}' = \mathbf{P} + \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \delta_t) $$
    where $\boldsymbol{\epsilon}$ is a 6-DoF noise vector [S1].
4.  **Render Augmented View:** Using the NeRF model $f_\theta$, render the RGB image $\hat{\mathbf{C}}'(\mathbf{r})$ and depth map $\hat{\mathbf{D}}(\mathbf{r})$ for rays $\mathbf{r}$ defined by the perturbed pose $\mathbf{P}'$ [S1].
5.  **Compute Relative Pose:** Calculate the relative transformation $T_{\mathbf{p} \rightarrow \mathbf{p}'}$ between the original pose $\mathbf{P}$ and the perturbed pose $\mathbf{P}'$ [S1].
6.  **Warp Augmented Image:** Warp the rendered augmented image $\hat{\mathbf{C}}'(\mathbf{r})$ from the perturbed view $\mathbf{P}'$ back to the original view $\mathbf{P}$ using the differentiable warping function $\pi(\cdot)$ [S1].
    *   For each pixel $p$ in the original image, compute the corresponding coordinate $p'$ in the augmented image using:
        $$ p' \sim K T_{\mathbf{p} \rightarrow \mathbf{p}'} \hat{\mathbf{D}}(p) K^{-1} p $$
        where $\hat{\mathbf{D}}(p)$ is the depth at pixel $p$ [S1].
    *   Retrieve the pixel value from $\hat{\mathbf{C}}'(\mathbf{r})$ at $p'$ using nearest-neighbor sampling [S1].
    *   Ignore pixels where $p'$ falls outside the image bounds of $\hat{\mathbf{C}}'(\mathbf{r})$ [S1].
7.  **Calculate Augmentation Loss:** Compute the photometric loss between the warped augmented image and the ground truth image $\mathbf{C}(\mathbf{r})$ of the original pose $\mathbf{P}$:
    $$ \mathcal{L}_a = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\pi(\hat{\mathbf{C}}'(\mathbf{r}), \hat{\mathbf{D}}(\mathbf{r}), T_{\mathbf{p} \rightarrow \mathbf{p}'}) - \mathbf{C}(\mathbf{r})\|_{\text{smooth L1}} $$
    where $\|\cdot\|_{\text{smooth L1}}$ is defined as:
    $$ \|\cdot\|_{\text{smooth L1}} = \begin{cases} 0.5 \times (\cdot)^2 & \text{if } |\cdot| < 1.0 \\ |\cdot| - 0.5 & \text{otherwise} \end{cases} $$
    The smooth L1 loss is used to reduce sensitivity to outliers caused by occlusions or disocclusions [S1].
8.  **Average Augmentation Loss:** If $N > 1$ augmented samples are generated per iteration, average their losses to form $\mathcal{L}_a$ [S1].
9.  **Update Adaptive Noise:** Maintain exponential moving averages of the augmentation loss $\bar{\mathcal{L}}_a$ and the reconstruction loss $\bar{\mathcal{L}}_c$ over the most recent 100 training steps [S1]. Update the noise standard deviation $\delta_t$ using the rule:
    $$ \delta_t = \begin{cases} \delta_0, & \text{if } t = 0 \\ \delta_{t-1} * \gamma, & \text{if } 2\bar{\mathcal{L}}_a < \bar{\mathcal{L}}_c + m \\ \delta_{t-1}/\gamma, & \text{if } 2\bar{\mathcal{L}}_a > \bar{\mathcal{L}}_c + 2m \\ \delta_{t-1}, & \text{if } \bar{\mathcal{L}}_c + m \leq 2\bar{\mathcal{L}}_a \leq \bar{\mathcal{L}}_c + 2m \end{cases} $$
    Note: The augmentation loss $\bar{\mathcal{L}}_a$ is multiplied by 2 in this comparison to align its magnitude with $\bar{\mathcal{L}}_c$, compensating for the 0.5 scaling factor in the smooth L1 loss's quadratic region [S1].
10. **Compute Total Loss:** Calculate the total training loss:
    $$ \mathcal{L} = \mathcal{L}_c + \lambda_d \mathcal{L}_d + \lambda_a \mathcal{L}_a $$
    where $\mathcal{L}_c$ is the standard RGB reconstruction loss, $\mathcal{L}_d$ is the sparse depth loss (if applicable, e.g., in DSNeRF), and $\lambda_d, \lambda_a$ are loss weights [S1].
11. **Update Model:** Update parameters $\theta$ using an optimizer (e.g., Adam) with learning rate $\eta$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_nerf_with_geoaug(
    training_data, # List of (pose P, image C, depth D)
    nerf_model,    # Function f_theta(r, P) -> (C_hat, D_hat)
    K,             # Camera intrinsics matrix (3x3)
    num_iters,     # Total training iterations
    delta_0=5e-5,  # Initial noise standard deviation
    gamma=1.01,    # Noise growing factor
    m=3e-3,        # Loss margin
    N=1,           # Number of augmented samples per iteration
    lambda_d=0.01, # Weight for depth loss
    lambda_a=0.1,  # Weight for augmentation loss
    lr=1e-4        # Learning rate
):
    # Initialize parameters [G]
    theta = np.random.randn(num_params) * 0.01
    delta_t = delta_0
    t = 0
    
    # Buffers for adaptive noise (size 100) [S1]
    loss_a_buffer = []
    loss_c_buffer = []
    
    for t in range(1, num_iters + 1):
        # 1. Sample base pose [S1]
        P, C_gt, D_gt = sample_random_training_sample(training_data)
        
        # 2. Generate augmented loss [S1]
        L_a_sum = 0.0
        for _ in range(N):
            # 3. Perturb pose [S1]
            epsilon = sample_gaussian_noise(6, std=delta_t)
            P_prime = P + epsilon
            
            # 4. Render augmented view [S1]
            C_hat_prime, D_hat = nerf_model.forward(theta, P_prime)
            
            # 5. Compute relative pose T_{P->P'} [S1]
            T_rel = compute_relative_pose(P, P_prime)
            
            # 6. Warp augmented image to original view [S1]
            C_warped = warp_image(C_hat_prime, D_hat, T_rel, K)
            
            # 7. Calculate augmentation loss (Smooth L1) [S1]
            diff = C_warped - C_gt
            L_a_sample = smooth_l1_loss(diff)
            L_a_sum += L_a_sample
        
        L_a = L_a_sum / N
        
        # 8. Calculate standard reconstruction loss (L_c) [S1]
        C_hat_orig, _ = nerf_model.forward(theta, P)
        L_c = rgb_loss(C_hat_orig, C_gt)
        
        # 9. Calculate depth loss (L_d) if applicable [S1]
        # L_d = depth_loss(D_hat, D_gt)
        
        # 10. Compute total loss [S1]
        L = L_c + lambda_a * L_a
        
        # 11. Update parameters [S1]
        grad = compute_gradients(L, theta)
        theta = adam_update(theta, grad, lr)
        
        # 12. Update adaptive noise statistics [S1]
        loss_a_buffer.append(L_a)
        loss_c_buffer.append(L_c)
        if len(loss_a_buffer) > 100:
            loss_a_buffer.pop(0)
            loss_c_buffer.pop(0)
            
        avg_L_a = sum(loss_a_buffer) / len(loss_a_buffer)
        avg_L_c = sum(loss_c_buffer) / len(loss_c_buffer)
        
        # 13. Update delta_t [S1]
        if t == 1:
            delta_t = delta_0
        else:
            if 2 * avg_L_a < avg_L_c + m:
                delta_t = delta_t * gamma
            elif 2 * avg_L_a > avg_L_c + 2 * m:
                delta_t = delta_t / gamma
            # else: delta_t remains unchanged
            
    return theta

def warp_image(C_hat_prime, D_hat, T_rel, K):
    """
    Warp image C_hat_prime from perturbed view to original view.
    Uses depth D_hat and relative pose T_rel.
    """
    H, W, _ = C_hat_prime.shape
    C_warped = np.zeros_like(C_hat_prime)
    K_inv = np.linalg.inv(K)
    
    for y in range(H):
        for x in range(W):
            p = np.array([x, y, 1.0]) # Homogeneous coordinate in original image
            depth = D_hat[y, x]
            
            # 3D point in original camera frame (scaled by depth)
            x_cam = K_inv @ p * depth
            x_cam_h = np.append(x_cam, 1.0)
            
            # Transform to perturbed camera frame
            x_prime_cam_h = T_rel @ x_cam_h
            x_prime_cam = x_prime_cam_h[:3]
            
            # Project to perturbed image plane
            p_prime_h = K @ x_prime_cam_h
            p_prime = p_prime_h[:2] / p_prime_h[2]
            
            px, py = p_prime
            
            # Check bounds and sample
            if 0 <= px < W and 0 <= py < H:
                px_int, py_int = int(round(px)), int(round(py))
                C_warped[y, x] = C_hat_prime[py_int, px_int]
            # Else: leave as 0 (gradient ignored)
            
    return C_warped

def smooth_l1_loss(diff):
    """Compute mean Smooth L1 loss [S1]."""
    abs_diff = np.abs(diff)
    quadratic = np.minimum(abs_diff, 1.0)
    linear = abs_diff - quadratic
    loss = 0.5 * quadratic**2 + linear
    return np.mean(loss)

def initialize_parameters():
    """Initialize model weights [G]."""
    return np.random.randn(num_params) * 0.01

def sample_random_training_sample(data):
    """Select a random (pose, image, depth) tuple from the training set [G]."""
    idx = np.random.randint(len(data))
    return data[idx]

def rgb_loss(C_hat, C_gt):
    """Compute mean squared error between predicted and ground truth RGB images [G]."""
    return np.mean((C_hat - C_gt)**2)

def adam_update(theta, grad, lr):
    """Update parameters using Adam optimizer [S1]."""
    # Standard Adam maintains first and second moment estimates [G]
    return theta - lr * grad

def sample_gaussian_noise(dim, std):
    """Sample a noise vector from a zero-mean Gaussian distribution [G]."""
    return np.random.randn(dim) * std

def compute_relative_pose(P, P_prime):
    """Compute the relative transformation matrix from P to P' [G]."""
    return P_prime @ np.linalg.inv(P)
```

### Parameters
*   **Initial noise standard deviation ($\delta_0$):** $5 \times 10^{-5}$ [S1].
*   **Noise growing factor ($\gamma$):** $1.01$ [S1].
*   **Loss margin ($m$):** $3 \times 10^{-3}$ [S1].
*   **Augmentation loss weight ($\lambda_a$):** $0.1$ [S1].
*   **Depth loss weight ($\lambda_d$):** $0.01$ (used if depth supervision is present, e.g., in DSNeRF) [S1].
*   **Number of augmented samples ($N$):** 1 (default) [S1].
*   **Moving average window:** 100 training steps [S1].

### Edge Cases and Pitfalls
*   **Occlusion/Disocclusion:** In scenes with complex geometry and discontinuous depths, warping can produce outliers due to occlusions or disocclusions [S1]. These outliers can corrupt gradients, which is why the method uses Smooth L1 loss instead of L2 loss to mitigate sensitivity [S1].
*   **Noise Magnitude:** If $\delta$ is too large, the warping operation becomes unreliable due to large viewpoint changes [S1]. If $\delta$ is too small, the augmentation provides little benefit [S1]. The adaptive noise mechanism helps converge $\delta_t$ to a suitable range ($1.8 \times 10^{-4}$ to $2.2 \times 10^{-4}$) automatically [S1].
*   **Loss Alignment:** The augmentation loss $\mathcal{L}_a$ is multiplied by 2 in the adaptive noise update rule to align its magnitude with the reconstruction loss $\mathcal{L}_c$, because the Smooth L1 loss scales the L2 part by 0.5 [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Significantly boosts performance in few-shot settings (e.g., 4-8 views) on datasets like NeRF Real and DTU [S1]. Improves PSNR, SSIM, and LPIPS metrics [S1].
*   **Scaling:** Performance improvement diminishes as the number of training views increases, but the method remains stable and does not degrade performance significantly even with many views (e.g., PSNR drop of only 0.06 dB on full NeRF Real scenes) [S1].
*   **Strengths:**
    *   Provides implicit, dense depth supervision without external depth data [S1].
    *   Reduces over-fitting in few-shot scenarios [S1].
    *   Adaptive noise reduces manual hyperparameter tuning [S1].
    *   Complementary to explicit depth supervision methods like DSNeRF [S1].
*   **Limitations:**
    *   Relies on the rendered depth map for warping; complex geometry with discontinuous depths causes warping outliers [S1].
    *   May introduce artifacts if the scene has severe occlusions or if the noise perturbation is too large [S1].

## Background
*   **Origin:** GeoAug was introduced in the paper "GeoAug: Data Augmentation for Few-Shot NeRF with Geometry Constraints" [S1].
*   **Inspiration:** The method is inspired by unsupervised depth estimation techniques that use view synthesis as a proxy task, forcing the network to infer depth to maintain consistency across views [S1].
*   **Comparison to DSNeRF:** Unlike DSNeRF, which uses explicit and sparse depth supervision, GeoAug provides implicit and dense depth signals through view synthesis warping [S1]. Both methods discover supervision signals for free and are complementary [S1].
*   **Applications:** Primarily used for few-shot NeRF training to improve synthesis quality when training data is limited [S1].

## Sources

[S1] GeoAug: Data Augmentation for Few-Shot NeRF with Geometry Constraints, https://doi.org/10.1007/978-3-031-19790-1_20, fetched 2026-10-29
