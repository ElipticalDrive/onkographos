# Depth-Guided NeRF Training Configuration

Also called: Depth-Guided NeRF, DäRF Training Configuration

## Overview
This configuration defines the training protocol for Neural Radiance Fields (NeRF) augmented with depth supervision, specifically as detailed in the DäRF (Depth-guided NeRF) methodology [S1]. It addresses the problem of sparse-view or noisy pose reconstruction by integrating explicit depth priors into the optimization loop to regularize the density field and improve geometric consistency [S1]. It differs from standard NeRF training by introducing a depth loss term weighted by $\lambda$ and an uncertainty weight $\gamma$, alongside specific architectural modifications (dropout) and a distinct learning rate schedule for depth-scale parameters [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground truth RGB images, camera poses, and ground truth depth maps (where available).
*   **Outputs:** Optimized MLP weights for density $\sigma$ and color $\mathbf{c}$, and a learned depth scale parameter.

**Data Structures:**
*   **MLP Architecture:** Builds on the canonical dual-branch NeRF MLP [13550-model-architecture-and-encoding.md].
    *   **Modification:** Dropout layers with probability $p=0.1$ are inserted after each of the first eight fully connected ReLU-activated layers that encode the positional encoding [S1].
*   **Depth Scale:** A scalar parameter representing the depth scale, optimized separately [S1].

**Parameters:**
*   **Depth Loss Weight ($\lambda$):** $0.007$ for all scenes, except scene 710 where it is $0.02$ [S1].
*   **Uncertainty Weight ($\gamma$):** $1$ [S1].
*   **Optimizer:** Adam [S1].
*   **Initial Learning Rate:** $5 \times 10^{-4}$ for MLP weights [S1].
*   **Depth Scale Learning Rate:** $1 \times 10^{-7}$ [S1].
*   **Weight Decay:** $1 \times 10^{-6}$ [S1].
*   **Total Training Steps:** $500,000$ [S1].
*   **Learning Rate Schedule:** Reduce MLP learning rate to $5 \times 10^{-5}$ after $80\%$ of total steps [S1].
*   **Depth Threshold ($\tau$):** Used to evaluate depth uncertainty. Calculated as $\tau = (\text{max\_depth} - \text{min\_depth}) \cdot 0.0001$ [S1].
    *   For ScanNet: $\text{max\_depth} = 10$, $\text{min\_depth} = 0.001$ [S1].

**Numbered Steps:**
1.  **Initialize:** Initialize the NeRF MLP weights and the depth scale parameter. Set Adam optimizer with specified learning rates and weight decay [S1].
2.  **Sample Rays:** Sample rays through the scene and query the MLP at discrete points to obtain density $\sigma$ and color $\mathbf{c}$ [13550-model-architecture-and-encoding.md].
3.  **Volume Render:** Compute rendered color and depth via volumetric rendering along each ray [13550-model-architecture-and-encoding.md].
4.  **Compute Photometric Loss:** Calculate the Mean Squared Error (MSE) between the rendered color and the ground truth RGB image [18457, 18459, 18217, 18221].
5.  **Compute Depth Loss:** Calculate the depth loss between the rendered depth and the ground truth depth. The sources cite the use of depth loss from DS-NeRF [S2], but the specific formula for the training loss term is not explicitly provided in the text, only evaluation metrics are given [S1, S2]. The depth loss is weighted by $\lambda$ [S1].
6.  **Compute Uncertainty:** Evaluate the uncertainty of the depth map using the threshold $\tau$ [S1]. The uncertainty weight $\gamma$ scales this term [S1].
7.  **Aggregate Loss:** Combine the photometric loss, depth loss, and uncertainty term to form the total loss [S1].
8.  **Optimize:** Update MLP weights and depth scale using Adam. Apply weight decay [S1].
9.  **Schedule:** After $80\%$ of the $500,000$ steps, reduce the MLP learning rate to $5 \times 10^{-5}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Configuration
total_steps = 500000
lr_mlp_init = 5e-4
lr_mlp_final = 5e-5
lr_depth_scale = 1e-7
weight_decay = 1e-6
dropout_prob = 0.1
lambda_depth = 0.007 # 0.02 for scene 710
gamma_uncertainty = 1.0
max_depth = 10.0
min_depth = 0.001
tau = (max_depth - min_depth) * 0.0001

# Initialization
mlp = initialize_nerf_mlp()
apply_dropout(mlp, layers=8, prob=dropout_prob) # After first 8 FC ReLU layers
depth_scale = initialize_parameter()
optimizer = Adam([mlp.parameters(), depth_scale], lr=lr_mlp_init, weight_decay=weight_decay)

# Training Loop
for step in range(total_steps):
    # 1. Ray Sampling and Rendering
    rays = sample_rays()
    sigma, color = mlp.query(rays)
    rendered_color, rendered_depth = volume_render(sigma, color)
    
    # 2. Loss Computation
    # Photometric Loss (MSE)
    photometric_loss = mse(rendered_color, ground_truth_rgb)
    
    # Depth Loss (Weighted by lambda)
    # Note: Specific depth loss formula not provided in sources, 
    # assumed to be integrated from DS-NeRF [S2]
    depth_loss = compute_depth_loss(rendered_depth, ground_truth_depth)
    depth_loss = lambda_depth * depth_loss
    
    # Uncertainty Term (Weighted by gamma)
    # Uncertainty evaluation uses threshold tau [S1]
    uncertainty = evaluate_depth_uncertainty(rendered_depth, tau)
    uncertainty_term = gamma_uncertainty * uncertainty
    
    # Total Loss
    total_loss = photometric_loss + depth_loss + uncertainty_term
    
    # 3. Optimization
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    # 4. Learning Rate Schedule
    if step == int(total_steps * 0.8):
        set_learning_rate(optimizer, 'mlp', lr_mlp_final)
        # Depth scale LR remains at lr_depth_scale
```

**Edge Cases and Pitfalls:**
*   **Scene 710:** Requires a higher depth loss weight ($\lambda = 0.02$) compared to other scenes ($\lambda = 0.007$) [S1].
*   **Depth Threshold:** The threshold $\tau$ is scene-dependent (based on max/min depth) [S1].
*   **Reproducibility:** Reproducing DS-NeRF results on DTU is difficult due to missing configuration files in the official codebase; authors suspect architectural tricks (e.g., reduced positional encoding frequency) were used [S2].

## Subtopics

### DS-NeRF Depth Loss Integration
Integrates the depth loss implementation from the official DS-NeRF codebase into the training pipeline [S2]. Due to missing configuration files for DTU in the official release, results for DTU are taken from the publication, while LLFF results are re-trained on specific train/test splits using released configuration files, as the original publication used a different split [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Evaluated on ScanNet and LLFF datasets [S1, S2].
*   **Strengths:** Improves geometric consistency in sparse-view settings by leveraging depth priors [S1].
*   **Limitations:** Reproducing published results (e.g., DTU) can be challenging due to undocumented architectural modifications or missing configs [S2].
*   **When to use:** When depth information is available and geometric accuracy is prioritized over pure photometric fidelity [S1].
*   **When not to use:** When depth maps are unavailable or unreliable [S1].

## Background
The Depth-Guided NeRF training configuration originates from the DäRF (Depth-guided NeRF) paper [S1]. It builds upon the original NeRF architecture [13550-model-architecture-and-encoding.md] and incorporates depth supervision techniques inspired by DS-NeRF [S2]. The method was developed to address challenges in novel view synthesis from sparse inputs by regularizing the density field with depth information [S1].

## Sources
[S1] Depth-Guided NeRF Training via Earth Mover’s Distance, https://link.springer.com/chapter/10.1007/978-3-031-73039-9_1, fetched 2026-10-27
[S2] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
