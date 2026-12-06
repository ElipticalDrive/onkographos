# 3D Gaussian Splatting Training Loop

Also called: Render-Compare-Correct Loop

## Overview
The 3D Gaussian Splatting (3DGS) training loop is an iterative optimization process that minimizes the photometric difference between rendered images and ground-truth photographs by adjusting the parameters of a set of 3D Gaussians [S2, unofficial]. It differs from non-differentiable methods by using gradient descent to simultaneously update millions of parameters based on the differentiable rasterizer's output, rather than relying on blind search or Monte Carlo sampling [S2, unofficial].

## How it works
**Inputs:** A set of training images with known camera poses (typically recovered via Structure-from-Motion), and an initial set of 3D Gaussians [S2, unofficial].
**Outputs:** Optimized Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients) and potentially modified topology (densified/pruned Gaussians) [S1][S2, unofficial].

**Data Structures:**
*   **Gaussian Set:** A collection of primitives. Each Gaussian $i$ is defined by:
    *   Center position $\mathbf{p}_i \in \mathbb{R}^3$ [G]
    *   Covariance matrix $\mathbf{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (parameterized as rotation $\mathbf{R}_i$ and scale $\mathbf{s}_i$) [G]
    *   Opacity $\alpha_i \in [0, 1]$ [G]
    *   Spherical Harmonics (SH) coefficients $\mathbf{c}_{i, l}$ for color/density appearance at degree $l$ [G]
*   **Camera Pose:** Extrinsics $\mathbf{T}_{cam} \in SE(3)$ and intrinsics $\mathbf{K}$ for each training view [S2, unofficial].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Adam Hyperparameters:** $\beta_1 = 0.9$, $\beta_2 = 0.99$ [S1].
*   **Iteration Budget:** Typically 30,000 iterations [S2, unofficial].
*   **Loss Weights:** $\lambda \approx 0.2$ for the D-SSIM term, resulting in a total loss of $\mathcal{L} = 0.8 \mathcal{L}_{L1} + 0.2 \mathcal{L}_{D-SSIM}$ [S2, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussian centers at vertex positions of a template model (e.g., SMPL) and import skinning weights from the template [S1].
2.  **Sampling:** Randomly select one training image and its corresponding camera pose from the dataset [S2, unofficial].
3.  **Transformation:** Transform canonical Gaussian parameters to the observation space defined by the selected camera pose [S1].
4.  **Rendering:** Render the image using the differentiable Gaussian rasterizer to produce a predicted image $\hat{I}$ [S1][S2, unofficial].
5.  **Comparison:** Compute the per-image error by comparing $\hat{I}$ against the ground-truth image $I_{gt}$ pixel-by-pixel [S2, unofficial].
6.  **Optimization:** Compute gradients of the loss with respect to all Gaussian parameters and update them using the Adam optimizer [S1][S2, unofficial].
7.  **Densification/Pruning:** Periodically, densify and prune the set of Gaussians following the heuristics proposed by 3D-GS [S1].
8.  **Repeat:** Iterate steps 2–7 for the fixed iteration budget (e.g., 30,000 times) [S2, unofficial].

**Formulas:**
The total loss $\mathcal{L}$ is a weighted combination of L1 loss and D-SSIM [S2, unofficial]:
$$ \mathcal{L} = (1 - \lambda) \mathcal{L}_{L1} + \lambda \mathcal{L}_{D-SSIM} $$
where $\lambda \approx 0.2$ [S2, unofficial].

The L1 loss is the mean absolute error between the rendered pixel color $\hat{C}$ and ground-truth color $C_{gt}$:
$$ \mathcal{L}_{L1} = \frac{1}{N} \sum_{i=1}^{N} \| \hat{C}_i - C_{gt, i} \|_1 $$

The D-SSIM term is derived from the Structural Similarity index, measuring local structure, contrast, and texture [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(gaussians, training_images, camera_poses, num_iterations=30000):
    # Initialize Adam optimizer state for each parameter tensor
    m = {p: torch.zeros_like(p) for p in gaussians.parameters()}
    v = {p: torch.zeros_like(p) for p in gaussians.parameters()}
    beta1, beta2 = 0.9, 0.99
    lr = 1.0
    t = 0
    
    for iteration in range(num_iterations):
        t += 1
        # 1. Sample a random training view
        idx = random.randint(0, len(training_images) - 1)
        image_gt = training_images[idx]
        pose = camera_poses[idx]
        
        # 2. Transform canonical Gaussians to observation space and render
        # The differentiable Gaussian rasterizer implementation is not detailed in the sources.
        rendered_image = gaussian_rasterize(gaussians, pose)
        
        # 3. Compute per-image loss
        l1_loss = torch.mean(torch.abs(rendered_image - image_gt))
        # The exact D-SSIM computation is not detailed in the sources.
        ssim_loss = 1.0 - compute_ssim(rendered_image, image_gt)
        
        # Combined loss with lambda ~ 0.2
        lambda_dssim = 0.2
        total_loss = (1.0 - lambda_dssim) * l1_loss + lambda_dssim * ssim_loss
        
        # 4. Backpropagate and update parameters with Adam
        total_loss.backward()
        for p in gaussians.parameters():
            if p.grad is None:
                continue
            m[p].mul_(beta1).add_(p.grad, alpha=1 - beta1)
            v[p].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
            bias_correction1 = 1.0 - beta1 ** t
            bias_correction2 = 1.0 - beta2 ** t
            step_size = lr * (bias_correction2 ** 0.5) / bias_correction1
            p.add_(m[p] / (v[p].sqrt() + 1e-8), alpha=-step_size)
        
        # 5. Periodic densification and pruning
        # The specific densification and pruning heuristics are not detailed in the sources.
        if iteration % 100 == 0:
            densify_and_prune(gaussians, rendered_image, image_gt, pose)
            
    return gaussians
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Uses gradient descent to purposefully correct millions of parameters simultaneously, avoiding the inefficiency of random search [S2, unofficial].
*   **Limitations:** The loss curve often shows diminishing returns, requiring a fixed iteration budget rather than a clear convergence threshold [S2, unofficial].
*   **When to use:** When reconstructing a static or animatable scene from a set of calibrated images and differentiable rendering is available [S1][S2, unofficial].

## Background
The method originates from the 3D Gaussian Splatting framework [S1]. The training loop concept is described as "Lather, Rinse, Repeat: Render, Compare, Correct" [S2, unofficial]. It relies on the differentiable Gaussian rasterizer introduced in the original 3D-GS paper [S1]. The specific initialization using SMPL and skinning weights is detailed in "Human Gaussian Splatting" [S1].

## Sources
[S1] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S2] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
