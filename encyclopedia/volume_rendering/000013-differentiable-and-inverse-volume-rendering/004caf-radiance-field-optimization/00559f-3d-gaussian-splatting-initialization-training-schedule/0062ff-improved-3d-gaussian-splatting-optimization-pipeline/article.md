# Improved 3D Gaussian Splatting Optimization Pipeline


## Overview
This method defines a structured training pipeline for 3D Gaussian Splatting that integrates multi-scale rendering, adaptive pruning, improved densification heuristics, and optimized spherical harmonics (SH) evaluation to accelerate convergence and improve reconstruction quality [S1]. It distinguishes itself from standard 3D Gaussian Splatting by explicitly decoupling the resolution schedule and densification logic from the default training timeline, utilizing a fixed 30,000-iteration budget with a resolution switch at 5,000 iterations [S1].

## How it works
**Inputs:**
- Set of training images $\{I\}$ [S1].
- Camera parameters $\{C\}$ [S1].
- Initial set of 3D Gaussians $\{G\}$ [S1].

**Outputs:**
- Optimized Gaussian model $\{G^*\}$ [S1].

**Data Structures:**
- **Gaussian Set $G$**: A list or array of Gaussian objects [S1]. Each object $G_i$ contains:
  - $\mu_i \in \mathbb{R}^3$: Position [S1].
  - $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix [S1].
  - $\alpha_i \in [0, 1]$: Opacity scalar [S1].
  - $SH_i$: Spherical Harmonics coefficients [S1].
  - $C_i$: Color derived from SH [S1].

**Parameters:**
- Total iterations: $T_{max} = 30,000$ [S1].
- Resolution switch threshold: $T_{switch} = 5,000$ [S1].
- Low resolution: $R_{low} = (540, 960)$ [S1].
- High resolution: $R_{high} = (1080, 1920)$ [S1].
- Opacity pruning threshold: $\alpha_{thresh} = 0.005$ [S1].
- Size threshold for splitting: $\tau_S$ (Not given in the sources.) [S1].
- Gradient threshold for densification: $\tau$ (Not given in the sources.) [S1].
- Loss weights: $\lambda_1$ (L1), $\lambda_2$ (SSIM), $\lambda_3$ (VGG), $\lambda_4$ (LPIPS) (Not given in the sources.) [S1].
- Optimizer: Adam [S1].
- Learning Rate Scheduler: CosineAnnealingLR [S1].
- Split scale factor: $0.8$ [S1].

**Algorithm Steps:**

1. **Initialization**: Initialize the Gaussian set $G$ with positions $\mu$, covariances $\Sigma$, colors $C$, opacity $\alpha$, and SH coefficients [S1]. Set the initial learning rate $LR_{initial}$ and configure the CosineAnnealingLR scheduler [S1].
2. **Training Loop**: Iterate $t$ from $1$ to $30,000$:
   a. **Resolution Selection**: If $t < 5,000$, set current resolution $R_t = (540, 960)$; otherwise, set $R_t = (1080, 1920)$ [S1].
   b. **Rendering**: Render the training images using the current Gaussian set $G$ and camera parameters $\{C\}$ at resolution $R_t$ [S1].
   c. **Loss Computation**: Compute the total loss $L$ as a weighted sum of four components [S1]:
      $$ L = \lambda_1 L_1 + \lambda_2 (1 - \text{SSIM}) + \lambda_3 \text{VGG} + \lambda_4 \text{LPIPS} $$
      where $L_1$ is the L1 loss, SSIM is the Structural Similarity Index, VGG is the perceptual loss, and LPIPS is the Learned Perceptual Image Patch Similarity [S1].
   d. **Gradient Computation**: Compute gradients $\nabla L$ with respect to all Gaussian parameters (positions, covariances, colors, opacity, SH coefficients) [S1].
   e. **Parameter Update**: Update the Gaussian parameters using the Adam optimizer and the current learning rate $LR_t$ provided by the CosineAnnealingLR schedule [S1].
   f. **Adaptive Pruning**: For each Gaussian $G_i$ in $G$: If $\alpha_i < 0.005$ or the size of $\Sigma_i$ exceeds $\tau_S$, remove $G_i$ from $G$ [S1].
   g. **Improved Densification**: For each Gaussian $G_i$ in $G$: If the gradient magnitude $\|\nabla L(G_i)\| > \tau$: If the size of $\Sigma_i$ exceeds $\tau_S$, split $G_i$ into a new Gaussian $G_{new}$ with covariance $\Sigma_{new} = 0.8 \times \Sigma_i$; otherwise, clone $G_i$ to create $G_{new}$ at position $\mu_i + \text{noise}(\sigma)$ [S1]. Add $G_{new}$ to $G$ [S1].
   h. **Optimized Spherical Harmonics**: Compute the RGB color for each Gaussian $G_i$ by evaluating the SH-to-RGB conversion outside the rasterizer loop [S1].
3. **Return**: Output the optimized Gaussian set $G^*$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def improved_3d_gaussian_splatting_optimization(training_images, camera_params, initial_gaussians):
    G = initial_gaussians
    LR_initial = 0.0  # Not given in the sources.
    lambda_1 = 0.0    # Not given in the sources.
    lambda_2 = 0.0    # Not given in the sources.
    lambda_3 = 0.0    # Not given in the sources.
    lambda_4 = 0.0    # Not given in the sources.
    tau = 0.0         # Not given in the sources.
    tau_S = 0.0       # Not given in the sources.
    sigma = 1e-4      # Not given in the sources.
    
    # CosineAnnealingLR scheduler implementation [G]
    def cosine_annealing_lr(step, T_max, eta_min=0):
        return eta_min + (LR_initial - eta_min) * 0.5 * (1 + math.cos(math.pi * step / T_max))
    
    # Standard differentiable rasterizer [G]
    def render(gaussians, cameras, resolution):
        return torch.zeros(3, resolution[0], resolution[1])  # Placeholder for rasterization logic [G]
    
    # Standard loss functions [G]
    def compute_l1_loss(rendered, target):
        return torch.mean(torch.abs(rendered - target))
    def compute_ssim_loss(rendered, target):
        return 1 - torch_structured_ssim(rendered, target)
    def compute_vgg_loss(rendered, target):
        return torch.mean(torch.abs(vgg_features(rendered) - vgg_features(target)))
    def compute_lpips_loss(rendered, target):
        return torch.mean(torch.abs(lpips_features(rendered) - lpips_features(target)))
    
    # Standard gradient computation [G]
    def compute_gradients(loss, params):
        return torch.autograd.grad(loss, params, retain_graph=True)
    
    # Standard SH to RGB conversion [G]
    def sh_to_rgb(sh_coeffs, view_dir):
        return torch.zeros(3)  # Placeholder for SH evaluation [G]
    
    # Standard size metric for covariance [G]
    def size(cov_matrix):
        return torch.det(cov_matrix)
    
    # Standard norm [G]
    def norm(vec):
        return torch.linalg.norm(vec)
    
    # Standard random noise [G]
    def random_normal(sigma):
        return torch.randn_like(sigma) * sigma

    for t in range(1, 30001):
        if t < 5000:
            R_t = (540, 960)
        else:
            R_t = (1080, 1920)
            
        rendered_images = render(G, camera_params, R_t)
        
        loss_l1 = compute_l1_loss(rendered_images, training_images)
        loss_ssim = compute_ssim_loss(rendered_images, training_images)
        loss_vgg = compute_vgg_loss(rendered_images, training_images)
        loss_lpips = compute_lpips_loss(rendered_images, training_images)
        
        L = lambda_1 * loss_l1 + lambda_2 * (1 - loss_ssim) + lambda_3 * loss_vgg + lambda_4 * loss_lpips
        
        gradients = compute_gradients(L, G)
        
        current_lr = cosine_annealing_lr(t, 30000)
        # Adam update step [G]
        for param in G:
            param.data -= current_lr * gradients[param]
            
        gaussians_to_remove = []
        for G_i in G:
            if G_i.alpha < 0.005 or size(G_i.Sigma) > tau_S:
                gaussians_to_remove.append(G_i)
        for G_i in gaussians_to_remove:
            G.remove(G_i)
            
        new_gaussians = []
        for G_i in G:
            if norm(gradients[G_i]) > tau:
                if size(G_i.Sigma) > tau_S:
                    Sigma_new = 0.8 * G_i.Sigma
                    G_new = Gaussian(mu=G_i.mu, Sigma=Sigma_new, alpha=G_i.alpha, SH=G_i.SH)
                else:
                    noise = random_normal(sigma)
                    G_new = Gaussian(mu=G_i.mu + noise, Sigma=G_i.Sigma, alpha=G_i.alpha, SH=G_i.SH)
                new_gaussians.append(G_new)
        G.extend(new_gaussians)
        
        for G_i in G:
            G_i.color = sh_to_rgb(G_i.SH, camera_params.view_direction)
            
    return G
```

**Edge Cases and Pitfalls:**
- **Precision**: The sources do not specify floating-point precision requirements. Standard practice suggests using FP32 for training and FP16 for rendering if supported by hardware [G].
- **Boundaries**: The resolution switch is hard-coded at 5,000 iterations. Deviating from this may break the intended multi-scale training dynamics [S1].
- **Degenerate Input**: If initial Gaussians have zero opacity or invalid covariance matrices, the pruning step may remove them immediately. Initialization should ensure valid starting parameters [G].

## Subtopics

### [Accelerated Position Learning Rate Schedule](22995-accelerated-position-learning-rate-schedule.md)
Reduces training iterations to 3,000 (23x speedup) by decoupling the position LR schedule from the 30k timeline, focusing on temporal alignment of the optimizer's decay curve.

## Operating characteristics
- **Time Complexity**: The method runs for a fixed 30,000 iterations [S1]. The method uses a resolution of 540x960 for the first 5,000 iterations [S1].
- **Memory Complexity**: Memory usage scales with the number of Gaussians, which is managed by adaptive pruning and densification [S1].
- **Measured Performance**: The method is designed to boost reconstruction quality and real-time rendering performance [S1]. Specific quantitative metrics (e.g., PSNR, SSIM values) are not provided in the sources [S1].
- **Strengths**: Integrates multiple optimization strategies (multi-scale rendering, adaptive pruning, improved densification, optimized SH) to improve both quality and performance [S1].
- **Limitations**: The specific values for loss weights ($\lambda_1, \dots, \lambda_4$) and thresholds ($\tau, \tau_S$) are not given, requiring empirical tuning [S1].

## Background
The method was proposed by Vuong Pham et al. in 2025 in the paper "Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction" [S1]. It builds on the standard 3D Gaussian Splatting framework by introducing specific optimizations to the training pipeline [S1].

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
