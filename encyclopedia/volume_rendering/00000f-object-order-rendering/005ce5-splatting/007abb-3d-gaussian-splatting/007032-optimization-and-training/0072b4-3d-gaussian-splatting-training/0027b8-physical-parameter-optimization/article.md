# Physical Parameter Optimization

Also called: 3DGS Volume Parameters, Participating Medium Parameters, Physical Gaussian Attributes, g Optimization, 物理化的高斯参数

## Overview
Physical Parameter Optimization replaces the standard spherical harmonic (SH) color and empirical opacity attributes of 3D Gaussian Splatting with a set of physical quantities representing a participating medium [S1, unofficial]. This substitution enables real-time rendering and dynamic relighting under arbitrary sun directions by solving the radiative transfer equation directly through the Gaussian primitives [S1, unofficial]. It differs from standard 3DGS training by optimizing extinction, albedo, and scattering asymmetry rather than approximating lighting with empirical color coefficients [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A dataset of images with known camera poses and sun directions, split into Stage 1 (sun-only, black background) and Stage 2 (environment lighting) [S1, unofficial].
- An initial 3D Gaussian point cloud containing position, scale, rotation, and initialized physical parameters [S1, unofficial].

**Outputs:**
- Optimized Gaussian attributes: position, scale, rotation, extinction coefficient ($\sigma_t$), scattering albedo ($\omega$), Henyey-Greenstein asymmetry factor ($g$), and multiple scattering octave weights ($w_n$) [S1, unofficial].
- (Stage 2 only) Optimized environment light network parameters [S1, unofficial].

### Data Structures
Each Gaussian primitive stores the following physical parameters alongside standard geometric attributes (position $\mathbf{x}$, scale $\mathbf{s}$, rotation $\mathbf{q}$):

1.  **Extinction Coefficient ($\sigma_t$):**
    -   **Type:** Scalar.
    -   **Meaning:** Extinction cross-section, representing the volume integral of the extinction coefficient [S1, unofficial].
    -   **Activation:** `softplus`, clamped at 5.0 [S1, unofficial].
2.  **Scattering Albedo ($\omega$):**
    -   **Type:** RGB Vector (3 floats).
    -   **Meaning:** Scattering albedo [S1, unofficial].
    -   **Activation:** `sigmoid` [S1, unofficial].
3.  **Henyey-Greenstein Asymmetry Factor ($g$):**
    -   **Type:** Scalar.
    -   **Meaning:** Anisotropy factor for the Henyey-Greenstein phase function [S1, unofficial].
    -   **Activation:** $0.8 \times \tanh(g_{raw})$, favoring forward scattering [S1, unofficial].
4.  **Multiple Scattering Octave Weights ($w_n$):**
    -   **Type:** Array of 6 learnable scalars.
    -   **Meaning:** Energy weights for the 6th-order multiple scattering octave approximation based on Frostbite/Wrenninge [S1, unofficial].
    -   **Activation:** `softplus` [S1, unofficial].

### Optimization Steps
The training process is divided into two distinct stages [S1, unofficial]:

**Stage 1: Physical Parameter Training**
1.  **Initialization:** Initialize Gaussians with standard 3DGS geometry and initial physical parameters [S1, unofficial].
2.  **Rendering:** For each training iteration, render the scene by integrating the radiative transfer equation along each ray using the physical parameters [S1, unofficial].
3.  **Loss Calculation:** Compute the total loss as a weighted sum of L1 and DSSIM:
    $$ L = 0.8 \cdot L1 + 0.2 \cdot DSSIM $$
    where the DSSIM weight $\lambda_{dssim} = 0.2$ [S1, unofficial].
4.  **Regularization:** Apply Soft Anisotropy Regularization if the log-ratio of scale dimensions exceeds `aniso_ratio_max`:
    $$ L_{aniso} = \lambda_{aniso} \cdot (\log(\text{ratio}))^2 $$
    with $\lambda_{aniso} = 0.001$ [S1, unofficial]. Hard anisotropy constraints are enforced via needle surgery [S1, unofficial].
5.  **Optimization:** Update parameters using configured learning rates [S1, unofficial].
6.  **Densification and Pruning:**
    -   **Interval:** Iterations 500 to 15,000, executed every 100 iterations [S1, unofficial].
    -   **Densification:** Uses adaptive densification with `densify_top_frac=0.005` and an absolute lower bound of $5 \times 10^{-5}$ [S1, unofficial]. Scale gradients exceeding $10^{-6}$ are incorporated into the densification criteria [S1, unofficial].
    -   **Pruning:** Removes Gaussians with mean contribution $\sum (\alpha \cdot T) < 10^{-4}$ [S1, unofficial].
    -   **Post-Densify Pruning:** Executes an extra pruning pass every 1,000 iterations during the densification phase [S1, unofficial].
    -   **Resurrection:** Every 3,000 iterations (only during the densification period), resets the lowest contribution 5% of $\sigma_t$ Gaussians to 0.1 to prevent net destruction loops [S1, unofficial].
7.  **Tonemapping:** Applies fixed ACES tonemapping by default [S1, unofficial]. If `tonemap_learnable` is enabled, optimizes 4 ACES coefficients with a learning rate of $10^{-3}$ decaying to 0.1×, plus a monotonicity penalty $\lambda_{tonemap\_mono} = 10^{-2}$ to prevent curve inversion in the [0, 8] range [S1, unofficial].

**Stage 2: Environment Light Optimization**
1.  **Freeze:** Freezes all Stage 1 geometric and physical parameters [S1, unofficial].
2.  **Train:** Optimizes a global environment light network (MLP for sun direction $T_{sun}$ and SH coefficients for sky irradiance $E_{lm}$ and visibility $V_{lm}$) using the environment learning rate [S1, unofficial].

### Parameters
-   **Learning Rates (Initial / Final):**
    -   Position: $1.6 \times 10^{-4} / 1.6 \times 10^{-6}$ [S1, unofficial].
    -   $\sigma_t$: $0.025$ [S1, unofficial].
    -   $\omega$: $0.0025$ [S1, unofficial].
    -   $g$: $0.0025$ [S1, unofficial].
    -   $w_n$: $0.0025$ [S1, unofficial].
    -   Scale: $0.005$ [S1, unofficial].
    -   Rotation: $0.001$ [S1, unofficial].
    -   Environment Light Learning Rate (Stage 2): $10^{-3}$ [S1, unofficial].
-   **Decay:** Physical parameter learning rates decay exponentially to 1/10 of their initial value over the course of training [S1, unofficial]. Position LR decays over `position_lr_max_steps` (default 30,000) [S1, unofficial].
-   **Position LR Delay Mult:** $0.01$ [S1, unofficial].
-   **Total Iterations:** 30,000 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

# Standard metrics
def l1_loss(pred, target):
    return torch.mean(torch.abs(pred - target))

def dssim_loss(pred, target):
    return 1.0 - torch.mean((2 * pred * target + 1e-8) / (pred**2 + target**2 + 1e-8))

# Activations
def softplus(x):
    return torch.log(1 + torch.exp(x))

def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

# Optimizer
class Optimizer:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data -= self.lr * p.grad
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

# LR decay: exponential to 1/10 over max_steps
def update_learning_rates(optimizer, current_iter, max_steps, initial_lr):
    optimizer.lr = initial_lr * (0.1 ** (current_iter / max_steps))

# Anisotropy penalty
def check_and_add_anisotropy_penalty(gaussians, loss, lambda_aniso=0.001, aniso_ratio_max=3.0):
    log_ratio = torch.log(gaussians.scale[:, 0] / gaussians.scale[:, 1])
    mask = torch.abs(log_ratio) > aniso_ratio_max
    if mask.any():
        loss += lambda_aniso * torch.mean(torch.square(log_ratio[mask]))
    return loss

# Densification
def densify_gaussians(gaussians, opt_pos, opt_scale, threshold=5e-5, top_frac=0.005, scale_grad_thresh=1e-6):
    pos_grad_norm = opt_pos.param_groups[0]['params'][0].grad.norm(dim=1)
    scale_grad_norm = opt_scale.param_groups[0]['params'][0].grad.norm(dim=1)
    combined_grad = torch.maximum(pos_grad_norm, scale_grad_norm)
    grad_threshold = torch.topk(combined_grad, k=int(len(combined_grad) * top_frac))[0].max()
    grad_threshold = max(grad_threshold, threshold)
    # Standard 3DGS densification logic (split/duplicate) not detailed in sources [G]

# Pruning
def prune_gaussians(gaussians, threshold=1e-4):
    contribution = torch.mean(gaussians.alpha * gaussians.transmittance)
    mask = contribution < threshold
    # Standard 3DGS pruning logic (remove Gaussians in mask) not detailed in sources [G]

# Resurrection
def resurrect_gaussians(gaussians, fraction=0.05, value=0.1):
    sigma_t_sorted, indices = torch.sort(gaussians.sigma_t)
    reset_count = int(len(sigma_t_sorted) * fraction)
    gaussians.sigma_t[indices[:reset_count]] = value

# Tonemap
def apply_aces_tonemap(image):
    a, b, c, d, e, f = 2.51, 0.03, 2.43, 0.59, 0.14, 1.0
    return torch.clamp((image * (a * image + b)) / (image * (c * image + d) + e), 0.0, 1.0)

# Physical volume renderer
def render_physical_volume(gaussians, cam, sun):
    # Ray marching integration of radiative transfer equation
    # Uses sigma_t, omega, g, w_n to compute transmittance and emitted radiance
    # Implemented as CUDA kernel in diff-gaussian-rasterization [S1, unofficial]
    pass

def train_stage1(gaussians, dataset, iterations=30000):
    opt_pos = Optimizer(gaussians.position, lr=1.6e-4)
    opt_sigma_t = Optimizer(gaussians.sigma_t, lr=0.025)
    opt_omega = Optimizer(gaussians.omega, lr=0.0025)
    opt_g = Optimizer(gaussians.g, lr=0.0025)
    opt_w = Optimizer(gaussians.w, lr=0.0025)
    opt_scale = Optimizer(gaussians.scale, lr=0.005)
    opt_rot = Optimizer(gaussians.rotation, lr=0.001)
    
    for iter in range(iterations):
        cam, sun = dataset.sample()
        rendered_image = render_physical_volume(gaussians, cam, sun)
        gt_image = dataset.get_gt(cam)
        
        l1_loss_val = l1_loss(rendered_image, gt_image)
        dssim_loss_val = dssim_loss(rendered_image, gt_image)
        loss = 0.8 * l1_loss_val + 0.2 * dssim_loss_val
        
        loss = check_and_add_anisotropy_penalty(gaussians, loss)
        
        loss.backward()
        
        opt_pos.step(); opt_pos.zero_grad()
        opt_sigma_t.step(); opt_sigma_t.zero_grad()
        opt_omega.step(); opt_omega.zero_grad()
        opt_g.step(); opt_g.zero_grad()
        opt_w.step(); opt_w.zero_grad()
        opt_scale.step(); opt_scale.zero_grad()
        opt_rot.step(); opt_rot.zero_grad()
        
        if 500 <= iter <= 15000 and iter % 100 == 0:
            densify_gaussians(gaussians, opt_pos, opt_scale)
            prune_gaussians(gaussians)
            if iter % 3000 == 0:
                resurrect_gaussians(gaussians)
            if iter % 1000 == 0:
                prune_gaussians(gaussians)
                
        update_learning_rates(opt_pos, iter, 30000, 1.6e-4)
        update_learning_rates(opt_sigma_t, iter, 30000, 0.025)
        update_learning_rates(opt_omega, iter, 30000, 0.0025)
        update_learning_rates(opt_g, iter, 30000, 0.0025)
        update_learning_rates(opt_w, iter, 30000, 0.0025)

def train_stage2(gaussians, env_network, dataset, iterations=30000):
    gaussians.position.requires_grad = False
    gaussians.scale.requires_grad = False
    gaussians.rotation.requires_grad = False
    gaussians.sigma_t.requires_grad = False
    gaussians.omega.requires_grad = False
    gaussians.g.requires_grad = False
    gaussians.w.requires_grad = False
    
    opt_env = Optimizer(env_network.parameters(), lr=1e-3)
    
    for iter in range(iterations):
        cam, sun = dataset.sample()
        rendered_image = render_physical_volume(gaussians, cam, sun)
        gt_image = dataset.get_gt(cam)
        
        loss = 0.8 * l1_loss(rendered_image, gt_image) + 0.2 * dssim_loss(rendered_image, gt_image)
        loss.backward()
        opt_env.step()
        opt_env.zero_grad()
        
        update_learning_rates(opt_env, iter, 30000, 1e-3)
```

### Edge Cases and Pitfalls
-   **Anisotropy Control:** Position LR must sync with iterations to prevent anisotropy loss of control [S1, unofficial].
-   **Resurrection Loop:** Resurrection is only active during the densification period to avoid net destruction loops [S1, unofficial].
-   **Tonemapping:** If using learnable tonemapping, ensure monotonicity penalty is applied to prevent curve inversion in [0, 8] [S1, unofficial].
-   **CUDA Compilation:** On Windows, ensure MSVC toolset version is compatible with CUDA (e.g., MSVC 14.44 for CUDA 12.8) [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Similar to standard 3DGS training, but with additional overhead for physical volume integration and multiple scattering octave calculations [S1, unofficial].
-   **Memory Complexity:** Higher than standard 3DGS due to additional physical parameters ($\sigma_t, \omega, g, w_n$) per Gaussian [S1, unofficial].
-   **Performance:** Enables real-time rendering and dynamic relighting [S1, unofficial].
-   **Strengths:** Physically plausible lighting, dynamic sun direction support, stable physical parameters [S1, unofficial].
-   **Limitations:** Complex training pipeline (two stages), sensitive to learning rate decay and densification parameters [S1, unofficial].
-   **When to Use:** When dynamic relighting and physically accurate volume rendering are required [S1, unofficial].

## Background
Physical Parameter Optimization was introduced as part of the 4DGS-Volume-Cloud project, building on the 3DGS-Volume-Cloud repository [S1, unofficial]. It aims to replace ray-marching volume clouds in game engines with 3D Gaussian Splatting for real-time rendering and dynamic relighting [S1, unofficial]. The method was developed by hsiang0117 and is documented in the 4DGS-Volume-Cloud GitHub repository [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
