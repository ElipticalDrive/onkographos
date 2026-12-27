# Hyperparameter Settings

Also called: Optimizer and Regularization Settings, Optimizer settings, Phys3DGS Hyperparameter Settings, Training Hyperparameters

## Overview
Hyperparameter Settings define the numerical configuration for the optimization process in 3D Gaussian Splatting, including learning rates, optimizer moments, and regularization weights [S1][S2, unofficial]. This method solves the problem of stable convergence and high-fidelity reconstruction by preventing gradient explosions and balancing competing loss terms [S2, unofficial]. It differs from sibling methods like [Densification Strategy](6234-densification-strategy.md) by focusing on the continuous parameter updates (position, color, scale) rather than the discrete topology changes (splitting/pruning) of the Gaussian primitives [G].

## How it works
The optimization process minimizes a composite loss function using the Adam optimizer [S1][S2, unofficial]. The core mechanism involves updating Gaussian attributes (position $\mathbf{p}$, spherical harmonics coefficients $\mathbf{c}$, scale $\mathbf{s}$, opacity $\alpha$) based on accumulated gradients [G].

**Inputs:**
*   Training images (RGB, and optionally depth or other modalities) [S1][S2, unofficial].
*   Camera poses [G].
*   Initial set of 3D Gaussians [G].

**Outputs:**
*   Optimized Gaussian attributes [G].

**Data Structures:**
*   **Optimizer State:** For each learnable parameter tensor, store the first moment estimate $\mathbf{m}$ and second moment estimate $\mathbf{v}$ [G].
*   **Learning Rate Schedule:** A mapping from parameter type to initial learning rate $\gamma_0$ and decay rules [S1][S2, unofficial].

**Parameters and Typical Values:**
*   **Optimizer:** Adam [S1][S2, unofficial].
    *   $\beta_1 = 0.9$ [S1][S2, unofficial].
    *   $\beta_2 = 0.999$ [S1][S2, unofficial].
    *   $\epsilon = 10^{-15}$ [S1][S2, unofficial].
*   **Learning Rates (LR) [S2, unofficial]:**
    *   Position: $1.6 \times 10^{-4}$
    *   Color SH: $2.5 \times 10^{-3}$
    *   Scale: $5 \times 10^{-3}$
    *   Opacity: $5 \times 10^{-2}$
    *   Base Color: $1 \times 10^{-2}$
    *   Metallic: $1 \times 10^{-2}$
    *   Roughness: $1 \times 10^{-2}$
    *   Normal Rotation: $1 \times 10^{-3}$
    *   Direct Light SH (deg=0): $2.5 \times 10^{-3}$
    *   Direct Light SH (deg>0): $1 \times 10^{-4}$
    *   Indirect Light SH (deg=0): $2.5 \times 10^{-4}$
    *   Indirect Light SH (deg>0): $1 \times 10^{-3}$
    *   Visibility SH: $0.1$
*   **Regularization Strengths (Phys3DGS) [S2, unofficial]:**
    *   $\lambda_{smooth}$ (Base Color): $0.06$
    *   $\lambda_{smooth}$ (Roughness): $0.02$
    *   $\lambda_{smooth}$ (Metallic): $0.02$
    *   $\lambda_o, \lambda_{sc}, \lambda_{sr}$: $1.0$
*   **Dynamic Scene Parameters (ToRF) [S1]:**
    *   Reflectivity initialization: $0.1$
    *   Reflectivity LR ($\gamma_r$): $0.00016$
    *   MLP LR ($\gamma_{MLP}$): Starts at $0.0008$, decays exponentially to $1.6 \times 10^{-6}$ over 60,000 iterations.
    *   Loss weights: $\alpha = 5$ (or 1 for synthetic), $\beta = 0.0008$.

**Numbered Steps:**
1.  **Initialization:** Initialize Gaussian attributes [G]. For dynamic methods, deformations $\delta \mathbf{x}_k$ are initialized from a normal distribution with $\sigma = 10^{-5}$ [S1].
2.  **Forward Pass:** Render the scene to generate synthetic images [G]. Compute the loss $\mathcal{L}$ (e.g., L1, SSIM, or combined physical losses) against ground truth [S1][S2, unofficial].
3.  **Backward Pass:** Compute gradients $\nabla \mathcal{L}$ for all learnable parameters [S1][S2, unofficial].
4.  **Update:** Apply Adam update step for each parameter group using its specific learning rate [S1][S2, unofficial].
    $$ \mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t $$
    $$ \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2 $$
    $$ \hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t} $$
    $$ \theta_{t+1} = \theta_t - \frac{\gamma}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \hat{\mathbf{m}}_t $$
5.  **Decay:** If applicable, decay MLP learning rates or other scheduled parameters [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_gaussians(params, gradients, optimizer_state, iteration):
    """
    params: dict of parameter tensors (position, color_sh, scale, opacity, etc.)
    gradients: dict of corresponding gradient tensors
    optimizer_state: dict of {'m': tensor, 'v': tensor} for each param
    iteration: current training step
    """
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-15
    
    # Define learning rates based on implementation (e.g., Phys3DGS [S2, unofficial])
    lr_map = {
        'position': 1.6e-4,
        'color_sh': 2.5e-3,
        'scale': 5e-3,
        'opacity': 5e-2,
        'base_color': 1e-2,
        'metallic': 1e-2,
        'roughness': 1e-2,
        'normal_rotation': 1e-3,
        'direct_light_sh_deg0': 2.5e-3,
        'direct_light_sh_deg_gt0': 1e-4,
        'indirect_light_sh_deg0': 2.5e-4,
        'indirect_light_sh_deg_gt0': 1e-3,
        'visibility_sh': 0.1
    }
    
    for name, param in params.items():
        grad = gradients[name]
        state = optimizer_state[name]
        
        # Update first and second moment estimates
        state['m'] = beta1 * state['m'] + (1 - beta1) * grad
        state['v'] = beta2 * state['v'] + (1 - beta2) * grad ** 2
        
        # Bias correction
        m_hat = state['m'] / (1 - beta1 ** iteration)
        v_hat = state['v'] / (1 - beta2 ** iteration)
        
        # Get learning rate
        lr = lr_map.get(name, 1e-4) # Default fallback
        
        # Update parameter (element-wise)
        param[:] = param[:] - lr * m_hat / (v_hat ** 0.5 + epsilon)
        
    return params
```

**Edge Cases and Pitfalls:**
*   **Gradient Overflow:** If a single Gaussian behaves abnormally (e.g., driven to the opposite side of the surface, large scale, or extreme opacity), it causes instability [S2, unofficial]. Erroneous Gaussians interfere with visibility, occluding global illumination [S2, unofficial]. The optimizer compensates by increasing local illumination intensity or decreasing opacity to extreme values, leading to gradient overflow in SH coefficients or opacity values [S2, unofficial].
*   **Overfitting:** Using training views for optimization focuses on known-view fitting and drops novel-view performance [S4].

## Subtopics

### [Conditional 3DGS Optimization and Rendering](11459-conditional-3dgs-optimization-and-rendering.md)
Extends 3DGS to dynamic scenes by conditioning covariance and opacity on time $t$ and view direction $d$. It differs from static 3DGS by using conditional covariance for densification and from other dynamic variants by integrating cues directly into the rasterization pipeline. Choose when representing time-varying geometry and appearance is required.

### [Blended Error Densification and Splitting](13892-blended-error-densification-and-splitting.md)
Uses an auxiliary per-pixel error metric (accumulated L1 error norms) as probability weights for splitting, rather than positional gradient magnitudes. Sets itself apart by explicitly utilizing error norms for densification decisions. Choose when gradient magnitudes are unreliable.

### [Sparse Matching Integration](14995-sparse-matching-integration.md)
Integrates precise correspondences from a sparse matching network into initialization and optimization to address under-constrained geometry in few-shot rendering. Yields precise correspondences combined with frequency regularization for fine details, unlike dense matcher-based methods. Choose for few-shot neural rendering.

### [Adaptive Gaussian Selector](16104-adaptive-gaussian-selector.md)
A learnable module in FlexGS that selects a subset of Gaussians based on attributes and an elastic ratio $e$ using a differentiable mask. Sets itself apart by allowing gradients to flow through selection via Straight-Through Estimator (STE) on Gumbel-Softmax outputs, unlike fixed heuristics. Choose when differentiable primitive selection is needed.

### [Chunk-scale Training](18156-chunk-scale-training.md)
Divides large, sparse scenes into independent spatial chunks for separate training to handle low capture density. Distinguishes itself by introducing a skybox, modifying densification for sparse gradients, and applying monocular depth regularization. Choose for large, unbounded scenes.

### [Edge-guided Splitting Strategy](18680-edge-guided-splitting-strategy.md)
Refines primitives by splitting large Gaussians in high-frequency edge regions to capture fine details lost by enlargement. Addresses detail loss particularly when used with Random Dropout Regularization (RDR). Choose when high-frequency detail preservation is critical.

### [BoundedGS Leaf Loss and Gradient Management](20147-boundedgs-leaf-loss-and-gradient-management.md)
Reduces memory overhead by organizing Gaussians into spatial groups (leaves) and using compact gradient storage. Decouples gradient accumulation to leaf boundaries and maps only necessary rows to Adam, retaining dense gradients for opacity. Choose when memory is constrained.

### [Consensus-Inheritance Extension](21245-consensus-inheritance-extension.md)
Maintains correspondence between fixed consensus statistics and newly created Gaussians during densification. Prevents breaking the fixed-consensus protocol by allowing statistics to evolve with the population. Choose when using consensus-based pruning.

### GaMeS
Simplifies mesh generation by using a pseudo-mesh of unconnected triangle faces with Gaussians positioned on them [S3]. Realizes deformation by modifying pseudo-mesh positions, propagating to the Gaussian mesh [S3]. Exhibits artifacts with significant deformations in meshes with large faces [S3]. Choose for mesh-based deformation tasks.

### View Selection for Optimization
Selects specific views (test or synthetic) for adaptation to prevent overfitting to training views [S4]. Using training views (+train) drops performance; test views or synthetic views (e.g., 50 synthetic views) maintain novel-view quality [S4]. Choose when optimizing for novel-view synthesis [S4].

### Peripheral Model Initialization
Creates an initial model from a set of views (8, 12, 16, or 32) trained for 700 iterations [S5]. Normal quality: 12 views at 8 SPP; High quality: 16 views at 16 SPP [S5]. Produces higher-quality models faster than standard 3DGS with half the Gaussians [S5]. Using only 8 images or 4 SPP misses details; >16 views delays availability with diminishing returns [S5]. Choose for rapid initialization in medical volumes [S5].

### PUP (Pruning using Uncertainty/Second-order sensitivity)
Reduces Gaussian count $N$ using a second-order sensitivity criterion based on local reconstruction-loss change [S6]. Removes Gaussians with low sensitivity $\Delta L_j \approx \frac{1}{2} \delta\theta_j^T H_j \delta\theta_j$ [S6]. Removes ~90% of Gaussians and bytes, changing PSNR from 25.01 to 25.42 dB [S6]. Primarily reduces $N$, whereas Compact3D reduces storage $b_g$ [S6]. Choose when aggressive compression is needed [S6].

## Operating characteristics
*   **Time Complexity:** Optimization time depends on the number of Gaussians $N$ and the number of training views [G]. For peripheral initialization, initial model generation takes under 300 ms, with full reconstruction completing in about a second [S5].
*   **Memory Complexity:** Memory is dominated by storing Gaussian attributes and optimizer states (first and second moments) [G]. PUP can reduce serialized bytes by ~90% [S6].
*   **Measured Performance:** On shared baselines, PUP changes PSNR from 25.01 to 25.42 dB while removing ~90% of primitives [S6]. Peripheral initialization achieves full reconstruction in ~1 second on an RTX 4090 [S5].
*   **Strengths:** Properly tuned hyperparameters (especially LR and regularization) prevent gradient overflow and ensure stable convergence [S2, unofficial].
*   **Limitations:** Poorly chosen hyperparameters (e.g., too high LR for opacity) can lead to instability [S2, unofficial]. Overfitting occurs if training views are used for optimization [S4].
*   **When to Use:** Standard 3DGS training, inverse rendering (Phys3DGS), and dynamic scene reconstruction (ToRF) [S1][S2, unofficial][S5].
*   **When Not to Use:** When computational resources are extremely limited and simplified heuristics are preferred over precise optimization [G].

## Background
Originated as a standard component of 3D Gaussian Splatting training pipelines [G]. Specific hyperparameter sets have been developed for specialized applications: Phys3DGS for inverse rendering [S2, unofficial], ToRF for dynamic scenes [S1], PUP for compression [S6], and Peripheral Initialization for rapid medical volume reconstruction [S5].

## Sources
[S1] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S2] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S4] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
[S5] Hybrid Foveated Path Tracing with Peripheral Gaussians for Immersive Anatomy, https://doi.org/10.1109/vr67842.2026.00078, fetched 2026-10-26
[S6] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
