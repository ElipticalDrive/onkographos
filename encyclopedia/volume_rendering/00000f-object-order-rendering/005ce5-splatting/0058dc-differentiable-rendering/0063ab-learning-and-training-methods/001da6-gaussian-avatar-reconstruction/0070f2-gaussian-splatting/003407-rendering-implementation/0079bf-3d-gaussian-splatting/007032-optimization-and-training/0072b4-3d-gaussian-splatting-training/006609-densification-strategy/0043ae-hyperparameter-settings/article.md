# Hyperparameter Settings

Also called: Optimizer and Regularization Settings, Optimizer settings, Phys3DGS Hyperparameter Settings, Training Hyperparameters

## Overview
Hyperparameter Settings define the numerical configuration for the optimizer, learning rates, and regularization terms used during the training of 3D Gaussian Splatting models. They solve the problem of stable convergence and high-fidelity reconstruction by balancing gradient updates against noise and instability. This method is distinct from sibling strategies like [Densification Strategy](6234-densification-strategy.md) or [Pruning and Sparsification](12354-pruning-and-sparsification.md) because it governs the continuous optimization dynamics (step size, momentum, decay) rather than the discrete structural modifications (cloning, splitting, removal) of the Gaussian primitives.

## How it works
The training process relies on a configured optimizer (typically Adam) and specific learning rates for each Gaussian attribute, supplemented by regularization losses to prevent instability.

### Inputs and Outputs
*   **Inputs:**
    *   Gaussian parameters: Position $\mathbf{p}$, Scale $\mathbf{s}$, Opacity $\alpha$, Color Spherical Harmonics (SH) coefficients $\mathbf{c}$, and potentially material parameters (Base Color, Metallic, Roughness) or deformation MLP weights.
    *   Ground truth images $I_{gt}$ and camera poses.
    *   Hyperparameters: Learning rates $\eta$, optimizer momentum $\beta$, epsilon $\epsilon$, and regularization weights $\lambda$.
*   **Outputs:**
    *   Updated Gaussian parameters after $T$ iterations.
    *   Rendered images $I_{pred}$ and loss values $L$.

### Data Structures
The parameters are stored in contiguous arrays or tensors for GPU acceleration.
*   **Position:** Float32 vector of size 3 per Gaussian.
*   **Scale:** Float32 vector of size 3 per Gaussian (often stored as log-scale or quaternion for rotation).
*   **Opacity:** Float32 scalar per Gaussian.
*   **Color SH:** Float32 array of size $K \times 3$ per Gaussian (where $K$ depends on SH degree).
*   **Optimizer State:** Mean and variance estimates for each parameter group, stored in Adam's internal buffers.

### Numbered Steps
1.  **Initialization:** Initialize Gaussian parameters (e.g., from SfM points). Initialize optimizer state (mean/variance) to zero. Set reflectivity to 0.1 [S1].
2.  **Forward Pass:** Render the scene using differentiable rasterization to produce $I_{pred}$.
3.  **Loss Computation:** Calculate the total loss $L = L_{color} + \lambda_{smooth} L_{smooth} + \dots$.
4.  **Backward Pass:** Compute gradients $\nabla_{\theta} L$ for all learnable parameters $\theta$.
5.  **Gradient Clipping/Handling:** Monitor for abnormal gradients. If a single Gaussian exhibits extreme behavior (e.g., large scale, opposite-side position), it may cause global illumination occlusion and gradient overflow [S2, unofficial].
6.  **Optimizer Step:** Update parameters using the configured optimizer (e.g., Adam) with specific learning rates for each parameter group.
7.  **Learning Rate Decay:** Apply exponential decay to specific parameters (e.g., MLP weights) over the training duration [S1].

### Formulas
**Adam Optimizer Update:**
For a parameter $\theta_t$ at step $t$:
$$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t $$
$$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$
$$ \hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} $$
$$ \theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} $$
Where $g_t$ is the gradient, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-15}$ [S1][S2, unofficial].

**Smoothness Regularization (Phys3DGS):**
Regularizers are applied to material properties. The strength $\lambda_{smooth}$ is set to 0.06 for base color, 0.02 for roughness, and 0.02 for metallic [S2, unofficial]. Other regularizers ($\lambda_o, \lambda_{sc}, \lambda_{sr}$) are set to 1.0 [S2, unofficial].

**MLP Learning Rate Decay (ToRF):**
The MLP learning rate $\gamma_{MLP}$ starts at 0.0008 and decays exponentially to $1.6 \times 10^{-6}$ over 60,000 iterations [S1].

### Parameters with Typical Values
**Optimizer:**
*   Algorithm: Adam [S1][S2, unofficial].
*   $\beta_1$: 0.9 [S1][S2, unofficial].
*   $\beta_2$: 0.999 [S1][S2, unofficial].
*   $\epsilon$: $10^{-15}$ [S1][S2, unofficial].

**Learning Rates (Phys3DGS):**
*   Position: $1.6 \times 10^{-4}$ [S2, unofficial].
*   Color SH: $2.5 \times 10^{-3}$ [S2, unofficial].
*   Scale: $5 \times 10^{-3}$ [S2, unofficial].
*   Opacity: $5 \times 10^{-2}$ [S2, unofficial].
*   Base Color: $1 \times 10^{-2}$ [S2, unofficial].
*   Metallic: $1 \times 10^{-2}$ [S2, unofficial].
*   Roughness: $1 \times 10^{-2}$ [S2, unofficial].
*   Normal Rotation: $1 \times 10^{-3}$ [S2, unofficial].
*   Direct Light SH (deg=0): $2.5 \times 10^{-3}$ [S2, unofficial].
*   Direct Light SH (deg>0): $1 \times 10^{-4}$ [S2, unofficial].
*   Indirect Light SH (deg=0): $2.5 \times 10^{-4}$ [S2, unofficial].
*   Indirect Light SH (deg>0): $1 \times 10^{-3}$ [S2, unofficial].
*   Visibility SH: 0.1 [S2, unofficial].

**Other Hyperparameters (ToRF):**
*   Reflectivity Initialization: 0.1 [S1].
*   Reflectivity Learning Rate ($\gamma_r$): 0.00016 [S1].
*   MLP Initial Learning Rate ($\gamma_{MLP}$): 0.0008 [S1].
*   MLP Final Learning Rate: $1.6 \times 10^{-6}$ [S1].
*   MLP Decay Duration: 60,000 iterations [S1].
*   Loss Weight $\alpha$: 5 (1 for synthetic scenes) [S1].
*   Loss Weight $\beta$: 0.0008 [S1].

### Edge Cases and Pitfalls
*   **Gradient Overflow:** If a single Gaussian behaves abnormally (e.g., driven to the opposite side of the surface, large scale, or extreme opacity), it interferes with visibility and global illumination. The optimizer may compensate by increasing local illumination intensity or decreasing opacity to extreme values, causing gradient overflow in SH coefficients or opacity values [S2, unofficial].
*   **Instability:** Erroneous Gaussians can occlude global illumination, leading to unstable training steps [S2, unofficial].
*   **Initialization:** MLP weights should be initialized from a normal distribution with standard deviation $10^{-5}$ to ensure stable optimization by starting deformations from small values [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def initialize_gaussians(sfm_points):
    """
    Initialize Gaussian parameters from SfM points.
    Returns dict with keys: position, scale, opacity, color_sh, etc.
    """
    # [G] Standard initialization from SfM points with random jitter
    # and uniform random scales/opacities is implied by standard 3DGS.
    # Specific initialization for deformable Gaussians (ToRF) uses
    # small random offsets initialized from N(0, 1e-5).
    gaussians = {
        'position': sfm_points[:, :3],
        'scale': np.ones((len(sfm_points), 3)),
        'opacity': np.ones(len(sfm_points)) * 0.1,
        'color_sh': np.zeros((len(sfm_points), 16, 3)), # Example SH degree 3
        'reflectivity': np.ones(len(sfm_points)) * 0.1,
        'mlp_weights': np.random.normal(0, 1e-5, size=(100, 10)) # Example MLP
    }
    return gaussians

def setup_optimizer(gaussians):
    """
    Setup Adam optimizer with specific learning rates for each parameter group.
    """
    # Learning rates from Phys3DGS [S2, unofficial] and ToRF [S1]
    lr_position = 1.6e-4
    lr_color_sh = 2.5e-3
    lr_scale = 5e-3
    lr_opacity = 5e-2
    lr_base_color = 1e-2
    lr_metallic = 1e-2
    lr_roughness = 1e-2
    lr_normal_rotation = 1e-3
    lr_direct_light_sh_0 = 2.5e-3
    lr_direct_light_sh_gt0 = 1e-4
    lr_indirect_light_sh_0 = 2.5e-4
    lr_indirect_light_sh_gt0 = 1e-3
    lr_visibility_sh = 0.1
    lr_reflectivity = 1.6e-4 # From ToRF [S1]
    lr_mlp = 8e-4 # From ToRF [S1]

    # [G] Group parameters into optimizer groups with respective LRs
    optimizer_groups = [
        {'params': gaussians['position'], 'lr': lr_position},
        {'params': gaussians['color_sh'], 'lr': lr_color_sh},
        {'params': gaussians['scale'], 'lr': lr_scale},
        {'params': gaussians['opacity'], 'lr': lr_opacity},
        {'params': gaussians['reflectivity'], 'lr': lr_reflectivity},
        {'params': gaussians['mlp_weights'], 'lr': lr_mlp}
        # Other material params would be added here with their specific LRs
    ]
    
    # [G] Standard Adam optimizer initialization
    optimizer = Adam(optimizer_groups, lr=1.0, betas=(0.9, 0.999), eps=1e-15)
    return optimizer

def train_step(gaussians, optimizer, images, cameras, iteration, total_iterations):
    """
    Perform one training step.
    """
    # 1. Forward pass
    rendered_images = render_scene(gaussians, cameras)
    
    # 2. Compute Loss
    # [G] Standard L1 + SSIM loss for color
    loss_color = compute_color_loss(rendered_images, images)
    
    # Regularization losses (Phys3DGS) [S2, unofficial]
    # lambda_smooth: 0.06 for base color, 0.02 for roughness, 0.02 for metallic
    # lambda_o, lambda_sc, lambda_sr: 1.0
    loss_smooth = compute_smoothness_loss(gaussians)
    loss_other = compute_other_regularization(gaussians)
    
    # ToRF specific weights [S1]
    alpha = 5.0 # 1 for synthetic
    beta = 0.0008
    loss = alpha * loss_color + beta * loss_smooth + loss_other
    
    # 3. Backward pass
    gradients = compute_gradients(loss, gaussians)
    
    # 4. Check for instability (Pitfall handling) [S2, unofficial]
    # If any Gaussian has extreme scale or position, handle gradient overflow
    # [G] Implementation detail: clip gradients or reset problematic Gaussians
    gradients = handle_gradient_overflow(gradients, gaussians)
    
    # 5. Update parameters
    optimizer.step(gradients)
    
    # 6. Decay learning rates (ToRF) [S1]
    current_lr_mlp = 8e-4 * (1.6e-6 / 8e-4) ** (iteration / 60000)
    # [G] Update optimizer LR for MLP group
    update_optimizer_lr(optimizer, 'mlp_weights', current_lr_mlp)
    
    return loss

class Adam:
    def __init__(self, groups, lr, betas, eps):
        self.groups = groups
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = {g['params'].id: np.zeros_like(g['params']) for g in groups}
        self.v = {g['params'].id: np.zeros_like(g['params']) for g in groups}
        self.t = 0

    def step(self, gradients):
        self.t += 1
        for group in self.groups:
            params = group['params']
            grad = gradients[params.id]
            
            # Update biased first moment estimate
            self.m[params.id] = self.beta1 * self.m[params.id] + (1 - self.beta1) * grad
            # Update biased second raw moment estimate
            self.v[params.id] = self.beta2 * self.v[params.id] + (1 - self.beta2) * (grad ** 2)
            
            # Compute bias-corrected first moment estimate
            m_hat = self.m[params.id] / (1 - self.beta1 ** self.t)
            # Compute bias-corrected second raw moment estimate
            v_hat = self.v[params.id] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            params -= group['lr'] * m_hat / (np.sqrt(v_hat) + self.eps)

    def update_lr(self, param_id, new_lr):
        for group in self.groups:
            if group['params'].id == param_id:
                group['lr'] = new_lr
```

## Subtopics

### [Conditional 3DGS Optimization and Rendering](11459-conditional-3dgs-optimization-and-rendering.md)
Conditional 3DGS Optimization and Rendering extends 3D Gaussian Splatting to handle dynamic scenes by incorporating temporal and directional dependencies into the Gaussian parameters. It solves the problem of representing time-varying geometry and appearance by conditioning the Gaussian covariance and opacity on time $t$ and view direction $d$. It differs from static 3DGS by using a conditional covariance matrix to drive densification and splitting, and from other dynamic variants by integrating these cues directly into the standard 3DGS rasterization pipeline with minimal architectural changes.

### [Blended Error Densification and Splitting](13892-blended-error-densification-and-splitting.md)
Blended Error Densification and Splitting is a strategy for growing Gaussian primitives in 3D Gaussian Splatting that uses an auxiliary per-pixel error metric to drive densification decisions, rather than relying on positional gradient magnitudes. Blended errors are a per-primitive heuristic quantity where a higher error suggests that the primitive should be split. This method is distinct from sibling strategies by explicitly utilizing accumulated L1 error norms as probability weights for splitting.

### [Sparse Matching Integration](14995-sparse-matching-integration.md)
Sparse Matching Integration addresses the under-constrained geometry problem in few-shot neural rendering by integrating precise correspondences from a sparse matching network into the 3D Gaussian Splatting initialization and optimization process. Unlike dense matcher-based methods that introduce blurriness in high-frequency areas, this approach yields precise correspondences that, when combined with frequency regularization, enable accurate reconstruction of fine details.

### [Adaptive Gaussian Selector](16104-adaptive-gaussian-selector.md)
The Adaptive Gaussian Selector is a learnable module within the FlexGS framework that adaptively selects a subset of 3D Gaussians during training based on their attributes and a desired elastic ratio $e$, using a differentiable mask to enable gradient-based optimization. It sets itself apart from non-differentiable thresholding or hard masking by allowing gradients to flow through the selection decision via the Straight-Through Estimator (STE) applied to Gumbel-Softmax outputs, unlike sibling methods that rely on fixed heuristics or non-differentiable hard thresholds.

### [Chunk-scale Training](18156-chunk-scale-training.md)
Chunk-scale Training addresses the optimization challenges of large, sparse, unbounded scenes by dividing the environment into independent spatial chunks, each trained separately to handle low capture density and non-object-centric data. It distinguishes itself from standard 3D Gaussian Splatting (3DGS) by introducing a skybox for environmental consistency, modifying densification policies to handle sparse gradients, and applying monocular depth regularization for unobserved surfaces.

### [Edge-guided Splitting Strategy](18680-edge-guided-splitting-strategy.md)
The Edge-guided Splitting Strategy (ESS) is a densification method for 3D Gaussian Splatting that refines primitives by splitting large Gaussians located in high-frequency edge regions to capture fine details. It addresses the loss of high-frequency detail caused by enlarged primitives, particularly when used alongside Random Dropout Regularization (RDR).

### [BoundedGS Leaf Loss and Gradient Management](20147-boundedgs-leaf-loss-and-gradient-management.md)
BoundedGS Leaf Loss and Gradient Management is a training optimization for 3D Gaussian Splatting that reduces memory overhead by organizing Gaussians into spatial groups (leaves) and using compact gradient storage. It decouples gradient accumulation to leaf boundaries and maps only necessary gradient rows to the Adam optimizer via a global ID system, while retaining dense gradients for opacity to support global regularization.

### [Consensus-Inheritance Extension](21245-consensus-inheritance-extension.md)
The Consensus-Inheritance Extension maintains correspondence between fixed consensus statistics and newly created Gaussian primitives during densification (splitting or cloning) in 3D Gaussian Splatting. It prevents the breaking of the fixed-consensus protocol by allowing consensus statistics to evolve with the Gaussian population while retaining contamination-resistant properties.

### GaMeS
GaMeS is a method simplifying mesh generation by utilizing initial mesh or estimating it in a single-stage training process, introducing a pseudo-mesh of unconnected triangle faces with Gaussian components positioned on these faces to ensure proper alignment [S3]. It realizes deformation by modifying pseudo-mesh positions, with these alterations automatically propagating to the Gaussian mesh, enabling real-time animation and scene editing [S3]. However, it exhibits artifacts when dealing with significant deformations in meshes with large faces, leading to inaccuracies [S3].

### View Selection for Optimization
View Selection for Optimization involves selecting specific views for the adaptation optimization to prevent overfitting to known training views and maintain novel-view performance [S4]. It avoids using training views (+train) as they focus on known-view fitting, instead using test views or synthetic views sampled from the estimated camera trajectory (+syn.) [S4]. Using 50 synthetic views on the bicycle scene resulted in Zoom-out PSNR of 29.72 and Zoom-in PSNR of 30.05, compared to 30.84 and 24.23 with test views [S4].

### Peripheral Model Initialization
Peripheral Model Initialization creates a set of initial images from various views around the target volume to train a peripheral model for 700 iterations using a MiniSplatting2-based approach [S5]. It uses 512x512 pixel renders covering a 20° field of view [S5]. The number of initial views can be 8, 12, 16, or 32, with Samples Per Pixel (SPP) of 4, 8, or 16 [S5]. Normal quality preset uses 12 views at 8 SPP, and high quality uses 16 views at 16 SPP [S5]. Using only 8 images or 4 SPP often misses important details, while using more than 16 views significantly delays the availability of the initial model with diminishing returns [S5]. Initial model generation takes under 300 ms, and full reconstruction completes in about a second [S5]. This produces a higher-quality model faster than standard 3DGS with half the number of Gaussians, as opacity reset struggles to lower Gaussian counts [S5].

### PUP (Pruning using Uncertainty/Second-order sensitivity)
PUP is a pruning method that reduces the number of Gaussians (N) using a second-order sensitivity criterion based on the local reconstruction-loss change [S6]. It calculates the local Hessian block $H_j$ for each Gaussian's spatial parameters and computes the sensitivity $\Delta L_j \approx \frac{1}{2} \delta\theta_j^T H_j \delta\theta_j$, where $\Delta L_j$ is the local reconstruction-loss change, $\delta\theta_j$ is the perturbation of spatial Gaussian parameters, and $H_j$ is the local Hessian block [S6]. Gaussians with low sensitivity are removed before refinement [S6]. On the shared baseline in Table 9, PUP removes approximately 90% of Gaussians and 90% of serialized bytes, changing PSNR from 25.01 to 25.42 dB [S6]. PUP primarily reduces N (primitive count), whereas Compact3D primarily reduces bg (storage per Gaussian) [S6].

## Operating characteristics
*   **Time Complexity:** The training time is dominated by the differentiable rendering forward and backward passes, which are $O(N \cdot V)$ where $N$ is the number of Gaussians and $V$ is the number of pixels/views. The optimizer step is $O(N)$.
*   **Memory Complexity:** Memory usage is $O(N \cdot D)$ where $D$ is the dimensionality of the Gaussian parameters (position, scale, rotation, SH coefficients). Adam optimizer state doubles this memory requirement.
*   **Measured Performance:** With Phys3DGS settings, training is stable but requires careful regularization to avoid instability from erroneous Gaussians [S2, unofficial]. ToRF achieves stable optimization with MLP decay [S1].
*   **Scaling:** Learning rate decay and regularization strengths are critical for scaling to larger scenes or longer training durations.
*   **Strengths:** Provides fine-grained control over convergence speed and stability. Different learning rates for different parameters allow specialized optimization for geometry (position/scale) vs. appearance (color/SH).
*   **Limitations:** Requires careful tuning of hyperparameters. Improper settings can lead to gradient overflow or slow convergence.
*   **When to use:** Standard for training 3D Gaussian Splatting models. Essential for inverse rendering (Phys3DGS) and dynamic scenes (ToRF).
*   **When not to use:** Not applicable for inference-only rendering.

## Background
Hyperparameter settings for 3D Gaussian Splatting have evolved from the original implementation [16882-3d-gaussian-splatting-optimization-heuristics.md] to specialized configurations for inverse rendering (Phys3DGS [S2, unofficial]) and dynamic scenes (ToRF [S1]). The Adam optimizer with specific learning rates for each parameter group has become the standard approach to handle the heterogeneous nature of Gaussian attributes.

## Sources
[S1] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S2] Phys3DGS: Physically-based 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2409.10335, fetched 2026-10-26 (unofficial)
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S4] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
[S5] Hybrid Foveated Path Tracing with Peripheral Gaussians for Immersive Anatomy, https://doi.org/10.1109/vr67842.2026.00078, fetched 2026-10-26
[S6] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
