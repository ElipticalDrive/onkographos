# Optimization Configuration (Adam + Exponential Decay + Selective L2)

Also called: Adam + Exponential Decay, Optimization Procedure, Optimizer Settings, Parameter update rule, Training optimizer setup

## Overview
This configuration specifies the optimizer and learning rate schedule for training radiance field models, combining the Adam optimizer with exponential learning rate decay and selective L2 regularization [S4, unofficial]. It sets itself apart from its siblings by explicitly decoupling the optimizer state from the learning rate schedule and applying L2 weight decay only to specific parameter groups (e.g., MLP weights) while excluding positional encodings and appearance embeddings to prevent divergence [S4, unofficial].

## How it works
**Inputs:**
- Model parameters $\theta$ (split into groups: network weights, appearance embeddings, etc.) [G]
- Initial learning rate $lr_{init}$ [S4, unofficial]
- Loss function $L(\theta)$ [G]
- Gradient $\nabla_\theta L$ [G]

**Outputs:**
- Updated parameters $\theta_{t+1}$ [G]
- Updated optimizer states (first and second moment estimates) [G]

**Data Structures:**
1. **Optimizer State:** For each parameter group, maintains first moment $m$ and second moment $v$ estimates [G].
2. **Parameter Mask:** A boolean dictionary dictating where L2 decay is applied. Layout: `{"nerf": {"density_mlp": True, "rgb_mlp": True, "position_encoder": False}, "bg": True, "appearance_embeddings": False}` [S4, unofficial].
3. **Learning Rate Schedule State:** Tracks current step $t$ [G].

**Parameters:**
- **Adam Hyperparameters:**
    - $\beta_1$: Exponential decay rate for first moment estimates. Value: $0.9$ [S2][S4, unofficial].
    - $\beta_2$: Exponential decay rate for second moment estimates. Value: $0.99$ [S2][S4, unofficial] or $0.999$ [S3].
    - $\epsilon$: Epsilon for numerical stability in denominator. Value: $10^{-15}$ [S4, unofficial] or $10^{-8}$ [S4, unofficial].
    - $\epsilon_{root}$: Root epsilon for numerical stability. Value: $10^{-15}$ [S4, unofficial] or $0$ [S4, unofficial].
- **Learning Rate Schedule:**
    - $lr_{init}$: Initial learning rate. Values: $5 \times 10^{-4}$ [S2], $10^{-3}$ [S3], $2 \times 10^{-3}$ [S6, unofficial], or passed as argument [S4, unofficial].
    - $lr_{end}$: Minimum learning rate threshold. Value: $lr_{init} / 100$ [S4, unofficial].
    - $T_{trans}$: Number of steps before the learning rate schedule begins decaying (transition_begin). Value: $10,000$ [S4, unofficial].
    - $r_{decay}$: Multiplicative factor applied at each decay step. Value: $1/3$ [S4, unofficial].
    - $staircase$: Boolean flag enabling integer division for LR step calculation. Value: $True$ [S4, unofficial].
- **L2 Regularization:**
    - $\lambda_{L2}$: L2 regularization coefficient applied to masked weights. Value: $10^{-6}$ [S4, unofficial].

**Numbered Steps:**
1. **Initialize:** Set $m_0 = 0, v_0 = 0$ for all parameters [G]. Set $lr_t = lr_{init}$.
2. **Compute Gradient:** Calculate $\nabla_\theta L$ for the current batch of rays or views [S2][S3].
3. **Update Learning Rate:**
    - If $t < T_{trans}$: $lr_t = lr_{init}$ [S4, unofficial].
    - If $t \ge T_{trans}$ and $staircase$ is $True$: $lr_t = \max(lr_{init} \times r_{decay}^{\lfloor (t - T_{trans}) / T_{trans} \rfloor}, lr_{end})$ [S4, unofficial].
    - If $t \ge T_{trans}$ and $staircase$ is $False$: $lr_t = \max(lr_{init} \times r_{decay}^{t - T_{trans}}, lr_{end})$ [S4, unofficial].
    - *Note:* $staircase=True$ combined with $T_{trans}=10,000$ delays the first learning rate drop to step $20,000$, as the initial LR is held for the first $10,000$ steps before the staircase division triggers [S4, unofficial].
4. **Update Adam Moments:**
    - $m_t = \beta_1 m_{t-1} + (1 - \beta_1) \nabla_\theta L$ [G]
    - $v_t = \beta_2 v_{t-1} + (1 - \beta_2) (\nabla_\theta L)^2$ [G]
5. **Bias Correction:**
    - $\hat{m}_t = m_t / (1 - \beta_1^t)$ [G]
    - $\hat{v}_t = v_t / (1 - \beta_2^t)$ [G]
6. **Apply Selective L2 Decay:**
    - For each parameter $\theta_i$: if the parameter name is in the decay mask (e.g., `density_mlp`, `rgb_mlp`, `bg`), add $\lambda_{L2} \theta_i$ to the gradient [S4, unofficial]. If the parameter is excluded (e.g., `position_encoder`, `appearance_embeddings`), L2 decay is disabled [S4, unofficial].
7. **Parameter Update:**
    - $\theta_{t+1} = \theta_t - lr_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon + \epsilon_{root}}$ [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_parameters(params, gradients, optimizer_state, step, config):
    lr_init = config['lr_init']
    lr_end = config['lr_end']
    t_trans = config['t_trans']
    decay_rate = config['decay_rate']
    staircase = config['staircase']
    beta1 = config['beta1']
    beta2 = config['beta2']
    eps = config['eps']
    eps_root = config['eps_root']
    l2_lambda = config['l2_lambda']
    decay_mask = config['decay_mask']

    # Learning Rate Schedule
    if step < t_trans:
        lr = lr_init
    else:
        if staircase:
            num_decays = (step - t_trans) // t_trans
            lr = lr_init * (decay_rate ** num_decays)
        else:
            lr = lr_init * (decay_rate ** (step - t_trans))
    lr = max(lr, lr_end)

    new_params = {}
    new_m = {}
    new_v = {}

    for name, param in params.items():
        grad = gradients[name]

        # Initialize state if not present
        if name not in optimizer_state['m']:
            optimizer_state['m'][name] = [0.0] * len(param)
            optimizer_state['v'][name] = [0.0] * len(param)

        m = optimizer_state['m'][name]
        v = optimizer_state['v'][name]

        # Update moments
        m = [beta1 * m_i + (1 - beta1) * g_i for m_i, g_i in zip(m, grad)]
        v = [beta2 * v_i + (1 - beta2) * (g_i ** 2) for v_i, g_i in zip(v, grad)]

        # Bias correction
        m_hat = [m_i / (1 - beta1 ** (step + 1)) for m_i in m]
        v_hat = [v_i / (1 - beta2 ** (step + 1)) for v_i in v]

        # Selective L2 Decay
        should_decay = decay_mask.get(name, False)
        if should_decay:
            grad = [g_i + l2_lambda * p_i for g_i, p_i in zip(grad, param)]

        # Adam Update
        denom = [v_i ** 0.5 + eps + eps_root for v_i in v_hat]
        param_update = [lr * m_i / d_i for m_i, d_i in zip(m_hat, denom)]

        new_params[name] = [p_i - u_i for p_i, u_i in zip(param, param_update)]
        new_m[name] = m
        new_v[name] = v

    return new_params, {'m': new_m, 'v': new_v}
```

**Edge Cases and Pitfalls:**
- **Positional Encodings:** Applying L2 decay to positional encoders or appearance embeddings is explicitly disabled to prevent divergence or suboptimal convergence during long training runs [S4, unofficial].
- **Staircase Delay:** Using $staircase=True$ with $T_{trans}=10,000$ delays the first learning rate drop to step $20,000$, as the initial LR is held for the first $10,000$ steps before the staircase division triggers [S4, unofficial].
- **Numerical Stability:** Small $\epsilon$ values ($10^{-15}$) are used to prevent division by zero in Adam, especially when gradients are sparse or vanish [S4, unofficial].

## Subtopics

### [Gradient Descent Solver](3280-gradient-descent-solver.md)
The Gradient Descent Solver is a matrix-free optimization method used to update voxel grid parameters in differentiable volume rendering. It minimizes a loss function via iterative gradient steps, offering stable behavior for ill-conditioned systems. It distinguishes itself from its siblings by supporting both constant update rates and the Adam optimizer, and by allowing the choice between $l_2$-norm (least squares) and $l_1$-norm (least absolute deviations) loss functions, whereas methods like CGLS are strictly least-squares solvers and BFGS requires Hessian approximations.

### [BFGS Solver with Moreau Envelope](3781-bfgs-solver-with-moreau-envelope.md)
This method minimizes a composite objective function for inverse problems, such as tomographic reconstruction, by combining a squared L2 data fidelity term with a regularizer smoothed via the Moreau envelope. It replaces the non-smooth Group L1 norm with its Moreau envelope to ensure differentiability, enabling the use of the BFGS quasi-Newton solver.

### [Training Protocol](4528-training-protocol.md)
The Training Protocol defines the standard optimization procedure for neural networks in volume rendering, encompassing optimizer settings, learning rate scheduling, and data augmentation strategies. It serves as the foundational configuration for training implicit representations, ensuring stable convergence and high-fidelity reconstruction of geometry and appearance. It sets itself apart from specialized solvers by focusing on the hyperparameter configuration and training schedule rather than the gradient computation method or loss function formulation itself.

### [Inverse Rendering Optimization Setup](7165-inverse-rendering-optimization-setup.md)
This method configures the optimization loop for inverse rendering of implicit surfaces, using the Adam optimizer with an L2 loss function. It recovers geometry from multi-view observations by minimizing the difference between rendered and ground-truth images.

### [Euclidean Projection for Material Constraints](7899-euclidean-projection-for-material-constraints.md)
This method enforces physical validity on material parameters during differentiable rendering optimization by projecting updated values back into their feasible domain after each optimizer step. It addresses unconstrained gradient updates driving color or BSDF parameters outside physically plausible ranges, which causes numerical instability or non-physical reflectance. It differs from its siblings by being a post-update constraint enforcement mechanism rather than a solver or training schedule, building on [Optimization Configuration (Adam + Exponential Decay + Selective L2)](2133-optimization-configuration-adam-exponential-decay-selective-.md) by applying a hard boundary check after the parameter update.

### [Parameter and Optimizer Update](18359-parameter-and-optimizer-update.md)
A utility to update model parameters and their corresponding optimizer states using custom functions, handling both optimized and un-optimized parameters. It separates parameters into those managed by an optimizer and those updated directly, allowing flexible integration of custom update rules.

### [Anisotropic Spatiotemporal Filtering Optimizer](18453-anisotropic-spatiotemporal-filtering-optimizer.md)
The Anisotropic Spatiotemporal Filtering Optimizer accelerates convergence in inverse rendering by enforcing piecewise smoothness on optimization parameter updates through a lightweight spatial domain cross-bilateral filter applied to gradients, in addition to Adam's temporal filtering. It generalizes Adam and Laplacian Smoothing by applying an anisotropic cross-bilateral filter to the gradient across space, in addition to temporal filtering like Adam. Unlike isotropic spatial filters (inverse Laplacian operator) which oversmooth gradients and hurt convergence at sharp regions, the cross-bilateral filter applies strong filtering in smooth regions and weak filtering around sharp features, preserving edges. Unlike Adam which only performs per-component temporal filtering and is insufficient for highly noisy gradients or highly anisotropic loss landscapes, this method adds spatial preconditioning to handle anisotropy and noise.

### [Optimization Configuration](21691-optimization-configuration.md)
This configuration specifies the optimizer and learning rate schedule for training radiance field models, targeting the color MLP, Gaussian color features, and Gaussian biases. It combines the Adam optimizer with a cosine decay schedule that reduces learning rates from group-specific initial values to a common final rate of $1.0 \times 10^{-5}$.

#### CATRF Training Configuration
**Step:**
1.  Train radiance-field backbone for 30k iterations [S5].
2.  Apply progressive scaling: bilinearly upsample plane resolutions (and line vectors) at steps [2000, 3000, 4000, 5500, 7000] [S5].
3.  Recompute alpha-mask on schedule [2000, 4000, 6000, 11000, 16000, 21000, 26000] [S5].
4.  Use Adam optimizer with $lr=0.02$ for radiance-field model and $lr=0.001$ for renderer MLP [S5].
5.  Renderer MLP has two hidden layers (128 units, ReLU) and a 3-channel head with sigmoid [S5].

**Parameter:**
-   $lr$: Learning rate, $0.02$ for radiance-field model, $0.001$ for renderer MLP [S5].
-   Quantization bounds: Static branch (TensoRF) density planes quantized in $[-25, 25]$, appearance planes in $[-5, 5]$. Dynamic branch (DVGO) density and appearance planes quantized in $[-20, 20]$ [S5].
-   $\epsilon$: Threshold for change-based refresh in STE-based caching, set to $0.05$ (5% normalized L2 drift) [S5].

#### Implementation Details
**Parameter:**
-   Optimizer: Adam [S6, unofficial].
-   Learning Rate: Decays from $2 \cdot 10^{-3}$ to $2 \cdot 10^{-5}$ [S6, unofficial].
-   Masking: Render a rough mask with pyrender and only apply volume rendering in the masked area to speed up evaluation [S6, unofficial].

**Number:**
-   Convergence: ~3K iterations (~12 minutes) on a single NVIDIA GeForce GTX 3090 GPU for a 540x540 monocular video of 200 frames [S6, unofficial].

**Usage:**
-   Implemented on top of torch-ngp codebase [S6, unofficial].

## Operating characteristics
-   **Measured Performance:**
    -   On a single NVIDIA RTX 3090, convergence takes 9 to 13 hours depending on scene size [S2].
    -   On a single NVIDIA GeForce GTX 3090, ~3K iterations (~12 minutes) for a 540x540 monocular video of 200 frames [S6, unofficial].
-   **Strengths:**
    -   Adam provides adaptive learning rates per parameter, handling sparse gradients and noisy landscapes well [S2][S4, unofficial].
    -   Exponential decay prevents oscillation in later stages of training [S2][S4, unofficial].
    -   Selective L2 decay stabilizes training by regularizing only the MLP weights, avoiding over-smoothing of positional encodings [S4, unofficial].
-   **Limitations:**
    -   Requires careful tuning of $lr_{init}$, $T_{trans}$, and decay rate [S4, unofficial].
    -   Not suitable for non-differentiable or discrete optimization problems without surrogate gradients [S5].
-   **When to Use:** Standard training of neural radiance fields, implicit surfaces, and differentiable rendering pipelines where stable convergence is required [S2][S4, S6, unofficial].

## Background
The Adam optimizer was introduced by Kingma and Ba [S2][S4, S6, unofficial]. Exponential learning rate decay is a common technique in deep learning to stabilize training [S2][S4, unofficial]. Selective L2 regularization (weight decay) is often applied to neural network weights to prevent overfitting [S4, unofficial]. This configuration combines these elements for volume rendering, as seen in implementations like [S2] (Neural RGB-D Surface Reconstruction), [S4, unofficial] (jaxngp), and [S6, unofficial] (SelfNeRF). The use of Adam with exponential decay and selective L2 decay has become a de facto standard for training implicit representations in differentiable volume rendering [S2][S4, S6, unofficial].

## Sources
[S1] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S2] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S3] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S4] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S5] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S6] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
