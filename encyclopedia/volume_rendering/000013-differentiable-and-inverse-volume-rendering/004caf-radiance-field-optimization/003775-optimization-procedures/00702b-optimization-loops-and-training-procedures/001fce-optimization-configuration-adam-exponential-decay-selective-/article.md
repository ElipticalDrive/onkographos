# Optimization Configuration (Adam + Exponential Decay + Selective L2)

Also called: Adam + Exponential Decay, Optimization Procedure, Optimizer Settings, Parameter update rule, Training optimizer setup

## Overview
This configuration defines the standard optimization loop for training neural radiance fields and implicit representations, combining the Adam optimizer with exponential learning rate decay and selective L2 regularization [S4, unofficial]. It addresses the challenge of stable convergence in ill-conditioned inverse rendering problems by preventing divergence in sensitive parameters while maintaining the adaptive gradient scaling necessary for efficient navigation of the loss landscape [S4, unofficial]. It sets itself apart from baseline SGD methods by providing adaptive moment estimation and from specialized solvers by focusing on hyperparameter scheduling and parameter-specific regularization masks rather than the gradient computation mechanism itself [S2][S4, unofficial].

## How it works
The method configures the parameter update step within the optimization loop defined in [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md). It manages the learning rate schedule and applies L2 decay selectively to specific parameter groups to ensure numerical stability and prevent divergence [S4, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $\theta$: Model parameters (e.g., MLP weights, embeddings, Gaussian features).
    *   $\nabla_\theta \mathcal{L}$: Gradients of the loss with respect to parameters.
    *   $t$: Current optimization step/iteration.
    *   $\text{lr}_{init}$: Initial learning rate.
    *   $\text{decay\_rate}$: Multiplicative factor for LR decay.
    *   $\text{transition\_steps}$: Number of steps before decay begins.
    *   $\text{transition\_begin}$: Steps to hold initial LR before first decay.
    *   $\text{end\_value}$: Minimum learning rate threshold.
    *   $\text{mask}$: Boolean mask dictating L2 decay application per parameter group.
    *   $\lambda_{L2}$: L2 regularization coefficient.
    *   $\beta_1, \beta_2$: Adam momentum coefficients.
    *   $\epsilon, \epsilon_{root}$: Adam stability constants.
*   **Outputs:**
    *   $\theta_{new}$: Updated parameters.
    *   $m_t, v_t$: Updated Adam state variables (first and second moment estimates).

### Data Structures
**Optimizer State (per parameter group):**
*   `m`: First moment estimate (mean of gradients), shape matches $\theta$. Initialized to 0.
*   `v`: Second moment estimate (uncentered variance of gradients), shape matches $\theta$. Initialized to 0.

**Configuration:**
*   `param_labels`: Dictionary mapping parameter names to optimizer targets.
    *   Layout: `{"nerf": "network", "bg": "network", "appearance_embeddings": "ae"}` [S4, unofficial].
*   `mask`: Boolean mask for L2 decay application.
    *   Layout: `{"nerf": {"density_mlp": True, "rgb_mlp": True, "position_encoder": False}, "bg": True, "appearance_embeddings": False}` [S4, unofficial].

### Numbered Steps
1.  **Initialize Learning Rate Schedule:**
    Calculate the current learning rate $\text{lr}_t$ based on the exponential decay schedule [S4, unofficial]:
    $$
    \text{lr}_t = \max\left(\text{end\_value}, \text{lr}_{init} \times \text{decay\_rate}^{\lfloor \frac{t - \text{transition\_begin}}{\text{transition\_steps}} \rfloor}\right)
    $$
    If $t < \text{transition\_begin}$, $\text{lr}_t = \text{lr}_{init}$ [S4, unofficial].
    *Note:* With `staircase=True`, the exponent uses integer division, causing step-wise decay rather than continuous decay [S4, unofficial].

2.  **Compute L2 Regularization Term:**
    For each parameter group $g$, compute the L2 penalty gradient $\nabla \mathcal{L}_{L2}$ only for parameters where `mask[g]` is True [S4, unofficial]:
    $$
    \nabla \mathcal{L}_{L2} = \lambda_{L2} \cdot \theta_g \cdot \text{mask}_g
    $$
    Parameters where `mask` is False (e.g., position encoders, appearance embeddings) receive no L2 decay [S4, unofficial].

3.  **Update Adam Moments:**
    For each parameter $\theta_{i}$ in group $g$:
    $$
    m_{t,i} = \beta_1 m_{t-1,i} + (1 - \beta_1) (\nabla \mathcal{L}_i + \nabla \mathcal{L}_{L2,i})
    $$
    $$
    v_{t,i} = \beta_2 v_{t-1,i} + (1 - \beta_2) (\nabla \mathcal{L}_i + \nabla \mathcal{L}_{L2,i})^2
    $$
    Typical values: $\beta_1 = 0.9$, $\beta_2 = 0.99$ [S4, unofficial]. For appearance embeddings, $\beta_2$ may be 0.99 and $\epsilon_{root}=0$ [S4, unofficial].

4.  **Bias Correction:**
    $$
    \hat{m}_{t,i} = \frac{m_{t,i}}{1 - \beta_1^t}
    $$
    $$
    \hat{v}_{t,i} = \frac{v_{t,i}}{1 - \beta_2^t}
    $$
    [G] Standard Adam bias correction to counteract initialization at zero.

5.  **Parameter Update:**
    $$
    \theta_{t+1,i} = \theta_{t,i} - \text{lr}_t \cdot \frac{\hat{m}_{t,i}}{\sqrt{\hat{v}_{t,i}} + \epsilon + \epsilon_{root}}
    $$
    Typical values: $\epsilon = 10^{-15}$, $\epsilon_{root} = 10^{-15}$ for network weights; $\epsilon = 10^{-8}$, $\epsilon_{root} = 0$ for appearance embeddings [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def update_parameters(params, gradients, state, config, t):
    """
    params: dict of parameter tensors
    gradients: dict of gradient tensors (same structure as params)
    state: dict containing 'm' and 'v' for each param group
    config: dict containing lr_init, decay_rate, transition_steps, 
            transition_begin, end_value, lambda_L2, mask, b1, b2, eps, eps_root
    t: current iteration step
    """
    lr_init = config['lr_init']
    decay_rate = config['decay_rate']
    transition_steps = config['transition_steps']
    transition_begin = config['transition_begin']
    end_value = config['end_value']
    lambda_L2 = config['lambda_L2']
    mask = config['mask']
    b1 = config['b1']
    b2 = config['b2']
    eps = config['eps']
    eps_root = config['eps_root']
    
    # 1. Calculate Learning Rate
    if t < transition_begin:
        lr_t = lr_init
    else:
        # Staircase decay: integer division
        steps = (t - transition_begin) // transition_steps
        lr_t = max(end_value, lr_init * (decay_rate ** steps))
        
    new_params = {}
    new_state = {'m': {}, 'v': {}}
    
    for group_name, param_tensor in params.items():
        grad_tensor = gradients[group_name]
        group_mask = mask.get(group_name, False)
        
        # Initialize state if not present
        if group_name not in state['m']:
            state['m'][group_name] = np.zeros_like(param_tensor)
            state['v'][group_name] = np.zeros_like(param_tensor)
            
        m = state['m'][group_name]
        v = state['v'][group_name]
        
        # 2. Compute L2 Regularization Gradient
        # Apply mask: if mask is True, apply L2; if False, no L2
        l2_grad = lambda_L2 * param_tensor * (1.0 if group_mask else 0.0)
        total_grad = grad_tensor + l2_grad
        
        # 3. Update Moments
        m = b1 * m + (1 - b1) * total_grad
        v = b2 * v + (1 - b2) * (total_grad ** 2)
        
        # 4. Bias Correction
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        
        # 5. Update Parameters
        new_params[group_name] = param_tensor - lr_t * (m_hat / (np.sqrt(v_hat) + eps + eps_root))
        
        # Update state
        state['m'][group_name] = m
        state['v'][group_name] = v
        
    return new_params, state
```

### Parameters with Typical Values
*   **Adam Optimizer:** $\beta_1 = 0.9$, $\beta_2 = 0.99$, $\epsilon = 10^{-15}$ [S4, unofficial].
*   **Learning Rate Schedule:**
    *   $\text{lr}_{init}$: Varies by component (e.g., $5 \times 10^{-4}$ for network [S2], $10^{-3}$ for duplex radiance [S3], $0.02$ for radiance-field backbone [S5]).
    *   $\text{decay\_rate}$: $1/3$ [S4, unofficial] or exponential decay to $10^{-1}$ over $2.5 \times 10^5$ iterations [S2].
    *   $\text{transition\_steps}$: 10,000 [S4, unofficial].
    *   $\text{transition\_begin}$: 10,000 [S4, unofficial].
    *   $\text{end\_value}$: $\text{lr}_{init} / 100$ [S4, unofficial].
*   **L2 Regularization:** $\lambda_{L2} = 10^{-6}$ [S4, unofficial].
*   **Ray Sampling:** 1024 randomly chosen rays per iteration [S2].

### Edge Cases and Pitfalls
*   **Staircase Delay:** Setting `staircase=True` combined with `transition_begin=10,000` delays the first learning rate drop to step 20,000, as the initial LR is held for the first 10k steps before the staircase division triggers [S4, unofficial].
*   **Selective L2 Decay:** Applying L2 decay to position encoders or appearance embeddings is explicitly disabled to prevent divergence or suboptimal convergence during long training runs [S4, unofficial].
*   **Numerical Stability:** Use of $\epsilon_{root}$ in the denominator prevents division by zero when gradients are sparse or zero [S4, unofficial].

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
CATRF uses Adam with learning rates of 0.02 for the radiance-field model and 0.001 for the renderer MLP [S5]. It employs progressive scaling, upsampling plane resolutions at steps [2000, 3000, 4000, 5500, 7000] and recomputing alpha-masks on a schedule [2000, 4000, 6000, 11000, 16000, 21000, 26000] [S5]. Quantization bounds are applied: static branch (TensoRF) density planes in [-25, 25] and appearance planes in [-5, 5]; dynamic branch (DVGO) density and appearance planes in [-20, 20] [S5]. A change-based refresh threshold $\epsilon = 0.05$ is used for STE-based caching [S5].

#### Implementation Details
This variant implements Adam with learning rate decay from $2 \cdot 10^{-3}$ to $2 \cdot 10^{-5}$ [S6, unofficial]. It uses a rough mask rendered with pyrender to restrict volume rendering to masked areas, speeding up evaluation [S6, unofficial]. It converges in ~3K iterations (~12 minutes) on a single NVIDIA GeForce GTX 3090 GPU for a 540x540 monocular video of 200 frames [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of parameters and samples per iteration [S2]. Convergence time varies by scene size and hardware: 9–13 hours on a single NVIDIA RTX 3090 for full scenes [S2], ~12 minutes for 3K iterations on a 540x540 video [S6, unofficial].
*   **Memory Complexity:** Proportional to the number of parameters plus the storage for Adam states ($2 \times$ parameter size) [S4, unofficial].
*   **Strengths:** Adaptive learning rates handle varying gradient scales effectively [S4, unofficial]. Selective L2 decay prevents divergence or suboptimal convergence in sensitive parameters like position encoders [S4, unofficial]. Exponential decay ensures stable convergence in later stages [S2].
*   **Limitations:** Staircase decay can cause abrupt learning rate changes if not configured carefully [S4, unofficial]. Not suitable for non-differentiable or discrete optimization problems without surrogate gradients [S5].
*   **When to Use:** Standard training of neural radiance fields and implicit surfaces where adaptive optimization and stable convergence are required [S2][S4, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The Adam optimizer is widely adopted in this configuration for training neural volume rendering models [S4, unofficial]. The specific combination of Adam with exponential learning rate decay and selective L2 regularization has been implemented in frameworks such as JAX-based NeRF pipelines [S4, unofficial] and TensorFlow-based neural surface reconstruction methods [S2]. It addresses the need for robust optimization in high-dimensional, noisy inverse rendering problems [S2][S4, unofficial].

## Sources
[S1] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S2] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S3] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S4] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S5] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S6] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
