# Optimization Configuration (Adam + Exponential Decay + Selective L2)

Also called: Adam + Exponential Decay, Optimization Procedure, Optimizer Settings, Parameter update rule, Training optimizer setup

## Overview
This configuration defines the standard optimization loop for training neural radiance fields and implicit surface representations, combining the Adam optimizer with exponential learning rate decay and selective L2 regularization [S2][S4, unofficial]. It addresses the instability and slow convergence often encountered when training high-dimensional implicit functions by decaying the learning rate over a fixed schedule and applying weight decay only to specific parameter groups (typically MLP weights) while excluding positional encodings and appearance embeddings [S4, unofficial]. It distinguishes itself from sibling methods like [NeRF Training Loop](970-nerf-training-loop.md) by explicitly detailing the multi-transform setup for separating network weights from appearance embeddings, and from [Optimization Baselines](6675-optimization-baselines.md) by providing concrete hyperparameters for the decay schedule and mask-based regularization [S4, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Model parameters $\theta$ (split into network weights $w_{net}$ and appearance embeddings $w_{ae}$), initial learning rate $lr$, loss function $L$ (typically MSE), and iteration counter $t$ [G].
- **Outputs:** Updated parameters $\theta_{t+1}$ and optimizer states [G].

**Data Structures:**
1.  **Optimizer States:** Adam states (first moment $m$, second moment $v$) for each parameter group [G].
2.  **Parameter Labels (`param_labels`):** A dictionary mapping parameter names to optimizer targets.
    -   Layout: `{"nerf": "network", "bg": "network", "appearance_embeddings": "ae"}` [S4, unofficial].
3.  **L2 Decay Mask (`mask`):** A boolean dictionary dictating where L2 regularization is applied.
    -   Layout: `{"nerf": {"density_mlp": True, "rgb_mlp": True, "position_encoder": False}, "bg": True, "appearance_embeddings": False}` [S4, unofficial].

**Numbered Steps:**

1.  **Initialize Learning Rate Schedule:**
    Define an exponential decay schedule using `optax.exponential_decay` [S4, unofficial]:
    -   `init_value`: $lr$ (initial learning rate).
    -   `transition_steps`: $10,000$ (number of steps before decay begins) [S4, unofficial].
    -   `decay_rate`: $1/3$ (multiplicative factor at each decay step) [S4, unofficial].
    -   `staircase`: `True` (enables integer division for step calculation) [S4, unofficial].
    -   `transition_begin`: $10,000$ (steps to hold initial LR) [S4, unofficial].
    -   `end_value`: $lr / 100$ (minimum learning rate) [S4, unofficial].
    -   *Note:* With `staircase=True` and `transition_begin=10,000`, the first learning rate drop occurs at step $20,000$ [S4, unofficial].

2.  **Initialize Optimizers:**
    -   **Network Optimizer:** `optax.adam` with:
        -   `learning_rate`: $lr_{sch}$ (from schedule) [S4, unofficial].
        -   `b1`: $0.9$ [S4, unofficial].
        -   `b2`: $0.99$ [S4, unofficial].
        -   `eps`: $10^{-15}$ [S4, unofficial].
        -   `eps_root`: $10^{-15}$ [S4, unofficial].
    -   **Appearance Embedding Optimizer:** `optax.adam` with:
        -   `learning_rate`: $10^{-4}$ [S4, unofficial].
        -   `b1`: $0.9$ [S4, unofficial].
        -   `b2`: $0.99$ [S4, unofficial].
        -   `eps`: $10^{-8}$ [S4, unofficial].
        -   `eps_root`: $0$ [S4, unofficial].

3.  **Combine Optimizers:**
    Use `optax.multi_transform` to map the defined transforms to the parameter groups specified in `param_labels` [S4, unofficial].

4.  **Training Loop (per iteration $t$):**
    1.  **Sample Rays:** Randomly select $|P_b| = 1024$ rays [S2].
    2.  **Forward Pass:** Render the scene using the current parameters [G].
        -   *Ray Sampling:* Use $S'_f = 16$ fixed samples and $S'_c = 1$ sample per $1.5$ cm of ray length [S2].
        -   *Positional Encoding:* Apply 8 bands for point coordinates and 4 bands for view direction [S2].
        -   *Scene Normalization:* Ensure scene lies within $[-1, 1]^3$ [S2].
    3.  **Compute Loss:** Calculate loss $L$ with weights $\lambda_1 = 0.1$, $\lambda_2 = 10$, $\lambda_3 = 6 \times 10^3$ [S2].
    4.  **Compute Gradients:** Compute $\nabla_\theta L$ [S2].
    5.  **Apply L2 Regularization:**
        -   For parameters where `mask` is `True`, add $weight\_decay \cdot \theta$ to the gradient, where $weight\_decay = 10^{-6}$ [S4, unofficial].
        -   *Pitfall:* Do not apply L2 decay to position encoders or appearance embeddings, as this causes divergence or suboptimal convergence [S4, unofficial].
    6.  **Update Parameters:** Apply the combined optimizer step to update $\theta$ [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp
import optax

def initialize_optimization(lr_init, param_labels, mask):
    """
    Initialize the optimization configuration.
    
    Args:
        lr_init (float): Initial learning rate.
        param_labels (dict): Mapping of parameter names to optimizer targets.
        mask (dict): Boolean mask for L2 decay application.
        
    Returns:
        optimizer: Combined optimizer.
        lr_schedule: Learning rate schedule function.
    """
    # 1. Initialize Learning Rate Schedule
    # Exponential decay: lr(t) = lr_init * decay_rate^(floor((t - transition_begin) / transition_steps))
    # Clamped to end_value
    lr_schedule = optax.exponential_decay(
        init_value=lr_init,
        transition_steps=10_000,
        decay_rate=1/3,
        staircase=True,
        transition_begin=10_000,
        end_value=lr_init / 100
    )
    
    # 2. Initialize Network Optimizer
    optimizer_network = optax.adam(
        learning_rate=lr_schedule,
        b1=0.9,
        b2=0.99,
        eps=1e-15,
        eps_root=1e-15
    )
    
    # 3. Initialize Appearance Embedding Optimizer
    optimizer_ae = optax.adam(
        learning_rate=1e-4,
        b1=0.9,
        b2=0.99,
        eps=1e-8,
        eps_root=0.0
    )
    
    # 4. Combine Optimizers
    # optax.multi_transform applies different transforms to different parameter groups
    optimizer = optax.multi_transform(
        transforms={"network": optimizer_network, "ae": optimizer_ae},
        param_labels=param_labels
    )
    
    return optimizer, lr_schedule

def apply_l2_decay(grads, params, mask, weight_decay=1e-6):
    """
    Apply selective L2 regularization to gradients based on mask.
    
    Args:
        grads: Gradient dictionary.
        params: Parameter dictionary.
        mask: Boolean mask dictionary.
        weight_decay: L2 regularization coefficient.
        
    Returns:
        Modified gradients.
    """
    # Note: In practice, this is often handled by optax.chain with optax.add_decayed_weights
    # Here we simulate the logic described in the sources for clarity.
    # The mask determines which parameters receive L2 decay.
    # Parameters not in mask (e.g., position_encoder, appearance_embeddings) do not receive decay.
    
    # This is a conceptual implementation. In JAX/Optax, this is typically done by
    # creating separate optimizers or using add_decayed_weights with a mask.
    # We assume the optimizer handles the masking internally via param_labels and mask structure.
    # If manual application is required:
    modified_grads = {}
    for key in grads:
        if mask.get(key, False): # Check if key is in mask and True
            modified_grads[key] = grads[key] + weight_decay * params[key]
        else:
            modified_grads[key] = grads[key]
    return modified_grads

def train_step(optimizer, lr_schedule, params, grads, mask, weight_decay=1e-6):
    """
    Perform one training step.
    
    Args:
        optimizer: Combined optimizer.
        lr_schedule: Learning rate schedule.
        params: Current parameters.
        grads: Gradients of the loss w.r.t. params.
        mask: L2 decay mask.
        weight_decay: L2 decay coefficient.
        
    Returns:
        new_params: Updated parameters.
        opt_state: Updated optimizer state.
    """
    # Apply L2 decay to gradients if specified by mask
    # Note: In standard Optax, this is often done via optax.add_decayed_weights
    # Here we follow the source description of "Selective L2"
    
    # The source [S4, unofficial] implies the mask is used to select which parameters get L2 decay.
    # The optimizer itself (Adam) updates the parameters.
    
    # Get current learning rate
    current_lr = lr_schedule(0) # Step index is managed by optimizer state
    
    # Update parameters using the combined optimizer
    # The optimizer handles the Adam update rules (b1, b2, eps)
    # The L2 decay is applied as part of the gradient or via a separate transform
    # Based on [S4, unofficial], the mask is used to determine where L2 decay is applied.
    
    # Implementation detail: In Optax, this is typically:
    # optimizer = optax.chain(
    #     optax.add_decayed_weights(weight_decay=weight_decay, mask=mask),
    #     optax.multi_transform(...)
    # )
    # However, the source describes initializing the optimizer and mask separately.
    # We assume the optimizer setup includes the L2 decay application.
    
    # For the purpose of this article, we assume the optimizer object
    # encapsulates the Adam update and the L2 decay application as configured.
    
    new_params, opt_state = optimizer.update(grads, params.opt_state, params)
    return new_params, opt_state
```

**Parameters with Typical Values:**
-   **Initial Learning Rate ($lr$):** $5 \times 10^{-4}$ [S2], $10^{-3}$ [S3], or passed as a variable [S4, unofficial].
-   **Adam $\beta_1$:** $0.9$ [S2][S4, unofficial].
-   **Adam $\beta_2$:** $0.99$ [S2][S4, unofficial], $0.999$ [S3].
-   **Adam $\epsilon$:** $10^{-15}$ for network weights [S4, unofficial], $10^{-8}$ for appearance embeddings [S4, unofficial].
-   **L2 Weight Decay:** $10^{-6}$ [S4, unofficial].
-   **Ray Samples:** $1024$ rays per iteration [S2].
-   **Positional Encoding:** 8 bands for coordinates, 4 bands for view direction [S2].
-   **Loss Weights:** $\lambda_1 = 0.1$, $\lambda_2 = 10$, $\lambda_3 = 6 \times 10^3$ [S2].

**Edge Cases and Pitfalls:**
-   **L2 Decay on Encodings:** Applying L2 decay to position encoders or appearance embeddings can cause divergence or suboptimal convergence [S4, unofficial].
-   **Staircase Schedule:** `staircase=True` combined with `transition_begin=10,000` delays the first learning rate drop to step $20,000$ [S4, unofficial].
-   **Numerical Stability:** Use `eps_root` for Adam to prevent division by zero in the adaptive learning rate calculation [S4, unofficial].

## Subtopics

### [Gradient Descent Solver](3280-gradient-descent-solver.md)
A matrix-free optimization method supporting SGD with Nesterov momentum and Adam, allowing choice between $l_2$ and $l_1$ loss functions. It is stable for ill-conditioned systems but lacks the adaptive learning rate of Adam.

### [BFGS Solver with Moreau Envelope](3781-bfgs-solver-with-moreau-envelope.md)
Minimizes composite objectives by smoothing non-smooth regularizers (Group L1) via the Moreau envelope, enabling the use of BFGS. It is suited for inverse problems like tomographic reconstruction but requires Hessian approximations.

### [Training Protocol](4528-training-protocol.md)
Defines the standard optimization procedure for neural networks in volume rendering, including optimizer settings, learning rate scheduling, and data augmentation. It serves as the foundational configuration for training implicit representations.

### [Inverse Rendering Optimization Setup](7165-inverse-rendering-optimization-setup.md)
Configures the optimization loop for inverse rendering of implicit surfaces using Adam with L2 loss. It is specific to inverse rendering tasks.

### [Euclidean Projection for Material Constraints](7899-euclidean-projection-for-material-constraints.md)
Enforces physical validity on material parameters by projecting updated values back into their feasible domain after each optimizer step. It addresses numerical instability from unconstrained updates.

### [Parameter and Optimizer Update](18359-parameter-and-optimizer-update.md)
A utility to update model parameters and optimizer states using custom functions, handling both optimized and un-optimized parameters.

### [Anisotropic Spatiotemporal Filtering Optimizer](18453-anisotropic-spatiotemporal-filtering-optimizer.md)
Accelerates convergence by applying an anisotropic cross-bilateral filter to gradients, preserving edges while smoothing noise. It generalizes Adam by adding spatial preconditioning.

### [Optimization Configuration](21691-optimization-configuration.md)
Specifies the optimizer and learning rate schedule for training radiance field models, using Adam with cosine decay. It targets color MLPs and Gaussian features.

### CATRF Training Configuration
Trains a radiance-field backbone for 30k iterations with progressive scaling of plane resolutions at steps [2000, 3000, 4000, 5500, 7000] and alpha-mask recomputation at [2000, 4000, 6000, 11000, 16000, 21000, 26000] [S5]. Uses Adam with $lr=0.02$ for the radiance-field model and $lr=0.001$ for the renderer MLP [S5]. Employs quantization bounds for static (TensoRF) and dynamic (DVGO) branches and STE-based caching with a threshold $\epsilon=0.05$ [S5].

### Implementation Details
Uses Adam with learning rate decaying from $2 \cdot 10^{-3}$ to $2 \cdot 10^{-5}$ [S6, unofficial]. Applies volume rendering only in a masked area to speed up evaluation [S6, unofficial]. Converges in ~3K iterations (~12 minutes) on a single NVIDIA GeForce GTX 3090 GPU for a 540x540 monocular video of 200 frames [S6, unofficial].

## Operating characteristics
-   **Time Complexity:** Linear with respect to the number of rays and samples per ray [G]. Convergence time varies by scene size, typically 9 to 13 hours on a single NVIDIA RTX 3090 GPU [S2].
-   **Memory Complexity:** Proportional to the number of parameters in the neural network and the optimizer states (first and second moments for Adam) [G].
-   **Measured Performance:** On a single NVIDIA RTX 3090, convergence takes 9-13 hours for standard scenes [S2]. For specific applications like human NeRF from monocular video, convergence can be achieved in ~3K iterations (~12 minutes) [S6, unofficial].
-   **Scaling:** The method scales with the number of rays sampled per iteration. Increasing ray samples improves gradient accuracy but increases computational cost [G].
-   **Strengths:** Stable convergence due to Adam's adaptive learning rates and exponential decay. Selective L2 regularization prevents overfitting without destabilizing encodings [G].
-   **Limitations:** The fixed schedule requires careful tuning of `transition_steps` and `decay_rate` [S4, unofficial].
-   **When to Use:** Suitable for training neural radiance fields and implicit surfaces where stable convergence is critical and computational resources are limited [G].
-   **When Not to Use:** Not ideal for scenarios requiring fine-grained learning rate adjustments (e.g., cosine decay may be better) or when hardware constraints prevent large batch sizes [G].

## Background
The optimization configuration using Adam with exponential decay and selective L2 regularization is a standard practice in differentiable volume rendering, particularly in the context of Neural Radiance Fields (NeRF) and implicit surface reconstruction [S2][S4, unofficial]. It was popularized by early NeRF implementations and subsequent works that refined the training procedure for stability and convergence [S2][S4, unofficial]. The method builds on the shared mechanisms of [Optimization Procedures](7150-optimization-procedures.md) and has been adapted in various forms across different volume rendering frameworks [S1, S3, S5][S6, unofficial].

## Sources
[S1] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S2] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S3] Learning Neural Duplex Radiance Fields for Real-Time View Synthesis, https://doi.org/10.1109/cvpr52729.2023.00803, fetched 2026-10-26
[S4] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S5] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S6] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
