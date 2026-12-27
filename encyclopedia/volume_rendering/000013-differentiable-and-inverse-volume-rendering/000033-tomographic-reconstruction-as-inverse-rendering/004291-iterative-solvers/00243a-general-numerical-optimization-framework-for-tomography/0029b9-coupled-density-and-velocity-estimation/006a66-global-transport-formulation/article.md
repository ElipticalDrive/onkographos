# Global Transport Formulation

Also called: Advection-based Density Optimization, Single Initial Density State Optimization

## Overview
Global Transport Formulation is a tomographic reconstruction method that optimizes for a single initial density state $\rho_0$ and a velocity sequence $\{u_0, \dots, u_{F-1}\}$, rather than optimizing density $\rho_t$ at every time step individually [S1]. This approach enforces correct transport over the entire fluid flow trajectory, addressing the ill-posed nature of sparse-view tomography by leveraging physical priors [S1]. It sets itself apart from methods that treat density frames independently or use local temporal constraints by propagating gradients through the full advection chain, ensuring global consistency in the reconstructed motion [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $F$ calibrated input views $I_c^t$ for time steps $t \in \{0, \dots, F-1\}$, where $c \in C$ represents the camera indices [S1].
*   **Outputs:** An initial density field $\rho_0$ and a sequence of velocity fields $\{u_0, \dots, u_{F-1}\}$ [S1].

**Data Structures:**
*   $\rho_t$: Dense Eulerian grid representing density at time $t$.
*   $u_t$: Dense Eulerian grid representing velocity at time $t$.
*   $A(\rho, u)$: The differentiable advection operator that transports density $\rho$ by velocity $u$ [S1].

**Method Steps:**
1.  **State Definition:** The density state $\rho_t$ at any time $t$ is computed by iteratively applying the advection operator $A$ starting from $\rho_0$:
    $$ \rho_t := A_t(\rho_0) = A(A(\dots A(\rho_0, u_0), u_1) \dots , u_{t-1}) $$
    This defines a composite function where $\rho_t$ depends on $\rho_0$ and all preceding velocities $u_0, \dots, u_{t-1}$ [S1].

2.  **Loss Calculation:** A per-frame loss $L_\rho(\rho_t)$ is computed for each frame $t$ by comparing the rendered view of $\rho_t$ against the target image $I_c^t$ [S1].

3.  **Gradient Accumulation (Global Transport):** The gradient with respect to the initial density $\nabla_{\rho_0}^A$ is computed by back-propagating the loss gradients through the entire advection chain. The total gradient is the sum of derivatives of the composite loss over all frames:
    $$ \nabla_{\rho_0}^A = \sum_{t=0}^{F-1} \frac{\partial L_\rho(\rho_t)}{\partial \rho_0} = \sum_{t=0}^{F-1} \frac{\partial A_t(\rho_0)}{\partial \rho_0} \frac{\partial L_\rho(A_t(\rho_0))}{\partial A_t(\rho_0)} $$
    The term $\frac{\partial A_t(\rho_0)}{\partial \rho_0}$ represents the chain of Jacobians from the advection steps [S1].

4.  **Gradient Smoothing (EMA):** To prevent less defined structures and smoother motion artifacts, the raw back-propagated gradients are accumulated using an Exponential Moving Average (EMA) with decay factor $\beta$ [S1]. The update rule for the accumulated gradient $\nabla_{\rho_t}^A$ at step $t$ is:
    $$ \nabla_{\rho_t}^A = (1 - \beta)\nabla_{\rho_t} + \beta \frac{\partial A(\rho_t, u_t)}{\partial \rho_t} \nabla_{\rho_{t+1}}^A $$
    where $\nabla_{\rho_t} = \frac{\partial L_\rho(\rho_t)}{\partial \rho_t}$ is the per-frame gradient [S1]. The base case is $\nabla_{\rho_{F-1}}^A = \nabla_{\rho_{F-1}}$ [S1].

5.  **Velocity Gradient:** Velocities $u_t$ also receive gradients $\nabla_{u_t}^A$ from the back-propagation through density advection:
    $$ \nabla_{u_t}^A = \sum_{i=t}^{F-1} \frac{\partial L_\rho(\rho_i)}{\partial u_t} = \sum_{i=t}^{F-1} \frac{\partial A_i(\rho_0)}{\partial u_t} \nabla_{\rho_i}^A $$
    These gradients are **not** back-propagated further through velocity self-advection [S1].

6.  **Update:** The parameters $\rho_0$ and $u_t$ are updated using the accumulated gradients [S1].

**Parameters:**
*   $\beta$: Decay factor for the EMA used to accumulate gradients. Typical values are not explicitly given in the sources, but the use of EMA is critical for structure definition [S1].

**Pitfalls:**
*   Using raw back-propagated gradients without EMA leads to less defined structures and noisy motion [S1].
*   The method requires an initial velocity sequence to create $A_t(\rho_0)$. This is typically acquired from a pre-optimization pass [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def global_transport_optimization(target_images, cameras, num_frames, beta, learning_rate):
    # Initialize parameters [G]
    rho_0 = zeros_like(initial_guess)
    u = [zeros_like(initial_guess) for _ in range(num_frames)]

    # Forward pass: compute density sequence rho_t = A_t(rho_0)
    rho_seq = [None] * num_frames
    rho_seq[0] = rho_0
    for t in range(1, num_frames):
        rho_seq[t] = advection(rho_seq[t-1], u[t-1])

    # Backward pass: accumulate gradients
    grad_rho_0 = zeros_like(rho_0)
    grad_accum = zeros_like(rho_0) # Holds EMA accumulated gradient

    for t in range(num_frames - 1, -1, -1):
        # Per-frame loss gradient dL_rho(rho_t)/d_rho_t
        grad_per_frame = compute_loss_gradient(rho_seq[t], target_images[t], cameras)

        # EMA update for gradient flowing back to rho_{t-1}
        # Base case at last frame: grad_accum = grad_per_frame
        if t == num_frames - 1:
            grad_accum = grad_per_frame
        else:
            # Jacobian-vector product: (dA_t/d_rho_t)^T @ grad_accum
            jvp_advection = jacobian_vector_product_advection(rho_seq[t], u[t], grad_accum)
            grad_accum = (1 - beta) * grad_per_frame + beta * jvp_advection

        # Accumulate gradient for rho_0: sum of (dA_t/d_rho_0)^T @ grad_accum
        jvp_chain = jacobian_vector_product_chain(rho_seq, u, t, grad_accum)
        grad_rho_0 += jvp_chain

        # Velocity gradient: sum_{i=t}^{num_frames-1} (dA_i/d_u_t)^T @ (dL_rho(rho_i)/d_rho_i)
        grad_u_t = zeros_like(u[t])
        for i in range(t, num_frames):
            # Compute per-frame gradient at step i
            grad_rho_i = compute_loss_gradient(rho_seq[i], target_images[i], cameras)
            # Jacobian-vector product through advection chain from i down to t
            jvp_velocity = jacobian_vector_product_velocity(rho_seq, u, t, i, grad_rho_i)
            grad_u_t += jvp_velocity

        # Parameter update
        rho_0 -= learning_rate * grad_rho_0
        u[t] -= learning_rate * grad_u_t

    # Helper definitions [G]
    def advection(rho_in, vel):
        # Standard differentiable semi-Lagrangian advection
        return interpolate_and_advect(rho_in, vel)

    def compute_loss_gradient(rho, target, cam):
        # Render rho with cam, compare to target, return dL/d_rho
        return render_and_backprop(rho, target, cam)

    def jacobian_vector_product_advection(rho_in, vel, vec):
        # Computes (dA/d_rho_in)^T @ vec using standard AD or explicit linearization
        return vec_advection_jvp(rho_in, vel, vec)

    def jacobian_vector_product_chain(rho_seq, u, t, vec):
        # Computes (dA_t/d_rho_0)^T @ vec by chaining JVPs from 0 to t-1
        current_vec = vec
        for k in range(t - 1, -1, -1):
            current_vec = jacobian_vector_product_advection(rho_seq[k], u[k], current_vec)
        return current_vec

    def jacobian_vector_product_velocity(rho_seq, u, t, i, vec):
        # Computes (dA_i/d_u_t)^T @ vec by backpropagating from i down to t
        current_vec = vec
        for k in range(i - 1, t - 1, -1):
            current_vec = jacobian_vector_product_advection(rho_seq[k], u[k], current_vec)
        # Finally apply derivative w.r.t u_t at step t
        return jacobian_vector_product_velocity_at_step(rho_seq[t], u[t], current_vec)

    def jacobian_vector_product_velocity_at_step(rho_in, vel, vec):
        # Computes (dA/d_vel)^T @ vec
        return vec_velocity_jvp(rho_in, vel, vec)
```

## Subtopics

### Pre-Optimization Pass
A single forward pass to obtain an initial density sequence $\tilde{\rho}$ and velocity sequence $u$ for global transport optimization, using tomography without transport constraints [S1]. The density $\tilde{\rho}$ is computed via tomography using $L_{tar}$ and visual hull $H$ without transport constraints [S1]. Velocities $u_t$ are optimized using $\tilde{\rho}_t$ and $\tilde{\rho}_{t+1}$ via density transport loss $L_A(\rho)$ and divergence loss $L_{div}$ [S1]. To improve temporal coherence, frames are initialized from the transported previous frame: $\tilde{\rho}_t := A(\tilde{\rho}_{t-1}, A(u_{t-2}))$ and $u_t := A(u_{t-1}, u_{t-1})$, with initial velocity $u_0$ constructed using a multi-scale scheme [S1]. The initial density sequence $\tilde{\rho}$ is discarded when global transport constraints are introduced [S1].

## Operating characteristics
*   **Complexity:** The method requires iterative gradient updates calculated from loss functions and propagated through the full sequence [S1].
*   **Performance:** The method was evaluated on a fluid flow simulation with resolution $128 \times 196 \times 128$, 120 frames, and 5 viewpoints spread over a 120 degree arc [S1].
*   **Strengths:** Enforces correct transport over the entire fluid flow trajectory, leading to better-defined structures and smoother motion compared to methods using raw back-propagated gradients [S1].
*   **Limitations:** Requires an initial velocity sequence, which is obtained from a pre-optimization pass [S1]. The global transport formulation may be sensitive to the initial guess and the choice of the decay factor $\beta$ [S1].

## Background
The Global Transport Formulation was proposed by Aleksandra Franz, Barbara Solenthaler, and Nils Thuerey in the paper "Global Transport for Fluid Reconstruction with Learned Self-Supervision" [S1]. It was presented at CVPR 2021 [S1]. The method addresses the challenge of reconstructing fluid motion from sparse-view input sequences by leveraging self-supervision and physical priors [S1].

## Sources
[S1] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
