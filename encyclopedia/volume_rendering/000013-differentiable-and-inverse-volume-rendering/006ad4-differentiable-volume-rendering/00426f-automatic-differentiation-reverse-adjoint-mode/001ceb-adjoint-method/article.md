# Adjoint Method
Also called: Reverse-mode automatic differentiation, Reverse mode differentiation, Backward-mode Automatic Differentiation, Backward-Mode Differentiation, Adjoint Differentiation

## Overview
The Adjoint Method is a reverse-mode automatic differentiation technique that computes the gradient of a scalar loss with respect to input parameters (e.g., volume density, transfer function, camera) by propagating adjoint variables backward through the computational graph [S2][S4, unofficial]. It solves the problem of efficiently computing gradients for high-dimensional parameter spaces in differentiable volume rendering, where the number of parameters far exceeds the number of output pixels [S1][S4, unofficial]. Unlike the Forward Method, which scales with the number of parameters, the Adjoint Method's time complexity is independent of the parameter count, scaling instead with the number of operations in the forward pass [S1][S4, unofficial]. It is preferred for optimizing many parameters (e.g., transfer functions) but requires storing intermediate states or using tricks like the Inversion Trick to manage memory [S2][S4, unofficial].

## How it works
The method consists of two phases: a forward pass to compute the rendering and store necessary intermediate variables, and a backward pass to propagate gradients from the loss to the inputs [S4, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Rendering parameters (step size $\Delta t$, camera $cam$, transfer function $T$, volume density $V$), ray origins and directions, and the adjoint of the output $\hat{x}_{out}$ [S2][S4, unofficial].
*   **Outputs:** Gradients $\hat{\Delta t}, \hat{cam}, \hat{T}, \hat{V}$ with respect to the input parameters [S4, unofficial].

**Data Structures:**
*   **Intermediate State Stack:** During the forward pass, intermediate variables required for the backward pass (e.g., transmittance $T_i$, accumulated color $C_i$, sample positions $\mathbf{x}_i$, densities $d_i$) are stored. In a naive implementation, this scales linearly with the number of steps per ray [S2].
*   **Adjoint Variables:** Scalars or vectors $\hat{x}_i$ initialized to 0, accumulating the derivative of the final output with respect to variable $x_i$ [S2].

**Numbered Steps:**

1.  **Forward Pass:**
    *   Initialize accumulated color $C_0 = 0$ and transmittance $T_0 = 1$ [S2].
    *   For each step $i = 0$ to $N-1$:
        *   March along the ray to compute sample positions $\mathbf{x}_i$ [S2][S4, unofficial].
        *   Interpolate volume density $d_i$ from $V$ at $\mathbf{x}_i$ [S4, unofficial].
        *   Evaluate transfer function $T_i = f_{TF}(d_i)$ to get opacity $\alpha_i$ and color contribution [S4, unofficial].
        *   Update transmittance and accumulated color using front-to-back blending [S2].
        *   Store intermediate values $(\mathbf{x}_i, d_i, T_i, C_i, \alpha_i)$ for the backward pass [S4, unofficial].
    *   Compute Loss $L = f_{loss}(C_N)$ [S4, unofficial].

2.  **Backward Pass:**
    *   Initialize all intermediate adjoint variables to 0 [S4, unofficial].
    *   Initialize the adjoint of the output: $\hat{x}_{out} = 1$ [S2].
    *   Iterate backwards from $i = N-1$ down to 0 [S4, unofficial]:
        *   **Blend Adjoint:** Compute adjoints for color and opacity at step $i$ using the blending derivative:
            $$ \hat{C}_i, \hat{\alpha}_i \text{ += } \left( \frac{\partial f_{blend}}{\partial (C_i, \alpha_i)} \right)^T \hat{C}_{i+1} $$
            [S2][S4, unofficial].
        *   **TF Adjoint:** Compute adjoints for density and TF values:
            $$ \hat{d}_i, \hat{T}_{val} \text{ += } \left( \frac{\partial f_{TF}}{\partial (d_i, T_{val})} \right)^T \hat{\alpha}_i $$
            [S2][S4, unofficial].
        *   **Interpolation Adjoint:** Compute adjoints for position and volume density:
            $$ \hat{\mathbf{x}}_i, \hat{V} \text{ += } \left( \frac{\partial f_{interpolate}}{\partial (\mathbf{x}_i, V)} \right)^T \hat{d}_i $$
            [S2][S4, unofficial].
        *   **Ray Marching Adjoint:** Compute adjoints for ray parameters based on the position update:
            $$ \hat{\mathbf{x}}_o \text{ += } \hat{\mathbf{x}}_i $$
            $$ \hat{\Delta t} \text{ += } i \cdot \mathbf{w}^T \hat{\mathbf{x}}_i $$
            $$ \hat{\mathbf{w}} \text{ += } i \cdot \Delta t \cdot \hat{\mathbf{x}}_i $$
            [S2][S4, unofficial].
    *   **Camera Adjoint:** Compute adjoint for camera parameters:
        $$ \hat{cam} \text{ += } \left( \frac{\partial f_{camera}}{\partial (uv, cam)} \right)^T [\mathbf{x}_o; \mathbf{w}] $$
        [S4, unofficial].
    *   **Parameter Accumulation:** If a parameter is used multiple times, sum the adjoint variables to accumulate the total gradient [S2][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adjoint_dvr_forward_backward(ray_origins, ray_dirs, step_size, volume, tf_func, loss_grad):
    # Forward Pass
    N = 100  # Number of steps per ray
    intermediates = []
    acc_color = 0.0
    transmittance = 1.0
    
    for i in range(N):
        # March along ray
        pos = ray_origins + i * step_size * ray_dirs
        # Interpolate density (simplified linear interpolation)
        density = volume[pos] 
        # Evaluate TF
        alpha, contrib_color = tf_func(density)
        # Store for backward pass
        intermediates.append({
            'pos': pos, 'density': density, 
            'transmittance': transmittance, 
            'alpha': alpha, 'contrib_color': contrib_color
        })
        # Front-to-back blending
        acc_color += transmittance * alpha * contrib_color
        transmittance *= (1.0 - alpha)
        
    # Loss computation (simplified MSE)
    loss = loss_grad * (acc_color - 1.0)
    
    # Backward Pass
    grad_volume = 0.0
    grad_step = 0.0
    grad_origins = 0.0
    grad_dirs = 0.0
    
    # Initialize adjoints
    current_color_adj = loss_grad
    current_transmittance_adj = 0.0
    
    for i in range(N - 1, -1, -1):
        state = intermediates[i]
        pos = state['pos']
        density = state['density']
        T = state['transmittance']
        alpha = state['alpha']
        c_contrib = state['contrib_color']
        
        # 1. Blend Adjoint
        # C_{i+1} = C_i + T_i * alpha_i * c_contrib
        # dC_i += dC_{i+1}
        # dT_i += dC_{i+1} * alpha_i * c_contrib
        # dalpha_i += dC_{i+1} * T_i * c_contrib
        # dc_contrib_i += dC_{i+1} * T_i * alpha_i
        dC_i = current_color_adj
        dT_i = current_color_adj * alpha * c_contrib
        dalpha_i = current_color_adj * T * c_contrib
        dc_contrib_i = current_color_adj * T * alpha
        
        # 2. TF Adjoint
        # density -> (alpha, c_contrib)
        # dalpha_i and dc_contrib_i propagate to density
        grad_density = dalpha_i * 1.0 + dc_contrib_i * 1.0  # Placeholder for actual TF derivatives
        
        # 3. Interpolation Adjoint
        # pos -> density
        dpos = grad_density * 1.0  # Placeholder for interpolation derivative
        grad_volume += grad_density * 1.0  # Accumulate to volume
        
        # 4. Ray Marching Adjoint
        # pos = origin + i * step * dir
        grad_origins += dpos
        grad_step += i * dot(ray_dirs, dpos)
        grad_dirs += i * step_size * dpos
        
        # Update transmittance adjoint for next iteration
        current_transmittance_adj += dT_i
        current_transmittance_adj *= (1.0 - alpha)
        
    return grad_volume, grad_step, grad_origins, grad_dirs
```

**Edge Cases and Pitfalls:**
*   **Memory Consumption:** Storing all intermediate variables scales linearly with the number of steps, which can exceed GPU memory [S2]. Solved by the Inversion Trick or Checkpointing [S2].
*   **Control Flow:** If statements or loops with variable iteration counts require storing the branch taken or the loop count in the stack to ensure correct reverse traversal [S1].
*   **Atomic Conflicts:** Naive accumulation of gradients (e.g., for TF texels) into global memory using atomics causes severe write conflicts and performance degradation (>100x slower) [S4, unofficial]. Requires shared memory aggregation.
*   **Order of Operations:** The backward pass must strictly reverse the forward pass order [S4, unofficial].

## Subtopics

### [Inversion Trick](964-inversion-trick.md)
The Inversion Trick is a memory optimization technique that reduces the memory complexity of the adjoint method from linear to constant with respect to the number of samples per ray. It exploits the mathematical invertibility of the front-to-back blending operation to reconstruct intermediate accumulated colors on-the-fly during the backward pass, trading increased computation for reduced memory usage. Choose this when memory is the bottleneck and recomputation is feasible. [Inversion Trick](964-inversion-trick.md)

### [Gradient Accumulation Strategy](1374-gradient-accumulation-strategy.md)
The Gradient Accumulation Strategy aggregates per-ray adjoint variables into global parameter gradients within the Adjoint Method. It solves the parallel reduction problem in GPU-based volume rendering by using a two-stage hierarchy: first accumulating into per-ray local registers or per-block shared memory to minimize global memory contention, then performing a single atomic reduction per ray or cell. Choose this when optimizing parameters like Transfer Functions to avoid the >100x slowdown of naive global atomics. [Gradient Accumulation Strategy](1374-gradient-accumulation-strategy.md)

### [Autograd Wrapper for Volume Rendering](2158-autograd-wrapper-for-volume-rendering.md)
The Autograd Wrapper for Volume Rendering is a Python module that implements a `torch.autograd.Function` to bridge PyTorch's automatic differentiation engine with low-level C++/CUDA volume rendering kernels. It solves the integration problem by managing the forward pass, saving intermediate state, and dispatching CUDA kernels based on gradient requirements. Choose this for rapid prototyping in PyTorch without writing custom C++ adjoint code. [Autograd Wrapper for Volume Rendering](2158-autograd-wrapper-for-volume-rendering.md)

### [Alpha-to-Weight Computation (Backward)](2383-alpha-to-weight-computation-backward.md)
Computes the gradient of the rendering loss with respect to per-sample alpha values, given gradients with respect to the rendered weights and the final transmittance. It implements the reverse-mode automatic differentiation step for the alpha-to-weight forward pass. Choose this when the rendering pipeline uses weight-based blending instead of direct color blending. [Alpha-to-Weight Computation (Backward)](2383-alpha-to-weight-computation-backward.md)

### [Adjoint Method > Gradient w.r.t Ray Direction](2891-adjoint-method-gradient-w-r-t-ray-direction.md)
This method computes the gradient of the projection weight $P$ with respect to the ray direction $\mathbf{n}$, i.e., $\partial P / \partial n_{idx}$. It accounts for the implicit dependence of the ray entry point $p_a$ on $\mathbf{n}$. Choose this when optimizing camera orientation or ray direction parameters. [Adjoint Method > Gradient w.r.t Ray Direction](2891-adjoint-method-gradient-w-r-t-ray-direction.md)

### [Variance-aware Adaptive Pixel Sampling](6389-variance-aware-adaptive-pixel-sampling.md)
Variance-aware adaptive pixel sampling accelerates gradient-based inverse rendering by dynamically allocating a fixed per-iteration pixel sampling budget based on the estimated variance of loss gradient contributions. Unlike uniform mini-batching, this method accounts for the variance of the differentiable rendering derivative, minimizing the total variance of the gradient estimator. Choose this to reduce gradient noise in inverse rendering optimization. [Variance-aware Adaptive Pixel Sampling](6389-variance-aware-adaptive-pixel-sampling.md)

### [Path Replay Backpropagation](6780-path-replay-backpropagation.md)
Path Replay Backpropagation (PRB) is a constant-memory, reverse-mode differentiable rendering method that computes gradients by replaying primal Monte Carlo paths using their random seeds. Unlike the baseline Adjoint Method which stores the full computation graph, PRB reconstructs paths on the fly, trading the memory cost of graph storage for the computational cost of re-evaluating the primal path. Choose this for path-traced rendering where memory is critical. [Path Replay Backpropagation](6780-path-replay-backpropagation.md)

### [Checkpointing for Reverse-Mode Memory Optimization](8843-checkpointing-for-reverse-mode-memory-optimization.md)
Checkpointing is an optimization for reverse-mode automatic differentiation that reduces memory complexity by storing only a sparse subset of intermediate variables (checkpoints) and recomputing intervening loop segments during the backward pass. It addresses the scalability issue of exhaustive storage by trading increased time complexity for a significantly reduced memory footprint. Choose this when the number of samples is very large and the Inversion Trick is not applicable. [Checkpointing for Reverse-Mode Memory Optimization](8843-checkpointing-for-reverse-mode-memory-optimization.md)

### [Implicit Gradients for Forward LBS](19723-implicit-gradients-for-forward-lbs.md)
This method computes differentiable point samples for volume rendering by solving a root-finding problem via implicit differentiation, allowing gradients to flow through a forward Linear Blend Skinning (LBS) network. It treats the canonical-to-observation mapping as an implicit function defined by a residual equation, computing gradients analytically using the inverse Jacobian of the deformation function while keeping intermediate estimates detached from the computational graph. Choose this when rendering animated volumes with skeletal deformation. [Implicit Gradients for Forward LBS](19723-implicit-gradients-for-forward-lbs.md)

### [Adjoint Backpropagation to Tree Nodes](23348-adjoint-backpropagation-to-tree-nodes.md)
This method computes the gradients of a rendering loss with respect to moment attributes stored in a spatial tree by backpropagating derivatives from the differentiable rendering stage to all tree nodes that contributed to the primal query. It sets itself apart from naive automatic differentiation by decoupling gradient accumulation from gradient propagation, allowing the primal query's spatial pruning to apply to the adjoint computation and avoiding the need to visit all leaves when the primal query terminates early at a cluster node. Choose this when using hierarchical data structures like Octrees or KD-Trees for volume rendering. [Adjoint Backpropagation to Tree Nodes](23348-adjoint-backpropagation-to-tree-nodes.md)

## Operating characteristics
*   **Time Complexity:** The time complexity is the same as the original forward algorithm when there is a single output, regardless of the number of input variables [S1]. It scales with the number of operations in the forward pass [S5].
*   **Memory Complexity:** Naive implementation scales linearly with the number of steps per ray ($O(N)$) due to storing intermediate states [S2]. With the Inversion Trick or Checkpointing, it can be reduced to constant or sub-linear memory [S2].
*   **Measured Performance:** On an RTX 2070, a single forward/backward pass takes ~9.5ms/14.6ms respectively (total 24.1ms) [S2][S4, unofficial]. Forward-immediate takes 21.3ms, while forward-delayed is ~30% slower [S4, unofficial].
*   **Strengths:** Efficient for optimizing a large number of parameters (e.g., Transfer Function, Volume Density) because computational complexity is largely constant in the number of parameters [S4, unofficial]. Computes exact gradients (up to rounding errors) [S4, unofficial].
*   **Limitations:** High memory usage in naive implementations [S2]. Requires reversing the order of operations, making simple operator overloading inapplicable; often requires manual derivation of adjoint code or computation graph recording [S4, unofficial].
*   **When to Use:** Optimizing many parameters (TF, density) [S2][S4, unofficial].
*   **When Not to Use:** Optimizing very few parameters (e.g., camera position) where Forward Mode is faster [S2][S4, unofficial].

## Background
The Adjoint Method (Reverse-mode Automatic Differentiation) originates from the general field of automatic differentiation, where it is known for its efficiency in computing gradients of scalar-valued functions with respect to many inputs [S1, S5]. In the context of volume rendering, it was adapted to handle the specific computational graph of Direct Volume Rendering (DVR), including blending, interpolation, and transfer function evaluation [S2][S4, unofficial]. The method was formalized for DVR in works such as "Differentiable Direct Volume Rendering" (2021) [S2][S4, unofficial], which detailed the adjoint code for the DVR algorithm and introduced optimizations like the Inversion Trick [S2]. It is widely used in differentiable rendering frameworks like Mitsuba 2 (via Enoki) [S1, S2] and PyTorch-based custom CUDA operations [S2][S4, unofficial].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] Differentiable Direct Volume Rendering, https://arxiv.org/abs/2107.12672v1, fetched 2026-10-26
[S3] EVER: Exact Volumetric Ellipsoid Rendering for Real-Time View Synthesis, https://doi.org/10.1109/ICCV51701.2025.00469, fetched 2026-10-27
[S4] (PDF) Differentiable Direct Volume Rendering - ResearchGate, https://www.researchgate.net/publication/353510271_Differentiable_Direct_Volume_Rendering, fetched 2026-10-30 (unofficial)
[S5] Optimizing 3D Scene Reconstruction with Differentiable Ray Tracing, https://doi.org/10.31224/5014, fetched 2026-10-29
[S6] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
[S7] Differentiable Neural Radiosity, https://arxiv.org/abs/2201.13190, fetched 2026-10-29 (unofficial)
