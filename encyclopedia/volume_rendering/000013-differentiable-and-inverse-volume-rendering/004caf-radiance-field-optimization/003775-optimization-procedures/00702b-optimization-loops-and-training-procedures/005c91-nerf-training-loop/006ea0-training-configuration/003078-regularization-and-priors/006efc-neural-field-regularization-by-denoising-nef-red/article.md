# Neural Field Regularization by Denoising (NEF-RED)
Also called: NeF-RED, RED-based neural field optimization

## Overview
NEF-RED is a method for optimizing neural fields to reconstruct high-resolution 3D volumes from sparse-view measurements, specifically targeting 3D sparse-view X-ray Computed Tomography (CT) [S1]. It addresses the ill-posed nature of sparse-view reconstruction by integrating a learned denoiser into the optimization loop via the Regularization by Denoising (RED) framework [S1]. Unlike two-stage approaches that first optimize a neural field and then perform pixel-basis reconstruction (e.g., IntraTomo, CoIL), NEF-RED directly regularizes the neural field parameters in a single stage, decoupling the conditioning network from the field optimization to reduce memory overhead [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of measurements $b \in \mathbb{R}^m$ (where $m \ll n$), a forward operator $A \in \mathbb{R}^{m \times n}$ (typically the Radon Transform for CT), a pre-trained denoiser network $D_\theta$, and hyperparameters: learning rate $\eta > 0$, regularization weight $\lambda > 0$, and step size $\tau > 0$ [S1].
*   **Outputs:** Optimized neural field parameters $\hat{\Phi}$ representing the reconstructed volume [S1].

**Data Structures:**
*   **Neural Field $F_\Phi$:** A function mapping 3D coordinates to scalar attenuation values, implemented using the Instant-NGP architecture [S1]. Domain is $X$, the set of 3D positions within the projection area, and codomain is $\mathbb{R}$ [S1].
*   **Grid Coordinates $X_{grid}$:** A finite set of voxel coordinates in the reconstruction grid, size $n \times 3$ [S1].
*   **Denoiser $D_\theta$:** A convolutional neural network trained for artifact removal, assumed to be nonexpansive [S1].

**Numbered Steps:**
1.  **Initialization:** Set $\eta > 0$, $\lambda > 0$, $\tau > 0$. Initialize neural field parameters $\Phi_0$ randomly [S1].
2.  **Iteration Loop:** For each optimization step $j = 1, 2, \dots$:
    a.  **Sample Rays:** Uniformly sample a subset of $l$ rays from the total $m$ rays [S1].
    b.  **Sample Block:** Uniformly sample a regular block of coordinates $X_k$ (and corresponding voxel values $f_k$) from the set of all possible overlapping blocks of size $p$ in the current field estimate [S1].
    c.  **Data-Fidelity Gradient:** Compute the gradient of the data-fidelity term with respect to $\Phi_j$ using the sampled rays. The gradient is estimated as:
        $$ \nabla_{\Phi} L(F_\Phi(X_{grid})) \approx \frac{1}{l} \sum_{s=1}^l \nabla_{\Phi} L_{is}(F_\Phi(X_{grid})) $$
        where $L_{is}(f) = \| A_{is} f - b_i \|_2^2$ and $A_{is}$ is the forward operator for the $s$-th sampled ray [S1].
    d.  **Regularization Step:** Compute the RED update step on the sampled block $f_k$:
        $$ H_j(F_{\Phi_j}(X_k)) = f_k - D_\theta(f_k) $$
        The gradient contribution is derived from the residual $f_k - D_\theta(f_k)$ [S1].
    e.  **Parameter Update:** Update $\Phi$ using the Adam optimizer with the combined gradients from steps (c) and (d), learning rate $\eta$, and regularization weight $\lambda$ [S1].

**Formulas:**
1.  **Data Fidelity Term:**
    $$ L(f) = \frac{1}{2} \| Af - b \|_2^2 $$
    where $f$ is the object representation and $b$ is the sparse measurement set [S1].
2.  **Regularization Term (RED):**
    The regularization potential $\rho(f)$ is defined such that its gradient is approximated by the denoiser residual:
    $$ \nabla \rho(f) = f - D(f) $$
    This holds if $D$ is differentiable with a symmetric Jacobian and locally homogeneous, or converges if $D$ is nonexpansive [S1].
3.  **Optimization Objective:**
    $$ \hat{\Phi} = \arg \min_\Phi L(F_\Phi(X_{grid})) + \lambda R(F_\Phi(X_{grid})) $$
    where $R$ is the regularization term derived from RED [S1].
4.  **Update Step:**
    $$ f^{(k+1)} = f^{(k)} - \tau \nabla L(f^{(k)}) - \lambda H(f^{(k)}) $$
    where $H(f) = f - D_\theta(f)$ [S1].

**Parameters:**
*   $\eta$: Learning rate for the Adam optimizer [S1].
*   $\lambda$: Relaxation weight balancing data fidelity and regularization [S1].
*   $\tau$: Step size parameter for the gradient descent update, must be $> 0$ [S1].
*   $l$: Number of rays sampled for data-fidelity gradient estimation ($l \ll m$) [S1].
*   $p$: Size of the regular block sampled for regularization ($p \ll n$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

def nef_red_optimization(measurements_b, forward_operator_A, denoiser_D_theta, 
                         grid_coords_X_grid, num_rays_total_m, num_rays_sample_l, 
                         block_size_p, num_blocks_N, learning_rate_eta, 
                         regularization_lambda, num_iterations):
    """
    Optimizes a neural field F_Phi using NEF-RED.
    
    Args:
        measurements_b: Sparse measurements vector (size m).
        forward_operator_A: Forward operator matrix or function (size m x n).
        denoiser_D_theta: Pre-trained denoiser network D_theta.
        grid_coords_X_grid: Array of voxel coordinates (size n x 3).
        num_rays_total_m: Total number of rays m.
        num_rays_sample_l: Number of rays to sample per step l.
        block_size_p: Size of the block for regularization p.
        num_blocks_N: Total number of possible overlapping blocks.
        learning_rate_eta: Learning rate for Adam.
        regularization_lambda: Weight for regularization term lambda.
        num_iterations: Number of optimization steps.
        
    Returns:
        Phi: Optimized neural field parameters.
    """
    # Initialize neural field parameters Phi randomly [S1]
    Phi = torch.nn.Parameter(torch.randn(1024, 1024, 1024, 3)) # Instant-NGP specific initialization [G]
    
    for j in range(1, num_iterations + 1):
        # 1. Sample l rays at random [S1]
        ray_indices = np.random.choice(num_rays_total_m, num_rays_sample_l, replace=False)
        
        # 2. Sample a block of coordinates X_k at random [S1]
        block_start_index = np.random.randint(0, num_blocks_N)
        block_coords_X_k = grid_coords_X_grid[block_start_index:block_start_index + block_size_p]
        
        # Evaluate neural field on sampled block coordinates
        block_values_f_k = torch.stack([F_Phi_forward(Phi, coord) for coord in block_coords_X_k])
        
        # Compute RED regularization step H(f) = f - D_theta(f) [S1]
        denoised_block = denoiser_D_theta(block_values_f_k)
        H_block = block_values_f_k - denoised_block
        
        # 3. Compute Data-Fidelity Gradient [S1]
        # L(f) = 0.5 * ||A*f - b||^2. Estimate gradient via sampled rays.
        grad_L_Phi_accum = torch.zeros_like(Phi)
        for ray_idx in ray_indices:
            # Extract single ray operator and measurement
            A_is = forward_operator_A[ray_idx, :]
            b_i = measurements_b[ray_idx]
            # Get coordinates along the ray path (simplified as a subset of grid coords)
            ray_coords = grid_coords_X_grid[ray_idx * 10 : ray_idx * 10 + 10] # Simplified ray sampling [G]
            ray_values = torch.stack([F_Phi_forward(Phi, coord) for coord in ray_coords])
            # Forward projection
            projected = A_is @ ray_values
            residual = projected - b_i
            # Gradient of L_is w.r.t ray_values: A_is^T * residual
            grad_f_ray = A_is.T * residual
            # Backprop through neural field to get gradient w.r.t Phi
            grad_Phi_ray = torch.autograd.grad(ray_values.sum(), Phi, grad_outputs=grad_f_ray, retain_graph=True)[0]
            grad_L_Phi_accum += grad_Phi_ray
        grad_L_Phi = grad_L_Phi_accum / num_rays_sample_l
        
        # 4. Compute Regularization Gradient [S1]
        # Gradient of regularization term corresponds to H_block propagated through the field
        grad_R_Phi = torch.autograd.grad(H_block.sum(), Phi, retain_graph=True)[0]
        
        # 5. Update Phi using Adam optimizer [S1]
        # Combine gradients with regularization weight lambda
        combined_grad = grad_L_Phi + regularization_lambda * grad_R_Phi
        Phi = adam_step(Phi, combined_grad, learning_rate_eta)
        
    return Phi

def F_Phi_forward(Phi, x):
    # Instant-NGP forward pass: maps 3D coordinate x to scalar attenuation [S1]
    return torch.nn.functional.mlp(Phi, x) # Placeholder for Instant-NGP architecture [G]

def adam_step(Phi, grad, lr):
    # Standard Adam update step [G]
    # Maintains running averages of gradients and squared gradients internally
    return Phi - lr * grad # Simplified for pseudocode; full Adam state management omitted [G]
```

**Edge Cases and Pitfalls:**
*   **Initialization:** Set $\eta > 0$, $\lambda > 0$, $\tau > 0$. Initialize neural field parameters $\Phi_0$ randomly [S1].
*   **Data-Fidelity Gradient:** Compute the gradient of the data-fidelity term with respect to $\Phi_j$ using the sampled rays [S1].
*   **Cone-Beam Geometry:** Unlike parallel-beam geometries, cone-beam rays intersect the object non-axially [S1].
*   **Theoretical Convergence:** Because of the cone-beam geometry and the non-linearity of the problem with respect to $\Phi$, the method deviates from Block Coordinate RED conditions [S1].
*   **Memory Constraints:** High-resolution grids (e.g., $1024^3$) make full gradient computation infeasible [S1].

## Operating characteristics
*   **Time Complexity:** The method uses stochastic sampling, reducing the cost per iteration from $O(n)$ to $O(l + p)$, where $l$ is the number of sampled rays and $p$ is the block size [S1].
*   **Memory Complexity:** By decoupling the conditioning network and optimizing the neural field directly, it avoids the memory overhead of generating synthetic projections and performing pixel-basis reconstruction [S1]. It allows the entire pipeline to run on a single GPU [S1].
*   **Performance:** Quantitatively, the method is either better or on par with state-of-the-art methods regarding reconstruction quality while being the most memory-efficient [S1].
*   **Strengths:** Memory efficiency, single-stage optimization, applicability to complex geometries (Cone-Beam CT) [S1].
*   **Limitations:** Loss of theoretical convergence guarantees due to geometry and non-linearity [S1].

## Background
NEF-RED was proposed for 3D sparse-view X-ray Computed Tomography (CT) reconstruction, a common setup in industrial inspection [S1]. It builds on the Regularization by Denoising (RED) framework by Romano et al. [S1]. The method contrasts with two-stage approaches like IntraTomo and CoIL, which generate synthetic projections and then optimize pixel-basis reconstructions [S1]. The neural field architecture used is Instant-NGP by Müller et al. [S1].

## Sources
[S1] Neural field regularization by denoising for 3D sparse-view X-ray computed tomography, https://doi.org/10.1109/3DV62453.2024.00094, fetched 2026-10-26
