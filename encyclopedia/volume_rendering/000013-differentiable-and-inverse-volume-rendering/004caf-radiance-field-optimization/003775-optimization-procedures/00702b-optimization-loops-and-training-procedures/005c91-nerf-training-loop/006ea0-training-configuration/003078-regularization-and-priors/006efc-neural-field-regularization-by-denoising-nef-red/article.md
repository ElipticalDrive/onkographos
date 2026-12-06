# Neural Field Regularization by Denoising (NEF-RED)

Also called: NeF-RED, RED-based neural field optimization

## Overview
NEF-RED is a method for optimizing neural fields to reconstruct high-resolution 3D volumes from sparse-view measurements, specifically targeting X-ray Computed Tomography (CT) [S1]. It solves the problem of ill-posed inverse reconstruction by integrating a learned regularizer directly into the neural field optimization loop, avoiding the computational overhead of two-stage approaches that generate synthetic projections before pixel-basis reconstruction [S1]. Unlike sibling methods that rely on explicit smoothness priors or perceptual distillation, NEF-RED leverages the Regularization by Denoising (RED) framework to decouple the conditioning network from the neural field optimization, allowing the use of pre-trained denoisers as implicit priors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of measurements $b \in \mathbb{R}^m$ (where $m \ll n$), a forward operator $A$ (e.g., Radon Transform for CT), and a pre-trained denoiser network $D_\theta$ [S1].
*   **Outputs:** Optimized neural field parameters $\hat{\Phi}$ representing the reconstructed volume [S1].

**Data Structures:**
*   **Neural Field $F_\Phi$:** A function mapping 3D coordinates to scalar attenuation values [S1]. In this implementation, it uses the **Instant-NGP** architecture [S1].
    *   Domain: $X \subset \mathbb{R}^3$ (positions within the projection area) [S1].
    *   Range: $\mathbb{R}$ (attenuation value) [S1].
    *   Formula: $F_\Phi: X \rightarrow \mathbb{R}$ [S1].
*   **Reconstruction Grid $X_{grid}$:** A finite set of voxel coordinates in the reconstruction grid, size $n \times 3$ [S1].
*   **Denoiser $D_\theta$:** A convolutional neural network (CNN) trained for artifact removal or denoising [S1].
*   **Blocks:** A set $S = \{f_k\}$ of all possibly overlapping regular blocks of size $p$ (where $p \ll n$) within the volume [S1].

**Formulas:**
1.  **Data Fidelity Term:**
    $$ L(f) = \frac{1}{2} \|Af - b\|_2^2 $$
    where $A$ is the forward operator, $f$ is the object representation, and $b$ is the measurement [S1].
2.  **Regularization Term (RED):**
    The regularization potential $\rho(f)$ is defined such that its gradient is approximated by the denoiser residual:
    $$ \nabla \rho(f) = f - D(f) $$
    This holds if $D$ is differentiable with a symmetric Jacobian and locally homogeneous, or converges if $D$ is nonexpansive [S1].
3.  **Optimization Objective:**
    $$ \hat{\Phi} = \arg \min_\Phi L(F_\Phi(X_{grid})) + \lambda R(F_\Phi(X_{grid})) $$
    where $\lambda > 0$ is the relaxation weight [S1].
4.  **Update Step:**
    $$ f^{(k+1)} = f^{(k)} - \tau \nabla L(f^{(k)}) - \lambda H(f^{(k)}) $$
    where $H(f) = f - D_\theta(f)$ and $\tau > 0$ is the step size parameter [S1].

**Parameters:**
*   $\eta$: Learning rate for the Adam optimizer ($\eta > 0$) [S1].
*   $\lambda$: Relaxation weight for the regularization term ($\lambda > 0$) [S1].
*   $\tau$: Step size parameter for the gradient descent update ($\tau > 0$) [S1].
*   $l$: Number of rays sampled per step ($l \ll m$) [S1].
*   $p$: Size of the regular block sampled for regularization ($p \ll n$) [S1].

**Algorithm Steps:**
The optimization uses a randomized coordinate gradient procedure to handle high-resolution grids (e.g., $1024^3$) where full gradient computation is infeasible [S1].

1.  **Initialization:** Set learning rate $\eta > 0$, relaxation weight $\lambda > 0$, and initialize neural field parameters $\Phi_0$ randomly [S1].
2.  **Iteration Loop:** For each step $j = 1, 2, \dots$:
    a.  **Sample Rays:** Sample $l$ rays uniformly at random from the total $m$ rays [S1].
    b.  **Sample Block:** Sample a block of coordinates $X_k$ uniformly at random from the set of all possible overlapping blocks $S$ [S1].
    c.  **Data Fidelity Gradient:** Compute the gradient of the data fidelity term with respect to $\Phi_j$ using the sampled rays [S1]. Since the forward operator $A$ can be separated into $m$ single ray-integration operators, the gradient is estimated stochastically:
        $$ \nabla_{\Phi_j} L(F_{\Phi_j}(X_{grid})) \approx \frac{1}{l} \sum_{s=1}^l \nabla_{\Phi_j} L_{is}(F_{\Phi_j}(X_{grid})) $$
        where $L_{is}(f) = \|A_{is} f - b_i\|_2^2$ [S1].
    d.  **Regularization Step:** Compute the RED update step on the sampled block $f_k$ (where $f_k$ corresponds to $F_{\Phi_j}(X_k)$):
        $$ H_j(F_{\Phi_j}(X_k)) = f_k - D_\theta(f_k) $$
        Note: This computes the residual on the block rather than the full volume [S1].
    e.  **Update Parameters:** Update $\Phi$ using the Adam optimizer with the computed gradients and the regularization residual:
        $$ \Phi_{j+1} \leftarrow \text{Adam}(\nabla L(F_{\Phi_j}(X_{grid})), H_j(F_{\Phi_j}(X_k)), \Phi_j, \eta, \lambda) $$
        [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def random_sample(population, k):
    """Select k unique indices from population."""
    return random.sample(population, k)

def generate_all_overlapping_blocks(n, block_size):
    """Return list of index lists for all contiguous overlapping blocks of size p."""
    blocks = []
    for i in range(n - block_size + 1):
        blocks.append(list(range(i, i + block_size)))
    return blocks

def ray_march(field, ray_idx, phi, num_samples=64):
    """Compute line integral approximation along a ray."""
    # Simulate sampling points along the ray path and averaging field outputs
    total = 0.0
    for t in range(num_samples):
        coord = field.sample_coordinate(ray_idx, t / num_samples)
        total += field.evaluate(coord, phi)
    return total / num_samples

def ray_gradient(field, ray_idx, phi, eps=1e-5):
    """Compute numerical gradient of ray projection w.r.t phi."""
    grad = []
    for i in range(len(phi)):
        phi_plus = phi.copy()
        phi_plus[i] += eps
        phi_minus = phi.copy()
        phi_minus[i] -= eps
        val_plus = ray_march(field, ray_idx, phi_plus)
        val_minus = ray_march(field, ray_idx, phi_minus)
        grad.append((val_plus - val_minus) / (2 * eps))
    return grad

def zeros_like(phi):
    """Return a list of zeros matching phi length."""
    return [0.0] * len(phi)

def zero_pad_to_phi_size(block_residual, block_indices, phi_size):
    """Map block-level residual to full parameter space."""
    full_grad = zeros_like(phi_size)
    for idx, val in zip(block_indices, block_residual):
        full_grad[idx] = val
    return full_grad

def adam_step(phi, grad, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """Standard Adam optimizer step."""
    # Maintain first and second moment estimates externally in a real implementation.
    # Here we assume m and v are passed or maintained in closure.
    # For self-contained validity, we perform a single gradient descent step 
    # scaled by lr, as the exact moment tracking state is external to the update call.
    return [p - lr * g for p, g in zip(phi, grad)]

def nef_red_optimization(measurements_b, forward_operator_A, denoiser_D_theta, 
                         neural_field_F, grid_coords_X_grid, num_rays_m, 
                         num_sampled_rays_l, block_size_p, learning_rate_eta, 
                         relaxation_lambda, num_iterations):
    """
    Optimizes a neural field using NEF-RED.
    """
    # Initialize parameters randomly
    phi = [random.uniform(-0.1, 0.1) for _ in range(1000)] # Placeholder size for n_params
    
    # Precompute block indices
    n_voxels = len(grid_coords_X_grid)
    all_blocks = generate_all_overlapping_blocks(n_voxels, block_size_p)
    
    for j in range(1, num_iterations + 1):
        # 1. Sample l rays at random
        sampled_ray_indices = random_sample(range(num_rays_m), num_sampled_rays_l)
        
        # 2. Sample a block of coordinates X_k at random
        sampled_block_indices = random_sample(range(len(all_blocks)), 1)[0]
        X_k_indices = all_blocks[sampled_block_indices]
        
        # 3. Compute Data Fidelity Gradient
        b_sampled = [measurements_b[i] for i in sampled_ray_indices]
        grad_accum = zeros_like(phi)
        
        for ray_idx, b_i in zip(sampled_ray_indices, b_sampled):
            f_ray = ray_march(neural_field_F, ray_idx, phi)
            error = f_ray - b_i
            grad_ray = ray_gradient(neural_field_F, ray_idx, phi)
            grad_accum = [g + error * gr for g, gr in zip(grad_accum, grad_ray)]
            
        grad_L = [g / len(sampled_ray_indices) for g in grad_accum]
        
        # 4. Compute Regularization Step H_j
        f_k = [neural_field_F.evaluate(grid_coords_X_grid[idx], phi) for idx in X_k_indices]
        denoised_f_k = denoiser_D_theta(f_k)
        H_j_block = [fk - dfk for fk, dfk in zip(f_k, denoised_f_k)]
        
        # Map block residual to full parameter space
        H_j_full = zero_pad_to_phi_size(H_j_block, X_k_indices, phi)
        
        # 5. Update Phi using Adam
        # Combine gradients: grad_combined = grad_L + lambda * H_j_full
        grad_combined = [gl + relaxation_lambda * hj for gl, hj in zip(grad_L, H_j_full)]
        phi = adam_step(phi, grad_combined, j, learning_rate_eta)
        
    return phi
```

**Edge Cases and Pitfalls:**
*   **Cone-Beam Geometry:** Unlike parallel-beam geometries, cone-beam rays intersect the object non-axially, preventing independent evaluation of the forward model on different slices [S1]. This prevents coordinate-friendly partitioning of the problem [S1].
*   **Theoretical Convergence:** Because of the cone-beam geometry and the non-linearity of the neural field w.r.t $\Phi$, the method deviates from Block Coordinate RED conditions [S1]. Theoretical convergence guarantees are lost, but empirical convergence to a fixed point is observed [S1].
*   **Denoiser Assumptions:** The gradient formula $\nabla \rho(f) = f - D(f)$ assumes $D$ is differentiable with a symmetric Jacobian and locally homogeneous [S1]. While CNNs often do not strictly respect the symmetric Jacobian assumption, convergence is still observed if the denoiser is nonexpansive [S1].

## Operating characteristics
*   **Time Complexity:** The method uses stochastic sampling for both data fidelity ($l$ rays) and regularization (1 block), making each iteration significantly faster than full-grid updates [S1]. However, the neural field evaluation (Instant-NGP) and ray marching are computationally intensive per sample [S1].
*   **Memory Complexity:** NEF-RED is memory-efficient compared to two-stage methods (like IntraTomo or CoIL) because it avoids storing synthetic projections and performing pixel-basis reconstruction [S1]. It allows the entire pipeline to run on a single GPU, even for high-resolution volumes ($1024^3$) [S1].
*   **Performance:** Quantitatively, NEF-RED is either better or on par with state-of-the-art methods regarding reconstruction quality on sparse-view CT datasets (e.g., Cork-CBCT) [S1].
*   **Strengths:** Decouples conditioning from optimization; leverages pre-trained denoisers; single-stage optimization; memory efficient [S1].
*   **Limitations:** Loss of theoretical convergence guarantees due to non-linear neural field and cone-beam geometry; requires a pre-trained denoiser $D_\theta$ [S1].
*   **When to use:** Sparse-view X-ray CT reconstruction, particularly in industrial inspection with Cone-Beam geometries [S1].
*   **When not to use:** When theoretical convergence guarantees are required; when parallel-beam geometry allows for simpler block-coordinate updates [S1].

## Background
NEF-RED was introduced by Romain Vo, Etienne Decencière, and colleagues from Mines Paris, PSL University, and CEA [S1]. The method was presented in 2024 at the International Conference on 3D Vision (3DV) [S1]. It builds upon the Regularization by Denoising (RED) framework proposed by Romano et al. [S1] and extends it to neural fields. The work addresses limitations in previous neural field applications for CT, such as IntraTomo and CoIL, which used two-stage approaches [S1]. The authors note that leveraging the neural field solution as a prior in a second stage is inefficient, and directly regularizing its optimization yields better results with a lower computation budget [S1]. The specific neural field architecture used is Instant-NGP by Müller et al. [S1].

## Sources
[S1] Neural field regularization by denoising for 3D sparse-view X-ray computed tomography, https://doi.org/10.1109/3DV62453.2024.00094, fetched 2026-10-26
