# Iterative Solvers

Also called: Conjugate Gradient on the Normal Equations, Landweber, Landweber Iteration, Landweber Iteration Solver

## Overview
Iterative solvers are numerical optimization methods used in tomographic reconstruction to solve the inverse problem by refining a volume estimate through repeated forward and back-projection operations [S1, unofficial]. They differ from direct analytical methods like Filtered Back Projection by iteratively minimizing the discrepancy between measured sinograms and simulated projections [S1, unofficial].

## How it works
The core mechanism involves an optimization loop that updates the volume estimate to minimize the discrepancy between the measured sinogram $p$ and the simulated projection $\hat{p} = \mathcal{P}(x)$ [G]. The gradient of the loss with respect to the volume is computed via the chain rule as $\frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right)$ [G].

### Data Structures
*   **Volume ($x$):** A 3D tensor (or batch of 3D tensors) representing the voxel densities. Shape: $(N, D, H, W)$ or $(D, H, W)$ where $N$ is batch size.
*   **Sinogram ($p$):** A 2D tensor representing the projection data. Shape: $(N, N_{angles}, N_{detectors})$ or $(N_{angles}, N_{detectors})$.
*   **Radon Object:** An object encapsulating the geometry (angles, detector count, beam type) and providing methods for `forward` and `backprojection` [S1, unofficial].

### Algorithms

#### Landweber Iteration
Landweber iteration is a gradient descent method applied to the least-squares problem [G]. It updates the volume estimate by moving in the direction of the negative gradient of the residual norm [G].

**Parameters:**
*   $\alpha$: Step size (learning rate). Scaled by 0.95 relative to the power iteration estimate to ensure stability [S1, unofficial].
*   $K$: Iteration count.

**Steps:**
1.  Initialize solution guess $x_0$ to zeros with the same shape as the input volume [S1, unofficial].
2.  Estimate step size $\alpha$ using power iteration on the projection operator [S1, unofficial].
3.  For $k = 0$ to $K-1$:
    a. Compute forward projection: $\hat{p}_k = \mathcal{P}(x_k)$ [G].
    b. Compute residual: $r_k = p - \hat{p}_k$ [G].
    c. Compute back-projection of residual: $g_k = \mathcal{P}^T(r_k)$ [G].
    d. Update volume: $x_{k+1} = x_k + \alpha g_k$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def landweber_iteration(radon, sinogram, max_iterations, device):
    # 1. Initialize guess to zeros
    guess = zeros_like(radon.volume_shape, device=device)
    
    # 2. Estimate step size alpha using power iteration
    alpha = radon.estimate_alpha(num_power_iterations=512, device=device) * 0.95
    
    # 3. Iterative update
    for i in range(max_iterations):
        # Forward projection
        projected = radon.forward(guess)
        
        # Residual
        residual = sinogram - projected
        
        # Back-projection (Adjoint)
        gradient = radon.backprojection(residual)
        
        # Update
        guess = guess + alpha * gradient
        
    return guess
```

#### Conjugate Gradient on the Normal Equations (CGNE)
CGNE solves the normal equations $A^T A x = A^T b$ using the Conjugate Gradient method [G]. It converges faster than Landweber for well-conditioned systems but does not guarantee non-negativity of the solution [S2, unofficial].

**Parameters:**
*   $max\_iter$: Maximum number of iterations.

**Steps:**
1.  Initialize solution guess $x_0$ to zeros [S1, unofficial].
2.  Run the conjugate gradient solver on the normal equations using the Radon object, initial guess, sinogram, and maximum iteration count (e.g., 500) [S1, unofficial].
3.  The internal solver follows standard conjugate gradient mechanics on the normal equations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cgne_solver(radon, sinogram, max_iter, device):
    # 1. Initialize guess to zeros
    guess = zeros_like(radon.volume_shape, device=device)
    
    # 2. Initial residual and gradient
    residual = sinogram - radon.forward(guess)
    gradient = radon.backprojection(residual)
    
    # 3. Initial search direction
    direction = gradient.clone()
    
    # 4. Precompute g^T g for the first step
    g_dot_g = sum(gradient * gradient)
    
    for i in range(max_iter):
        # z = P^T(P(direction))
        projected_direction = radon.forward(direction)
        z = radon.backprojection(projected_direction)
        
        # alpha = (g^T g) / (direction^T z)
        direction_dot_z = sum(direction * z)
        alpha = g_dot_g / direction_dot_z
        
        # x = x + alpha * direction
        guess = guess + alpha * direction
        
        # r = r - alpha * P(direction)
        residual = residual - alpha * projected_direction
        
        # g_new = P^T(r)
        new_gradient = radon.backprojection(residual)
        
        # new_g_dot_g
        new_g_dot_g = sum(new_gradient * new_gradient)
        
        # beta = (g_new^T g_new) / (g^T g)
        beta = new_g_dot_g / g_dot_g
        
        # direction = g_new + beta * direction
        direction = new_gradient + beta * direction
        
        # Update g_dot_g for next iteration
        g_dot_g = new_g_dot_g
        
    return guess
```

### Edge Cases and Pitfalls
*   **Step Size Selection:** In Landweber, an $\alpha$ that is too large causes divergence, while one that is too small causes slow convergence [S1, unofficial].
*   **Non-negativity:** CGNE does not enforce non-negativity constraints on voxel values [S2, unofficial].
*   **Precision:** Half-precision (16-bit) arithmetic can be used for speedups but may introduce numerical instability in the conjugate gradient updates if not monitored [S1, unofficial].
*   **Batch Processing:** All solvers support batch processing, allowing parallel execution of multiple reconstructions on GPU [S1, unofficial].

## Subtopics

### [SIRT (Simultaneous Iterative Reconstruction Technique)](3101-sirt-simultaneous-iterative-reconstruction-technique.md)
Updates volume simultaneously for all rays in a subset, normalizing by ray count to reduce streak artifacts. Preferred over CG for sparse-view settings due to better convergence in matrix-free implementations.

### [General Numerical Optimization Framework for Tomography](3251-general-numerical-optimization-framework-for-tomography.md)
Decouples optimization into proximal operators, allowing flexible incorporation of complex regularizers (e.g., TV) and physics-based priors.

### [Algebraic Reconstruction Technique (ART)](6944-algebraic-reconstruction-technique-art.md)
A "row-action" method that processes one projection line at a time. Economical in computation time per iteration but slower to converge than simultaneous methods.

### [Iterative Reconstruction (SIRT via Autodiff)](12326-iterative-reconstruction-sirt-via-autodiff.md)
Uses automatic differentiation to replace explicit matrix-vector multiplication with a differentiable forward projector, enabling standard optimizers like Adam.

### [Iterative Algebraic Reconstruction (LSQR)](15872-iterative-algebraic-reconstruction-lsqr.md)
Solves large-scale sparse systems using LSQR, suitable for 3D helical cone-beam CT where explicit matrix storage is infeasible.

### [SMART-RECON](18230-smart-recon.md)
Jointly reconstructs all image frames using a nuclear norm regularizer on spatiotemporal data to handle limited-view artifacts in time-resolved CT.

### [Expectation-Maximization (EM) Update](18232-expectation-maximization-em-update.md)
Maximizes likelihood under Poisson noise assumptions. Guarantees non-negativity but suffers from slow convergence and noise amplification.

### [Jacobi Iterative Solver for Thermal Tomography](18867-jacobi-iterative-solver-for-thermal-tomography.md)
Solves linear systems from implicit Euler discretization of heat equations, enabling gradient computation via adjoint methods in differentiable physics.

### [Iterative Reconstruction Methods](19988-iterative-reconstruction-methods.md)
General category solving inverse problems by refining estimates to reduce projection discrepancy, chosen for noisy/incomplete data.

### [Conjugate Gradient (CG)](19997-conjugate-gradient-cg.md)
Minimizes quadratic error functional. Faster than EM but does not guarantee positivity.

### [NCP Stopping Rule](22455-ncp-stopping-rule.md)
Termination criterion that halts reconstruction when residual behaves like white noise, preventing overfitting to noise.

### [Direct Nonlinear CT Reconstruction via Gradient Descent](24058-direct-nonlinear-ct-reconstruction-via-gradient-descent.md)
Optimizes loss directly against nonlinear Beer-Lambert law, avoiding numerical instability from logarithmic preprocessing.

### PWLS (Penalized Weighted Least Squares)
An iterative reconstruction algorithm that applies weights based on Poisson statistics to both residual and volume update to handle photon starvation and metal artifacts [S2, unofficial]. It requires more memory than SIRT [S2, unofficial]. Steps include computing the update norm via `pwls_update`, appending residual norms, and clipping the volume between bounds [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Scales linearly with the number of iterations and projection operations [S1, unofficial]. CGNE typically converges in fewer iterations than Landweber [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the volume and intermediate vectors, as matrix-free implementations avoid storing the full projection matrix [S1, unofficial].
*   **Performance:** On a Tesla V100, TorchRadon's iterative solvers achieve speedups of >40× over Astra Toolbox in single precision, and >125× in half precision [S1, unofficial].
*   **Quality:** In test settings, Landweber achieved an MSE of $1.39 \cdot 10^{-4}$ and CGNE achieved $4.42 \cdot 10^{-5}$, compared to FBP's $2.22 \cdot 10^{-4}$ [S1, unofficial].
*   **Strengths:** Handles sparse views and noise better than analytical methods. Differentiable, enabling integration with deep learning [S1, unofficial].
*   **Limitations:** Computationally expensive compared to FBP. Convergence speed depends on the condition number of the system [G]. CGNE may produce negative voxel values [S2, unofficial].

## Background
Iterative solvers for tomography have been developed to address the limitations of analytical methods like Filtered Back Projection (FBP) in scenarios with limited data or noise [S2, unofficial]. The specific implementations of Landweber iteration and Conjugate Gradient on the Normal Equations (CGNE) are widely used in computational tomography libraries such as TorchRadon [S1, unofficial]. Landweber iteration is a classic iterative solver for linear inverse problems [G]. CGNE is a standard Krylov subspace method for solving normal equations [G]. The integration of these solvers into differentiable programming frameworks (like PyTorch) allows for end-to-end training of reconstruction networks and differentiable physics simulations [S1, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
[S2] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
