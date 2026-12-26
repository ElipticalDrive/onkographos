# Iterative Solvers

Also called: Conjugate Gradient on the Normal Equations, Landweber, Landweber Iteration, Landweber Iteration Solver

## Overview
Iterative solvers are algorithms used in tomographic reconstruction to solve the inverse problem by refining a volume estimate through repeated forward and back-projection operations [S1, unofficial]. They minimize the discrepancy between measured sinograms and simulated projections [S1, unofficial].

## How it works
The method updates a volume estimate $x$ iteratively to minimize the difference between the measured sinogram $p$ and the simulated projection $\hat{p} = \mathcal{P}(x)$ [G]. The gradient of the loss with respect to the volume is computed via the chain rule as $\frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right)$ [G].

### Data Structures
*   **Volume ($x$):** A 3D tensor representing voxel densities, with shape $(N, D, H, W)$ or $(D, H, W)$ for batch processing [S1, unofficial].
*   **Sinogram ($p$):** A 2D tensor of projection data, with shape $(N, N_{\text{angles}}, N_{\text{detectors}})$ or $(N_{\text{angles}}, N_{\text{detectors}})$ [S1, unofficial].
*   **Radon Object:** An object encapsulating acquisition geometry (angles, detector count, beam type) and providing `forward` and `backprojection` methods [S1, unofficial].

### Algorithms

#### Landweber Iteration
Landweber iteration applies gradient descent to the least-squares problem [G]. It updates the volume estimate by moving in the direction of the negative gradient of the residual norm [G].

**Parameters:**
*   $\alpha$: Step size, estimated via power iteration and scaled by $0.95$ to ensure stability [S1, unofficial].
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
def zeros(shape, device):
    # Standard tensor initialization [G]
    return [[0.0 for _ in range(s)] for s in shape]

def landweber_iteration(radon, sinogram, max_iterations, device):
    guess = zeros(radon.volume_shape, device=device)
    alpha = radon.estimate_alpha(num_power_iterations=512, device=device) * 0.95
    for i in range(max_iterations):
        projected = radon.forward(guess)
        residual = sinogram - projected
        gradient = radon.backprojection(residual)
        guess = guess + alpha * gradient
    return guess
```

#### Conjugate Gradient on the Normal Equations (CGNE)
CGNE solves the normal equations $A^T A x = A^T b$ using the Conjugate Gradient method [G]. It minimizes the quadratic error functional $J(f) = ||proj - Rf||^2$ [S1, unofficial].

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
    guess = zeros(radon.volume_shape, device=device)
    residual = sinogram - radon.forward(guess)
    gradient = radon.backprojection(residual)
    direction = gradient.clone()
    g_dot_g = sum(gradient * gradient)
    for i in range(max_iter):
        projected_direction = radon.forward(direction)
        z = radon.backprojection(projected_direction)
        direction_dot_z = sum(direction * z)
        alpha = g_dot_g / direction_dot_z
        guess = guess + alpha * direction
        residual = residual - alpha * projected_direction
        new_gradient = radon.backprojection(residual)
        new_g_dot_g = sum(new_gradient * new_gradient)
        beta = new_g_dot_g / g_dot_g
        direction = new_gradient + beta * direction
        g_dot_g = new_g_dot_g
    return guess
```

### Edge Cases and Pitfalls
*   **Step Size Estimation:** The step size $\alpha$ is estimated using power iteration and scaled by $0.95$ to prevent divergence [S1, unofficial].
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
*   **Performance:** On a Tesla V100, TorchRadon's iterative solvers achieve speedups of $>40\times$ over Astra Toolbox in single precision, and $>125\times$ in half precision [S1, unofficial].
*   **Quality:** In test settings, Landweber achieved an MSE of $1.39 \cdot 10^{-4}$ and CGNE achieved $4.42 \cdot 10^{-5}$, compared to FBP's $2.22 \cdot 10^{-4}$ [S1, unofficial].
*   **Strengths:** Supports batch processing to exploit GPU parallelism [S1, unofficial]. Differentiable, enabling integration with deep learning frameworks [S1, unofficial].
*   **Limitations:** Computationally expensive compared to analytical methods. Convergence speed depends on the condition number of the system [G].

## Background
The Landweber iteration and Conjugate Gradient on the Normal Equations (CGNE) solvers are implemented in differentiable tomography libraries such as TorchRadon [S1, unofficial]. These implementations support batch processing to exploit GPU parallelism [S1, unofficial]. The integration of these solvers into differentiable programming frameworks (like PyTorch) allows for end-to-end training of reconstruction networks and differentiable physics simulations [S1, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
[S2] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
