# Gradient Descent Solver

Also called: Adam Optimizer, Adam Optimizer Solver, L1/L2 Norm Solver, Update Velocity

## Overview
The Gradient Descent Solver is a matrix-free optimization method used to update parameters in differentiable volume rendering, such as transfer function coefficients [S1, unofficial] or voxel grid parameters in DiffVox [S2, unofficial]. It minimizes a loss function via iterative gradient steps, offering stable behavior for ill-conditioned systems [S1, unofficial]. It distinguishes itself from its siblings by supporting both constant update rates and the Adam optimizer, and by allowing the choice between $l_2$-norm (least squares) and $l_1$-norm (least absolute deviations) loss functions, whereas methods like CGLS are strictly least-squares solvers and BFGS requires Hessian approximations [S1, S2, unofficial].

## How it works
**Inputs:**
*   Parameter vector $\theta$ (e.g., voxel densities, transfer function coefficients) [S1, S2, unofficial].
*   Loss function $L(\theta)$, which can be based on the $l_2$-norm or $l_1$-norm [S1, unofficial].
*   Gradient $\nabla_\theta L = \frac{\partial L}{\partial \theta}$ computed with respect to the loss [S4].
*   Hyperparameters: learning rate $\alpha$, Adam decay rates $\beta_1, \beta_2$, and a mode flag `use_adam` [S1, unofficial][S3].

**Outputs:**
*   Updated parameter vector $\theta_{t+1}$ [S3].

**Data Structures:**
*   **Parameters ($\theta$):** Float array of size $N$ (number of voxels or coefficients) [S1, unofficial].
*   **First Moment Estimate ($m_t$):** Float array of size $N$, initialized to zeros [G]. Stores the exponential moving average of gradients [S3].
*   **Second Moment Estimate ($v_t$):** Float array of size $N$, initialized to zeros [G]. Stores the exponential moving average of squared gradients [S3].
*   **Iteration Counter ($t$):** Integer, initialized to 1 [G].

**Steps:**
1.  **Compute Gradient:** Calculate the gradient of the loss with respect to the parameters: $\nabla_\theta L = \frac{\partial L}{\partial \theta}$ [S4]. In matrix-free implementations, gradients are accumulated via atomic additions [S1, unofficial].
2.  **Update Moments or Compute Step:** 
    *   If `use_adam` is true, update the first and second moment estimates [S3]:
        $$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) \nabla_\theta L $$
        $$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) (\nabla_\theta L)^2 $$
        Here, $\beta_1$ and $\beta_2$ control the filtering strength (exponential decay rates) for the gradient and its square, respectively [S3].
    *   If `use_adam` is false, skip moment updates.
3.  **Compute Update Step:**
    *   If using **Adam**: The update step is proportional to the ratio of the moments scaled by the learning rate:
        $$ \Delta \theta = \alpha \frac{m_t}{v_t} $$
        (Note: Bias correction terms are omitted per the source [S3]).
    *   If using **Constant Rate**: The update step is simply:
        $$ \Delta \theta = \alpha \nabla_\theta L $$
4.  **Update Parameters:**
    $$ \theta_{t+1} = \theta_t - \Delta \theta $$
5.  **Constraint Handling (Optional):** If the parameters represent physical quantities like density, apply non-negativity constraints:
    $$ \theta_{t+1} = \max(\theta_{t+1}, 0) $$
    [S4].

**Formulas:**
*   **$l_2$-norm Loss:** $L = \sum_i (y_i - \hat{y}_i)^2$. Penalizes larger residuals more strongly due to the quadratic term [S1, unofficial].
*   **$l_1$-norm Loss:** $L = \sum_i |y_i - \hat{y}_i|$. Tolerates larger outliers in favor of minimizing many lower deviations [S1, unofficial].
*   **Adam Update:** $\theta_{t+1} = \theta_t - \alpha \frac{m_t}{v_t}$ (bias correction omitted per source) [S3].

**Parameters:**
*   $\alpha$ (Learning Rate): Not given in the sources.
*   $\beta_1$ (First Moment Decay): Controls the filtering strength for $m_t$ [S3].
*   $\beta_2$ (Second Moment Decay): Controls the filtering strength for $v_t$ [S3].

**Edge Cases and Pitfalls:**
*   **Per-parameter filtering:** Adam's diagonal preconditioning assumes no correlations across parameters. This can cause high-frequency artifacts if gradients are very noisy, the function is highly anisotropic, or optimization is terminated early [S3].
*   **Ill-conditioning:** The solver shows stable behavior for ill-conditioned systems, but this class of solvers is in general slower than computing the matrix $A^TA$ and the vector $A^Tb$ for very large problems [S1, unofficial].
*   **Atomic Additions:** In matrix-free implementations, gradients are accumulated via atomic additions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gradient_descent_step(theta, grad, alpha, beta1, beta2, m, v, use_adam=True, eps=1e-8):
    """
    Performs one step of the Gradient Descent Solver.
    
    Args:
        theta: Current parameter array (e.g., voxel densities).
        grad: Gradient of the loss with respect to theta.
        alpha: Learning rate.
        beta1: Decay rate for first moment (Adam only).
        beta2: Decay rate for second moment (Adam only).
        m: First moment estimate array.
        v: Second moment estimate array.
        use_adam: Boolean flag to switch between Adam and constant rate [S1, unofficial].
        eps: Small constant to prevent division by zero [G].
        
    Returns:
        Updated theta, m, and v arrays.
    """
    if use_adam:
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        update = alpha * m / (v + eps)
    else:
        update = alpha * grad
    theta = theta - update
    theta = np.maximum(theta, 0)  # Clip negative density [S4]
    return theta, m, v
```

## Subtopics

### [CGLS Solver (Conjugate Gradient Least Squares)](3285-cgls-solver-conjugate-gradient-least-squares.md)
A sparse linear least squares solver that operates directly on the rectangular matrix $A$ to avoid ill-conditioning of normal equations. Chosen when solving linear systems where CGLS provides numerically stable results for large or rank-deficient problems, unlike the iterative gradient-based approach of the Gradient Descent Solver.

### [Partially Learned Gradient Descent](3771-partially-learned-gradient-descent.md)
Unrolls optimization steps into a neural network, combining physics-based gradient steps with learnable updates. Chosen when interpretability and robustness to distribution shifts are needed, unlike the purely physics-based Gradient Descent Solver.

### [SGD with Positive t-Distribution](5809-sgd-with-positive-t-distribution.md)
Replaces Gaussian noise assumptions with a positive Student's t-distribution to model gradient uncertainty. Chosen as a baseline to isolate the impact of heavy-tailed noise modeling from other components. It builds on the Gradient Descent Solver [3280-gradient-descent-solver.md] by modifying the noise model.

### [Newton's Method](6442-newton-s-method.md)
A second-order optimization algorithm using the Hessian matrix for quadratic convergence. Chosen for well-behaved functions where curvature information can accelerate convergence, unlike the first-order Gradient Descent Solver.

### [Inexact Line Search Optimization](7741-inexact-line-search-optimization.md)
Adapts step size dynamically to ensure objective reduction. Chosen when standard gradient descent converges too slowly, providing faster descent without exact line search costs.

### [Incremental Preconditioned Gradient Method](14178-incremental-preconditioned-gradient-method.md)
An online learning algorithm that updates a voxel model sequentially using preconditioned gradient steps. Chosen for reflective tomography with sequential data frames, prioritizing high-frequency spatial information.

### [Gradient-based Optimization with Surrogate Function](15131-gradient-based-optimization-with-surrogate-function.md)
Uses a surrogate function to avoid full Jacobian computation. Chosen to decouple expensive forward-model rendering from gradient updates, requiring fewer FMC renderings per block of steps.

### [Moment-Damped Levenberg-Marquardt Optimizer](15705-moment-damped-levenberg-marquardt-optimizer.md)
A hybrid strategy using Hessian-informed updates for geometry and Adam for SH coefficients. Chosen for sparse-pixel training to stabilize convergence under sparse supervision.

### [Linear Model Analysis for Plane Reproduction](17254-linear-model-analysis-for-plane-reproduction.md)
Theoretical analysis justifying convergence to SDF for plane data. Chosen for theoretical justification of loss functions, avoiding cubic-size memory requirements of fixed grids.

### [Observed-Only Momentum Updates](18215-observed-only-momentum-updates.md)
Modifies Adam to restrict momentum updates to variables with nonzero gradients. Chosen to prevent noisy momentum accumulation on unobserved variables.

### [L2 Update](18228-l2-update.md)
A single optimization step minimizing the L2-norm of residuals. Chosen for subset-based processing of large datasets with Poisson-statistics-based scaling.

### [Simplex Constraint Strategies](22471-simplex-constraint-strategies.md)
Enforces probability simplex constraints on optimization variables. Chosen when maintaining valid probability vectors during gradient-based optimization is required.

### [Monte-Carlo Solver](23287-monte-carlo-solver.md)
Solves the light transport equation using Monte-Carlo estimation and TD(0) learning. Chosen for unbiased estimations of final solution at every step, treating radiosity updates as a reinforcement learning problem. It builds on [Gradient Descent Solver](3280-gradient-descent-solver.md) by treating the radiosity update as a reinforcement learning problem.

### PDHG Solver (Primal-Dual Hybrid Gradient)
A solver that keeps the main solver state on the selected NVIDIA GPU during the PDHG loop, including volume, extrapolated volume, previous volume, gradient buffer, TV duals, projection data duals, measured projections, and projection batches [S5, unofficial]. Default resident projector backend is `matched_voxel` [S5, unofficial]. Pitfalls include ASTRA being rejected for production resident PDHG due to failed matched-adjoint checks, and LEAP/PyTorch support being experimental [S5, unofficial]. Current resident multi-GPU support is not a pooled-memory solver [S5, unofficial]. If resident PDHG runs out of VRAM, do not raise GPU PDHG memory safety to force a run [S5, unofficial].

### Landweber Method
A method representing the steepest descent in the least-squares functional [S6, unofficial].

## Operating characteristics
*   **Performance:** Stable behavior for ill-conditioned systems, comparable to CGLS in stability, but this class of solvers is in general slower than computing the matrix $A^TA$ and the vector $A^Tb$ for very large problems [S1, unofficial]. The choice of $l_1$ vs $l_2$ norm makes a minor difference in final results, with $l_2$ penalizing larger residuals more strongly [S1, unofficial].
*   **Strengths:** Simple to implement, low memory footprint (matrix-free), stable for ill-conditioned systems, supports both $l_1$ and $l_2$ norms [S1, unofficial]. Adam variant handles gradient noise and anisotropy effectively [S3].
*   **Limitations:** Per-parameter filtering in Adam can cause high-frequency artifacts if gradients are noisy or the function is highly anisotropic [S3]. Slower than direct matrix methods for very large problems [S1, unofficial].
*   **When to Use:** When stable behavior for ill-conditioned systems is required, or when using Adam's adaptive learning rates is beneficial [S1, S2, unofficial][S3].
*   **When Not to Use:** When second-order information (Hessian) is available and beneficial (use Newton's Method), or when strict linear least-squares solution is required with better conditioning guarantees (use CGLS) [S1, S2, unofficial][S3].

## Background
The Gradient Descent Solver, particularly the Adam optimizer variant, was introduced by Kingma and Ba in 2015 [S2, unofficial][S3]. It is used to update voxel grid parameters in DiffVox [S2, unofficial]. The method addresses gradient noise and anisotropy by filtering gradients temporally using exponential moving averages [S3]. It is applied in transfer function optimization [S1, unofficial] and fluid reconstruction [S4].

## Sources
[S1] Transfer Function Optimization for Comparative Volume Rendering, https://doi.org/10.48550/arxiv.2306.05885, fetched 2026-10-26 (unofficial)
[S2] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S3] Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering, https://doi.org/10.1145/3680528.3687606, fetched 2026-10-29
[S4] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S5] alidarbandi/TomoAnchor-V3, https://github.com/alidarbandi/TomoAnchor-V3, fetched 2026-10-27 (unofficial)
[S6] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)
