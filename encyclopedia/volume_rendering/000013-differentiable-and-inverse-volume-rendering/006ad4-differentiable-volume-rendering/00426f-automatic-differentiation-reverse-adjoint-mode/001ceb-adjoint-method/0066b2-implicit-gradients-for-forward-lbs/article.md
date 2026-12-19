# Implicit Gradients for Forward LBS


## Overview
This method computes differentiable point samples for volume rendering by solving a root-finding problem via implicit differentiation, allowing gradients to flow through a forward Linear Blend Skinning (LBS) network [S1]. It treats the canonical-to-observation mapping as an implicit function defined by a residual equation, computing gradients analytically using the inverse Jacobian of the deformation function while keeping intermediate estimates detached from the computational graph [S1].

## How it works
**Inputs:**
- $\bar{\mathbf{x}}^{(i)}$: Sampled points in observation space [S1].
- $\hat{\mathbf{x}}^{*(i)}$: Initial estimates of canonical correspondences, obtained via iterative root-finding [S1].
- $LBS_{\sigma_\omega}$: The forward LBS network parameterized by $\sigma_\omega$, mapping canonical points to observation space [S1].
- $f_{\sigma_f}$: The SDF network parameterized by $\sigma_f$ (used in joint root-finding variant) [S1].

**Outputs:**
- $\hat{\mathbf{x}}$: Differentiable point samples in canonical space that satisfy the implicit constraint [S1].
- Gradients $\frac{\partial \mathcal{L}}{\partial \sigma_\omega}$ (and $\frac{\partial \mathcal{L}}{\partial \sigma_f}$ in joint variant) computed via standard back-propagation from the photometric loss [S1].

**Data Structures:**
- $\hat{\mathbf{x}}^{*}$: Tensor of shape $(N, 3)$, detached from the computational graph [S1].
- $\mathbf{J}^*$: Jacobian matrix of shape $(3, 3)$ for single point, or $(4, 4)$ for joint root-finding, computed at $\hat{\mathbf{x}}^{*}$ and detached [S1].

**Steps:**
1. **Initial Root-Finding:** For each observation point $\bar{\mathbf{x}}^{(i)}$, find a canonical point $\hat{\mathbf{x}}^{*(i)}$ such that the residual is minimized: $LBS_{\sigma_\omega}(\hat{\mathbf{x}}^{*(i)}) - \bar{\mathbf{x}}^{(i)} = 0$ [S1]. This is done using iterative numerical methods [S1].
2. **Jacobian Computation:** Compute the Jacobian of the LBS function with respect to the canonical input at the detached solution $\hat{\mathbf{x}}^{*}$: $\mathbf{J}^* = \frac{\partial LBS_{\sigma_\omega}}{\partial \hat{\mathbf{x}}}(\hat{\mathbf{x}}^*)$ [S1]. This matrix is detached from the computational graph [S1].
3. **Implicit Gradient Correction:** Compute the differentiable sample $\hat{\mathbf{x}}$ by applying the implicit differentiation formula: $\hat{\mathbf{x}} = \hat{\mathbf{x}}^* - (\mathbf{J}^*)^{-1} \cdot \left( LBS_{\sigma_\omega}(\hat{\mathbf{x}}^{*(i)}) - \bar{\mathbf{x}}^{(i)} \right)$ [S1]. Here, $\hat{\mathbf{x}}^*$ and $\mathbf{J}^*$ are treated as constants (detached), while the residual term allows the gradient to flow through the LBS network to $\sigma_\omega$ [S1].
4. **Back-Propagation:** Use $\hat{\mathbf{x}}$ as input to subsequent networks (e.g., SDF $f_{\sigma_f}$ and color networks) [S1]. Compute the photometric loss $\mathcal{L}$ and perform standard back-propagation to obtain gradients with respect to $\sigma_\omega$ (and $\sigma_f$) [S1].

**Pitfalls:**
- **Detachment:** $\hat{\mathbf{x}}^*$ and $\mathbf{J}^*$ must be explicitly detached from the computational graph such that no gradient will flow through them [S1].
- **Jacobian Inversion:** The Jacobian $\mathbf{J}^*$ must be non-singular for stable inversion [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def implicit_gradients_forward_lbs(obs_points, lbs_network, initial_canonical_guess):
    """
    obs_points: Tensor of shape (N, 3), observation space points.
    lbs_network: Differentiable LBS function f_sigma_w.
    initial_canonical_guess: Tensor of shape (N, 3), detached canonical points x_hat_star.
    """
    # Step 1: Compute residual at detached guess
    lbs_output = lbs_network(initial_canonical_guess)
    residual = lbs_output - obs_points

    # Step 2: Compute Jacobian at detached guess
    # J_star = d(LBS) / d(x_hat) evaluated at x_hat_star
    # Detach to prevent gradient flow through Jacobian computation
    with no_grad():
        J_star = compute_jacobian(lbs_network, initial_canonical_guess)
        J_inv = matrix_inverse(J_star)

    # Step 3: Compute differentiable samples
    # x_hat = x_hat_star - J_inv * residual
    # The residual term is NOT detached, allowing gradients to flow through lbs_network
    # to sigma_omega during backprop.
    correction = matrix_multiply(J_inv, residual)
    differentiable_samples = initial_canonical_guess - correction

    return differentiable_samples

def compute_jacobian(f, x):
    """Computes the Jacobian matrix of f with respect to x."""
    N = x.shape[0]
    J = zeros((N, 3, 3))
    for i in range(3):
        for j in range(3):
            # Compute partial derivative df_i / dx_j
            J[:, i, j] = partial_derivative(f, x, axis=j, component=i)
    return J

def matrix_inverse(M):
    """Computes the inverse of a square matrix M."""
    # Standard LU decomposition or Gaussian elimination
    return solve_identity(M)

def matrix_multiply(A, B):
    """Computes matrix multiplication A @ B."""
    return standard_matmul(A, B)

def partial_derivative(f, x, axis, component):
    """Computes the partial derivative of f's output component w.r.t. x's axis."""
    # Standard automatic differentiation or finite difference implementation
    return standard_autograd_grad(f, x, axis=axis, component=component)
```

## Subtopics

### Implicit Gradients for Joint Root-finding
This variant extends the method to jointly solve for canonical points $\hat{\mathbf{x}}$ and depth $d$ [S1]. It defines a joint residual function $g_{\sigma_f, \sigma_\omega}$ involving both the SDF $f_{\sigma_f}$ and the LBS $LBS_{\sigma_\omega}$ [S1]. The differentiable samples $[\hat{\mathbf{x}}; d]$ are computed as:
$$ \begin{bmatrix} \hat{\mathbf{x}} \\ d \end{bmatrix} = \begin{bmatrix} \hat{\mathbf{x}}^* \\ d^* \end{bmatrix} - (\mathbf{J}^*)^{-1} \cdot g_{\sigma_f, \sigma_\omega}(\hat{\mathbf{x}}^*, d^*) $$
The Jacobian $\mathbf{J}^*$ is a block matrix:
$$ \mathbf{J}^* = \begin{bmatrix} \frac{\partial f_{\sigma_f}}{\partial \hat{\mathbf{x}}}(\hat{\mathbf{x}}^*) & 0 \\ \frac{\partial LBS_{\sigma_\omega}}{\partial \hat{\mathbf{x}}}(\hat{\mathbf{x}}^*) & -\mathbf{v} \end{bmatrix} $$
where $\mathbf{v}$ is the view direction [S1]. Similar to the single-point variant, the detached samples $[\hat{\mathbf{x}}^*; d^*]$ are used to compute gradients, and gradients with respect to both $\sigma_f$ and $\sigma_\omega$ are computed from the photometric loss [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables gradient flow through complex deformation networks without storing heavy activation histories [G]. Allows optimization of pose and shape parameters ($\theta, \beta$) in SMPL models [S1].
- **Limitations:** Requires the Jacobian to be invertible [G]. The initial root-finding must be robust [G].

## Background
Originating from the ARAH paper (Wang et al., 2022), this method builds on implicit differentiation techniques [S1]. It is used in animatable volume rendering of articulated human SDFs, particularly when optimizing pose and shape from monocular videos where SMPL estimations are noisy [S1].

## Sources
[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
