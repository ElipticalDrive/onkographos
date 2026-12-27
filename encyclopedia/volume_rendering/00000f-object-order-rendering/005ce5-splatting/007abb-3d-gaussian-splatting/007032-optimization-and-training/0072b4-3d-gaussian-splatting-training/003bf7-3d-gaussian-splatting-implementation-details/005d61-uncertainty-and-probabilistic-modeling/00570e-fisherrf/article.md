# FisherRF

Also called: Active View Selection and Mapping with Radiance Fields Using Fisher Information, Expected Information Gain (EIG) via Fisher Information, FisherRF Uncertainty Estimation

## Overview
FisherRF is a method for estimating predictive uncertainty in 3D Gaussian Splatting (3DGS) parameters and selecting the next-best view by maximizing Expected Information Gain (EIG) [S1, S2]. It quantifies observed information on model parameters using the Fisher Information Matrix (FIM), approximated via a diagonal Gauss-Newton Hessian [S1, S2]. Unlike methods that rely on hypothetical perturbation fields or indirect approximations, FisherRF computes the Hessian of the loss function directly with respect to the radiance field parameters [S2]. This allows for efficient active view selection and uncertainty quantification, leveraging the sparsity of the rendering Jacobian to achieve performance comparable to back-propagation [S2].

## How it works
**Inputs:**
*   $\theta$: The set of trained 3DGS parameters (means, covariances, opacities, spherical harmonics coefficients) [S1].
*   $D$: The set of all rays cast from the training views observed so far [S1].
*   $\mathcal{V}_{cand}$: A pool of candidate views for selection [S2].

**Outputs:**
*   $v^*$: The selected next-best view [S1].
*   $U$: Predictive uncertainty for rendered views [S1].

**Data Structures:**
*   **Hessian ($H$):** A diagonal matrix approximating the precision (inverse covariance) of the parameter posterior [S1]. Stored as a 1D array of size equal to the number of parameters $|\theta|$ [S1].
*   **Jacobian ($J_r$):** For each ray $r$, the gradient of the rendered color $\hat{C}_r$ with respect to $\theta$, i.e., $\frac{\partial \hat{C}_r}{\partial \theta}$ [S1].

**Parameters:**
*   $\epsilon$: A small scalar prior term added to keep $H$ invertible [S1].
*   $\Lambda_r$: Confidence weight for ray $r$. In FisherRF, all rays share the same isotropic value, reducing the formulation to an unweighted squared-error loss [S1].

**Steps:**

1.  **Compute Global Hessian ($H$):**
    Calculate the diagonal Gauss-Newton Hessian of the rendering loss summed over all observed rays $D$ [S1]:
    $$
    \mathbf{H} = \sum_{r \in D} \left( \frac{\partial \hat{C}_r}{\partial \theta} \right)^{\!\top} \Lambda_r \left( \frac{\partial \hat{C}_r}{\partial \theta} \right) + \epsilon \mathbf{I}
    $$
    Since only the diagonal is kept for tractability, this simplifies to summing the squared gradients for each parameter [S1]. The term $\epsilon \mathbf{I}$ ensures invertibility [S1].

2.  **Compute Candidate Hessian ($H_v$):**
    For each candidate view $v \in \mathcal{V}_{cand}$, compute $H_v$ using only the rays associated with view $v$, calculated identically to step 1 but restricted to $v$'s rays [S1].

3.  **Calculate Expected Information Gain (EIG):**
    Compute the EIG for each candidate view $v$ using the exact formulation:
    $$
    \mathrm{EIG}(v) = \frac{1}{2} \log \det \left( \mathbf{I} + \mathbf{H}_v \mathbf{H}^{-1} \right)
    $$
    To avoid computing the full determinant, FisherRF uses an upper bound approximation based on the trace of the product of the Hessians, exploiting the sparsity of the matrices [S2]. Specifically, the decrease in entropy is approximated by the trace of the product of the Hessian of the candidate view times the Hessian with respect to all previous views [S2].

4.  **Select Next-Best View:**
    Select the view $v^*$ that maximizes the EIG:
    $$
    v^* = \arg \max_{v} \mathrm{EIG}(v)
    $$
    [S1].

5.  **Predictive Uncertainty (Optional):**
    For a given view, predictive uncertainty $U$ is propagated through the rendering Jacobian $J$ using the inverse Hessian:
    $$
    U = J \mathbf{H}^{-1} J^{\top}
    $$
    [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march(origin, direction, step_size, sigma, color_per_step, near, far):
    """Standard volumetric ray marching with alpha compositing.
    Returns (color, transmittance) tuple."""
    num_steps = int((far - near) / step_size)
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0  # Correct initialization: ray starts fully transparent
    for i in range(num_steps):
        t = near + i * step_size
        # Correct alpha formula: 1 - exp(-sigma * delta)
        alpha = 1.0 - math.exp(-sigma * step_size)
        color[0] += transmittance * alpha * color_per_step[0]
        color[1] += transmittance * alpha * color_per_step[1]
        color[2] += transmittance * alpha * color_per_step[2]
        transmittance *= (1.0 - alpha)
    return color, transmittance

def compute_gradient(output, inputs):
    """Compute gradient of output w.r.t. inputs using standard automatic differentiation [G]."""
    # Implementation depends on framework (e.g., torch.autograd.grad) [G]
    return [d(output) / d(inputs[i]) for i in range(len(inputs))]

def compute_fisher_hessian(rays, parameters, epsilon):
    # Initialize diagonal Hessian vector of size |θ|
    H = [0.0] * len(parameters)
    for ray in rays:
        # Render color and transmittance for the ray
        color, _ = ray_march(ray.origin, ray.direction, ray.step, ray.sigma, ray.color, ray.near, ray.far)
        # Compute rendering Jacobian: ∂Ĉ_r/∂θ via automatic differentiation [G]
        jacobian = compute_gradient(color, parameters)
        # Accumulate squared gradients for diagonal approximation (Λ_r is constant/isotropic)
        for i in range(len(parameters)):
            H[i] += jacobian[i] ** 2
    # Add prior εI for invertibility
    for i in range(len(parameters)):
        H[i] += epsilon
    return H

def compute_eig(h_global, h_candidate):
    # Element-wise inverse of diagonal H
    h_inv = [1.0 / h_global[i] for i in range(len(h_global))]
    # Trace approximation of EIG upper bound [S2]
    trace_val = sum(h_candidate[i] * h_inv[i] for i in range(len(h_candidate)))
    return 0.5 * trace_val

def select_next_best_view(candidate_views, h_global, epsilon):
    best_view = None
    max_eig = -float('inf')
    for view in candidate_views:
        h_candidate = compute_fisher_hessian(view.rays, view.parameters, epsilon)
        eig = compute_eig(h_global, h_candidate)
        if eig > max_eig:
            max_eig = eig
            best_view = view
    return best_view
```

**Pitfalls:**
*   Computing the full Hessian $H$ is intractable due to parameter count [S1].
*   The diagonal approximation ignores parameter correlations [S1].
*   The method assumes the parameter posterior is Gaussian via Laplace approximation [S1].
*   Ray marching must correctly initialize transmittance to 1.0 and use `alpha = 1 - exp(-sigma * step)` to avoid underestimating accumulated color and transmittance [G].

## Operating characteristics
*   **Time Complexity:** Fisher Information is additive over rays [S2]. Due to the sparsity of the scene parameters with respect to disparate rays, the matrix trace computation is as cost-effective as back-propagation [S2].
*   **Performance:** When implemented with 3D Gaussian Splatting, the method evaluates views at 70 fps [S2]. A direct comparison shows FisherRF's efficient CUDA implementation for diagonal Hessian computation takes $11.3 \text{ ms} \pm 33.3 \text{ \mu s}$, compared to $1.1 \text{ s} \pm 2.5 \text{ ms}$ for methods relying on multiple PyTorch backward engine calls (e.g., Goli et al.) [S2].
*   **Memory Complexity:** By keeping only the diagonal elements of the Hessian, memory usage is reduced to $O(|\theta|)$, where $|\theta|$ is the number of parameters [S1].
*   **Strengths:** Direct quantification of observed information on parameters; efficient active view selection and mapping; state-of-the-art results in uncertainty quantification [S2].
*   **Limitations:** Relies on the diagonal approximation of the Hessian, ignoring parameter correlations [S1]. Assumes the posterior is Gaussian (Laplace approximation) [S1].

## Background
FisherRF was introduced to address the lack of literature on active "training" view selection for volumetric rendering [S2]. It leverages Fisher Information to directly quantify observed information on the parameters of Radiance Fields, selecting candidate views by maximizing Expected Information Gain (EIG) [S2]. The method is implemented on top of point-based 3D Gaussian Splatting and Plenoxels radiance field models [S2]. It improves upon previous approaches that relied on hypothetical perturbation fields and indirect approximations, which did not guarantee optimal information gain [S2]. The Hessian of the objective function in volumetric rendering is independent of ground truth data or actual image measurements, allowing information gain to be computed using only camera parameters of candidate views [S2].

## Sources
[S1] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
[S2] FisherRF: Active View Selection and Mapping with Radiance Fields Using Fisher Information, https://doi.org/10.1007/978-3-031-72624-8_24, fetched 2026-10-31
