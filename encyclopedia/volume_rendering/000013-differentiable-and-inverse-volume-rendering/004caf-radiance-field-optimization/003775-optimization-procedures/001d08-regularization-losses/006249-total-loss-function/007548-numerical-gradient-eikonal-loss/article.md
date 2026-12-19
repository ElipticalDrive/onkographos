# Numerical Gradient Eikonal Loss

Also called: Eikonal Loss via Finite Differences, Numerical Gradient Normal Computation, Numerical Gradients for Surface Normal Computation

## Overview
Numerical Gradient Eikonal Loss is a regularization term used in differentiable volume rendering and neural surface reconstruction to enforce that a predicted Signed Distance Field (SDF) satisfies the eikonal equation $\|\nabla f(\mathbf{x})\|_2 = 1$ [S1, S4, S5]. It solves the problem of noisy or unstable higher-order derivatives (surface normals) when using hash-encoded fields, which are only piecewise smooth [S1, S4]. Unlike analytical gradients, which suffer from locality issues in hash encoding due to non-differentiable rounding operations, numerical gradients distribute back-propagation updates beyond the local hash grid cell by sampling points along each axis around the query coordinate, enabling simultaneous optimization of multiple cells and enforcing surface normal consistency at a larger scale [S2, S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ sampled 3D points $\mathbf{x}_i$ (typically on or near the surface), a step size $\epsilon$, and a neural network $f_\theta$ (or hash-encoded SDF field) that predicts the SDF value $f(\mathbf{x})$ [S1, S4, S5].
*   **Output:** A scalar loss value $\mathcal{L}_{\text{eik}}$ and the computed numerical gradients $\nabla f(\mathbf{x}_i)$ used for back-propagation [S4].

**Data Structures:**
*   **Sampled Points:** A tensor of shape $(N, 3)$ containing coordinates $\mathbf{x}_i = (x_i, y_i, z_i)$ [S1, S4].
*   **SDF Values:** A tensor of shape $(N, 1)$ or $(N)$ containing $f(\mathbf{x}_i)$ [S1, S5].
*   **Step Size:** A scalar $\epsilon$ controlling the finite difference approximation scale [S1, S2, S4].

**Numbered Steps:**
1.  **Initialize Step Size:** Set $\epsilon$ to the cell size of the finest currently active hash-grid resolution [S1], or initialize to the coarsest hash grid size and exponentially decrease it to match progressively finer resolutions throughout optimization [S4].
2.  **Sample Perturbations:** For each sampled point $\mathbf{x}_i$, define perturbation vectors along the three canonical axes: $\epsilon_x = [\epsilon, 0, 0]$, $\epsilon_y = [0, \epsilon, 0]$, and $\epsilon_z = [0, 0, \epsilon]$ [S1, S4].
3.  **Query SDF at Perturbed Points:** Compute the SDF values at the six neighboring points for each $\mathbf{x}_i$: $f(\mathbf{x}_i + \epsilon_x)$, $f(\mathbf{x}_i - \epsilon_x)$, $f(\mathbf{x}_i + \epsilon_y)$, $f(\mathbf{x}_i - \epsilon_y)$, $f(\mathbf{x}_i + \epsilon_z)$, and $f(\mathbf{x}_i - \epsilon_z)$ [S2, S4]. In hash-encoded systems, these queries involve hashing coordinates and retrieving interpolated features via trilinear interpolation, though the underlying rounding operations remain non-differentiable [S4].
4.  **Compute Numerical Gradients:** Estimate the gradient components using central finite differences [S1, S4]:
    $$ \nabla_x f(\mathbf{x}_i) = \frac{f(\mathbf{x}_i + \epsilon_x) - f(\mathbf{x}_i - \epsilon_x)}{2\epsilon} $$
    $$ \nabla_y f(\mathbf{x}_i) = \frac{f(\mathbf{x}_i + \epsilon_y) - f(\mathbf{x}_i - \epsilon_y)}{2\epsilon} $$
    $$ \nabla_z f(\mathbf{x}_i) = \frac{f(\mathbf{x}_i + \epsilon_z) - f(\mathbf{x}_i - \epsilon_z)}{2\epsilon} $$
    [S1, S2, S4].
5.  **Compute Gradient Norm:** Calculate the L2 norm of the numerical gradient vector $\nabla f(\mathbf{x}_i) = [\nabla_x f(\mathbf{x}_i), \nabla_y f(\mathbf{x}_i), \nabla_z f(\mathbf{x}_i)]$ [S1, S4, S5]:
    $$ \|\nabla f(\mathbf{x}_i)\|_2 = \sqrt{(\nabla_x f(\mathbf{x}_i))^2 + (\nabla_y f(\mathbf{x}_i))^2 + (\nabla_z f(\mathbf{x}_i))^2} $$
6.  **Compute Eikonal Loss:** Calculate the mean squared error between the gradient norm and 1 [S1, S4, S5]:
    $$ \mathcal{L}_{\text{eik}} = \frac{1}{N} \sum_{i=1}^N \left( \|\nabla f(\mathbf{x}_i)\|_2 - 1 \right)^2 $$
    Some implementations multiply this by a weight $\lambda_{\text{eik}}$ (e.g., 0.0001) [S3, unofficial].

**Parameters:**
*   **$\epsilon$ (Step Size):** Controls the resolution of the finite difference approximation and the scale of surface normal consistency [S2, S4]. Initialized to the coarsest hash grid size and exponentially decreased to match different hash grid sizes throughout optimization [S4]. If $\epsilon$ is too small, samples fall within the same hash cell and fail to propagate gradients non-locally; if too large, it acts as excessive smoothing [S2].

**Edge Cases and Pitfalls:**
*   **Locality in Hash Encoding:** Analytical gradients of hash-encoded fields are discontinuous because rounding operations ($\lfloor \cdot \rfloor, \lceil \cdot \rceil$) are non-differentiable, limiting back-propagation to local hash entries [S4]. Numerical gradients solve this by sampling points along each axis around the query coordinate, distributing updates beyond the local cell [S4].
*   **Step Size Sensitivity:** Improper $\epsilon$ scheduling can cause geometric detail loss or excessive smoothing [S2, S4].
*   **Complex Unbounded Scenes:** On complex unbounded scenes (e.g., Tanks and Temples), the Eikonal regularizer should be disabled to improve convergence [S1].
*   **Double Backward:** Computing numerical gradients requires querying the SDF network multiple times, necessitating double backward operations (second-order derivatives) for end-to-end optimization [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def numerical_gradient_eikonal_loss(sdf_network, points, epsilon):
    """
    Computes the Eikonal loss using numerical gradients for SDF regularization.
    
    Args:
        sdf_network: A callable or PyTorch module that takes points (M, 3) and returns SDF values (M, 1).
        points: Tensor of shape (N, 3) containing sampled 3D coordinates.
        epsilon: Scalar float for the finite difference step size.
        
    Returns:
        loss: Scalar tensor representing the Eikonal loss.
    """
    N = points.shape[0]
    
    # Define perturbation vectors for x, y, z axes
    eps_x = torch.tensor([epsilon, 0.0, 0.0], device=points.device, dtype=points.dtype)
    eps_y = torch.tensor([0.0, epsilon, 0.0], device=points.device, dtype=points.dtype)
    eps_z = torch.tensor([0.0, 0.0, epsilon], device=points.device, dtype=points.dtype)
    
    # Expand points to (N, 1, 3) for broadcasting
    p = points.unsqueeze(1)
    
    # Compute perturbed points: (N, 3, 3) where dim 1 indexes the axis
    p_x_plus = p + eps_x
    p_x_minus = p - eps_x
    p_y_plus = p + eps_y
    p_y_minus = p - eps_y
    p_z_plus = p + eps_z
    p_z_minus = p - eps_z
    
    # Concatenate along axis dimension: (N, 3, 3)
    points_plus = torch.stack([p_x_plus, p_y_plus, p_z_plus], dim=1)
    points_minus = torch.stack([p_x_minus, p_y_minus, p_z_minus], dim=1)
    
    # Reshape to (N*3, 3) for batched network query
    points_plus_flat = points_plus.reshape(-1, 3)
    points_minus_flat = points_minus.reshape(-1, 3)
    
    # Get SDF values. Assuming sdf_network returns (M, 1)
    sdf_plus = sdf_network(points_plus_flat).reshape(N, 3, 1)
    sdf_minus = sdf_network(points_minus_flat).reshape(N, 3, 1)
    
    # Compute numerical gradients using central differences
    # Gradient x: (sdf(x+ex) - sdf(x-ex)) / 2e
    grad_x = (sdf_plus[:, 0, :] - sdf_minus[:, 0, :]) / (2.0 * epsilon)
    grad_y = (sdf_plus[:, 1, :] - sdf_minus[:, 1, :]) / (2.0 * epsilon)
    grad_z = (sdf_plus[:, 2, :] - sdf_minus[:, 2, :]) / (2.0 * epsilon)
    
    # Stack gradients into (N, 3)
    gradients = torch.cat([grad_x, grad_y, grad_z], dim=1)
    
    # Compute L2 norm of gradients (N, 1)
    grad_norm = torch.norm(gradients, dim=1, keepdim=True)
    
    # Compute Eikonal loss: mean((||grad|| - 1)^2)
    loss = torch.mean((grad_norm - 1.0) ** 2)
    
    return loss
```

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of sampled points, with a higher constant factor than analytical gradients due to $6N$ additional SDF forward passes [S4].
*   **Memory Complexity:** $O(N)$ to store the intermediate SDF values for the perturbed points [G].
*   **Performance:** Numerical gradients are more robust than higher-order analytical autodiff for hash-encoded fields, which can be noisy or unstable [S1]. They enable smoother optimization landscapes by distributing updates non-locally [S4].
*   **Strengths:** Solves the locality problem of hash encoding without additional networks (unlike teacher-student curricula) [S4]; enforces surface normal consistency at a larger scale [S2]; allows coarse-to-fine optimization by scheduling $\epsilon$ [S2, S4].
*   **Limitations:** Computationally expensive due to multiple SDF queries; requires double backward pass; may smooth out very fine details if $\epsilon$ is not scheduled correctly [S2, S4].
*   **When to Use:** When using hash-encoded SDFs (e.g., Neuralangelo, Instant NGP variants) and needing robust surface normal estimation and SDF regularization [S4].
*   **When Not to Use:** On complex unbounded scenes where convergence is prioritized over strict SDF properties [S1]; when computational budget is extremely tight and analytical gradients are sufficiently stable [G].

## Background
*   **Origin:** The concept of Eikonal loss for SDF regularization originates from the observation that the gradient of a valid SDF has unit norm almost everywhere [S4, S5]. The specific use of *numerical* gradients for hash-encoded fields was introduced to address the locality issues of analytical gradients in hash encoding [S4].
*   **Key Papers:**
    *   Neuralangelo [S4] (CVPR 2023) explicitly proposed numerical gradient computation for high-fidelity neural surface reconstruction using hash encoding.
    *   Gropp et al. [S1] (cited in [S1]) and Li et al. [S1] (cited in [S1]) are referenced for the robustness of finite differences in Eikonal regularization.
    *   NeuralPull [S6] reports using an additional Eikonal term alongside normalized gradient pulling, noting it makes optimization more complex when constraining gradient length [S6]. Other works [S2, S5] utilize Eikonal loss in conjunction with numerical or analytical gradients.
*   **Development:** The method evolved from standard analytical gradient-based SDF optimization to numerical gradient-based optimization to better handle the piecewise smooth nature of hash-encoded representations [S1, S4]. The coarse-to-fine scheduling of $\epsilon$ was introduced to match progressively activated hash grid sizes throughout the optimization process [S4].

## Sources
[S1] Distance Field Rasterization for End-to-End Mesh Reconstruction, https://doi.org/10.1145/3799902.3811155, fetched 2026-10-26
[S2] Spatially-Adaptive Hash Encodings for Neural Surface Reconstruction, https://doi.org/10.1109/wacv61041.2025.00293, fetched 2026-10-26
[S3] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S4] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S5] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
[S6] Neural Signed Distance Function Inference through Splatting 3D Gaussians Pulled on Zero-Level Set, https://doi.org/10.48550/arXiv.2410.14189, fetched 2026-10-29
