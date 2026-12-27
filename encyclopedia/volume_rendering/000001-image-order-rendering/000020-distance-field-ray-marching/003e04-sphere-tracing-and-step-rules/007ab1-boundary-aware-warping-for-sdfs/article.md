# Boundary-aware warping for SDFs

Also called: Continuous boundary-consistent warp, Differentiable Rendering of Neural SDFs through Reparameterization, Quadrature warp

## Overview
Boundary-aware warping is a differentiable rendering technique that computes correct gradients for Signed Distance Field (SDF) rendering with respect to geometric parameters (e.g., neural network weights) by reparameterizing the rendering integral [S1]. It solves the problem of incorrect gradients caused by visibility discontinuities (silhouettes) that naive automatic differentiation ignores [S1]. Unlike standard sphere tracing which only provides forward rendering, this method constructs a "warp" function that smoothly extends the boundary derivative to the entire image plane, replacing the difficult boundary integral with a tractable interior integral along the ray [S1].

## How it works
The method computes the gradient of the rendered image $I$ with respect to scene parameters $\theta$ by applying a change of variable to the rendering integral [S1]. This transforms the discontinuous rendering function into a continuous one, allowing standard automatic differentiation to work correctly [S1].

### Inputs and Outputs
*   **Inputs**:
    *   $\theta$: Geometric parameters (e.g., neural network weights) [S1].
    *   $\theta_0$: Reference parameter set where the derivative is computed (treated as constant during differentiation) [S1].
    *   $u$: Pixel coordinate in image space $\mathcal{U}$ [S1].
    *   $f(x; \theta)$: The Signed Distance Function [S1].
    *   Camera parameters (origin, direction, projection matrix) [G].
*   **Outputs**:
    *   $\partial_\theta I$: The gradient of the image intensity with respect to $\theta$ [S1].

### Data Structures
*   **Ray Trace Path $\mathcal{T}(u)$**: A list of 3D points $\{x_0, x_1, \dots, x_N\}$ and their corresponding distances $\{t_0, t_1, \dots, t_N\}$ along the ray $r(t) = \mathbf{o} + t\mathbf{d}$, where $x_i = \mathbf{o} + t_i \mathbf{d}$ [S1]. $x_N$ is the hit point where $f(x_N; \theta) \approx 0$ [S1].
*   **Derivative Tensor $G(x; \theta)$**: An $N \times 3$ matrix representing the 3D scene point derivative $\partial_\theta x$ [S1].

### Step-by-Step Method

1.  **Sphere Tracing**:
    For each pixel $u$, perform sphere tracing on $f(x; \theta)$ to find the intersection distance $t_0$ and the sequence of intermediate points $\mathcal{T}(u) = \{x_i\}_{i=0}^N$ [S1]. If no intersection is found, $t_0 = \infty$ and the warp is zero [S1].

2.  **Compute 3D Scene Point Derivative $G(x; \theta)$**:
    For each point $x_i$ on the ray, compute the derivative of the 3D position with respect to parameters $\theta$ using the implicit function theorem [S1]:
    $$
    G(x; \theta) := \partial_\theta x = -\frac{\partial_\theta f(x; \theta) \partial_x f(x; \theta)^T}{\|\partial_x f(x; \theta)\|^2} \in \mathbb{R}^{N \times 3}
    $$
    Here, $\partial_\theta f$ is the gradient of the SDF value with respect to parameters, and $\partial_x f$ is the spatial gradient of the SDF [S1].

3.  **Compute Projection Jacobian $\partial_x u$**:
    Compute the Jacobian mapping 3D space to pixel coordinates [S1]. For a perspective camera, this is the pseudo-inverse of the forward Jacobian $\partial_u x(u, t)$ [S1]:
    $$
    \partial_x u = (\partial_u x(u, t))^\dagger
    $$
    This maps the 3D derivative $G$ to pixel-space derivative $\partial_\theta u = G \partial_x u$ [S1].

4.  **Compute Silhouette Characteristic Function $\mathcal{S}(x)$**:
    For each intermediate point $x_i$ along the ray, compute a scalar value that is zero at silhouettes and positive elsewhere [S1]:
    $$
    \mathcal{S}(x_i) = |f(x_i; \theta)| + \lambda_d \left| \partial_x f(x_i; \theta)^T \partial_t x \right|
    $$
    where $\partial_t x$ is the ray direction $\mathbf{d}$ (normalized), and $\lambda_d > 0$ is a balancing parameter [S1].

5.  **Compute Harmonic Weights $w(x_i)$**:
    Assign weights to each point based on the characteristic function [S1]:
    $$
    w(x_i) = \mathcal{S}(x_i)^{-\gamma}
    $$
    where $\gamma > 2$ is an exponent parameter [S1].

6.  **Compute Quadrature Weights $w^q(x_i)$**:
    Approximate the integral along the ray using trapezoidal quadrature on the sphere tracer points [S1]:
    $$
    w^q(x_i) = w(x_i) \frac{(t_{i+1} - t_{i-1})}{2}
    $$
    For boundary points ($i=0$ or $i=N$), one-sided intervals are used [S1].

7.  **Compute the Quadrature Warp $\mathcal{V}^q(u; \theta)$**:
    Sum the weighted derivatives over all points in the trace path $\mathcal{T}(u)$ [S1]:
    $$
    \mathcal{V}^q(u; \theta) = \frac{\sum_{x_i \in \mathcal{T}(u)} w^q(x_i) G(x_i; \theta) \partial_x u}{\sum_{x_i \in \mathcal{T}(u)} w^q(x_i)}
    $$
    This $\mathcal{V}^q$ is a biased estimator of the continuous integral warp $\mathcal{V}^{\text{int}}$, but converges to it at silhouettes [S1].

8.  **Compute Gradient**:
    The rendering gradient is computed by differentiating the reparameterized integral [S1]:
    $$
    \partial_{\theta} I = \int_{\mathcal{U}} \partial_{\theta} [L(T(u, \theta), \theta) |\det(\partial_u T(u, \theta))|] du
    $$
    where the change of variable is $T(u, \theta) = u + (\theta - \theta_0) \mathcal{V}(u, \theta)$ [S1]. In practice, standard automatic differentiation applied to this reparameterized integral yields the correct gradient [S1].

### Parameters
*   $\lambda_d$: Positive scalar balancing SDF value and ray alignment in $\mathcal{S}(x)$. Typical value: $1e-1$ [S1].
*   $\gamma$: Exponent for harmonic weights. Must be $> 2$. Typical value: $4.0$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def boundary_aware_warp_gradient(ray_origin, ray_dir, sdf, sdf_params, 
                                 camera_matrix, max_steps, max_distance, epsilon, 
                                 lambda_d=0.1, gamma=4.0):
    """
    Computes the boundary-aware warp V^q for a single ray.
    The final image gradient is obtained by applying standard AD to the 
    reparameterized integral [S1].
    """
    # 1. Sphere Tracing
    t = 0.0
    points = []
    distances = []
    
    for _ in range(max_steps):
        if t > max_distance:
            break
        p = ray_origin + t * ray_dir
        d_val = sdf(p, sdf_params)
        points.append(p)
        distances.append(t)
        if d_val < epsilon:
            break
        t += d_val
            
    if not points or sdf(points[-1], sdf_params) >= epsilon:
        return np.zeros_like(sdf_params)

    # 2-7. Compute Derivatives, Weights, and Warp
    weighted_sum_derivative = np.zeros_like(sdf_params)
    sum_weights = 0.0
    
    for i, p in enumerate(points):
        f_val = sdf(p, sdf_params)
        grad_f_x = np.gradient(sdf, p, sdf_params)  # Standard AD [G]
        grad_f_theta = np.gradient(sdf, p, sdf_params, axis='params')  # Standard AD [G]
        
        # 3. Projection Jacobian (3x2 matrix mapping pixel deltas to 3D space)
        # Computed as pseudo-inverse of forward Jacobian [S1]
        jacobian_x_u = np.linalg.pinv(compute_forward_jacobian(p, camera_matrix))
        
        # 4. Silhouette Characteristic Function
        dot_prod = np.dot(grad_f_x, ray_dir)
        S_x = abs(f_val) + lambda_d * abs(dot_prod)
        
        # 5. Harmonic Weights
        w_x = S_x ** (-gamma)
            
        # 6. Quadrature Weights (Trapezoidal rule)
        if i == 0:
            dt = (distances[1] - distances[0]) / 2.0
        elif i == len(points) - 1:
            dt = (distances[-1] - distances[-2]) / 2.0
        else:
            dt = (distances[i+1] - distances[i-1]) / 2.0
                
        w_q_x = w_x * dt
        
        # 2. 3D Scene Point Derivative G(x)
        grad_f_x_norm_sq = np.dot(grad_f_x, grad_f_x)
        if grad_f_x_norm_sq < 1e-8:
            G_x = np.zeros_like(grad_f_theta)
        else:
            # G(x) = - (grad_f_theta outer grad_f_x) / ||grad_f_x||^2
            G_x = - (grad_f_theta.reshape(-1, 1) * grad_f_x.reshape(1, -1)) / grad_f_x_norm_sq
            
        # Project to pixel space: G_u = G_x @ jacobian_x_u
        G_u = G_x @ jacobian_x_u
        
        weighted_sum_derivative += w_q_x * G_u
        sum_weights += w_q_x
        
    if sum_weights < 1e-8:
        return np.zeros_like(sdf_params)
        
    # 7. Quadrature Warp
    warp_V = weighted_sum_derivative / sum_weights
    return warp_V

def compute_forward_jacobian(p, camera_matrix):
    # Returns 2x3 matrix: partial u / partial x [G]
    K = camera_matrix[:3, :3]
    # Simplified perspective projection Jacobian
    inv_K = np.linalg.inv(K)
    x, y, z = p
    return inv_K[:2, :3] * np.array([[1, 0, -x/z], [0, 1, -y/z]])
```

## Subtopics

### Integral Warp $\mathcal{V}^{\text{int}}$
The continuous theoretical definition of the warp as an integral along the ray. It is the limit of the quadrature warp as the number of sphere tracer points approaches infinity [S1]. It sets it apart by providing the exact boundary-consistent velocity field, but it is not directly computable. Choose it as the mathematical target when analyzing convergence properties [S1].

### Quadrature Warp $\mathcal{V}^q$
The practical, discrete estimator of the integral warp using trapezoidal quadrature on sphere tracer points. It sets it apart by being directly computable from the forward trace without additional sampling. Choose it for implementation in differentiable renderers [S1].

## Operating characteristics
*   **Time Complexity**: Dominated by sphere tracing and the evaluation of SDF gradients. The warp computation adds a linear pass over the sphere tracer points per pixel [S1].
*   **Memory Complexity**: Requires storing the sphere trace path $\mathcal{T}(u)$ for each pixel to compute quadrature weights in the backward pass [S1]. Not given in the sources.
*   **Measured Performance**: The method reduces both compute and memory burden of the backward pass by allowing a top-$k$ subset of sphere tracer points to be used for quadrature [S1].
*   **Strengths**: Provides correct gradients for silhouettes, enabling stable optimization of neural SDFs. It avoids the technical difficulty of sampling the boundary directly [S1].
*   **Limitations**: The quadrature warp is a biased estimator away from silhouettes. It requires $C_1$ continuity of the SDF [S1].
*   **When to use**: When differentiating through SDF rendering with respect to geometric parameters, especially when silhouettes are present and naive autodiff fails [S1].
*   **When not to use**: For non-differentiable rendering or when gradients w.r.t. geometry are not required [G].

## Background
The method originates from the paper "Differentiable Rendering of Neural SDFs through Reparameterization" by Li et al. (2022) [S1]. It addresses the issue that naive automatic differentiation of Monte Carlo rendering integrals produces incorrect gradients due to Dirac deltas at visibility discontinuities [S1]. The approach builds on the reparameterization trick for integrals with moving boundaries [Loubet et al. 2019] and extends it to SDFs using the implicit function theorem [S1].

## Sources
[S1] Differentiable Rendering of Neural SDFs through Reparameterization, https://doi.org/10.1145/3550469.3555397, fetched 2026-10-26
