# RaySplat Gradient Computation

Also called: Backpropagation for Ray Traced Gaussian Splatting, Gradient of Ray-Splat Rendering

## Overview
RaySplat Gradient Computation provides the differentiable backward pass for 3D Gaussian Splatting when rendered via ray tracing instead of rasterization [S1]. It computes the gradients of a composite loss function with respect to the trainable Gaussian parameters (color, opacity logits, and geometric parameters) by analytically deriving the derivatives of the ray-marching alpha-compositing equation [S1]. It is distinguished from standard rasterized 3D Gaussian Splatting by its handling of the sorted intersection order along a ray and the specific recursive formulation for opacity gradients, which avoids the $O(N^2)$ complexity of naive differentiation while maintaining linear complexity $O(N)$ per ray [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A set of $N$ 3D Gaussians $\mathcal{G}$ intersecting a single ray, sorted by their intersection distance from the camera origin (index $i=1$ is closest) [S1].
*   For each Gaussian $i$: color $c_i \in \mathbb{R}^3$ (or per-channel scalar $c_i^*$), opacity logit $\bar{\alpha}_i \in \mathbb{R}$, and geometric parameters $\square_i$ (e.g., position $\mathbf{p}_i$, rotation quaternion $\mathbf{q}_i$, scale $\mathbf{s}_i$) which define the transformed origin $\mathbf{o}'$ and direction $\mathbf{d}'$ in the Gaussian's local frame relative to the ray [S1].
*   Rendered image intensity $I_{i,j}^*$ and reference image intensity $\hat{I}_{i,j}^*$ for all pixels $(i,j)$ [S1].
*   Loss weight $\lambda \in [0,1]$ for D-SSIM vs L2 balance [S1].
*   Image dimensions: height $h$, width $w$ [S1].

**Outputs:**
*   Gradients $\frac{d\mathcal{L}}{d c_i}$, $\frac{d\mathcal{L}}{d \bar{\alpha}_i}$, and $\frac{d\mathcal{L}}{d \square_i}$ for all trainable parameters of all intersecting Gaussians [S1].

### Data Structures
The method operates on per-ray data. For a single ray, the intersecting Gaussians are stored in a list or array sorted by depth [S1]. Two accumulator variables are maintained during the backward pass for opacity gradients: `grad_alpha_term` accumulates $\frac{dI}{d\alpha_{i-1}}(1 - \alpha_{i-1})$, and `transmittance_term` accumulates $\prod_{j=1}^{i-1} (1 - \alpha_j)$ [S1].

### Formulas and Definitions
The total loss $\mathcal{L}$ is the average of per-channel losses [S1]:
$$ \mathcal{L} = \frac{1}{3} (\mathcal{L}_R + \mathcal{L}_G + \mathcal{L}_B) $$
Each channel loss $\mathcal{L}_*$ combines L2 and D-SSIM components [S1]:
$$ \mathcal{L}_* = (1 - \lambda)\mathcal{L}_2^* + \lambda\mathcal{L}_{\text{D-SSIM}}^* $$
The gradient of the total loss with respect to any parameter $\square$ is [S1]:
$$ \frac{d\mathcal{L}}{d\square} = \sum_{i,j=1}^{h,w} \left( \frac{2(1 - \lambda)}{w \cdot h} (I_{i,j}^* - \hat{I}_{i,j}^*) - \frac{\lambda}{2} \cdot \frac{d\mathcal{L}_{\text{SSIM}}^*}{dI_{i,j}^*} \right) \frac{dI_{i,j}^*}{d\square} $$
where $I_{i,j}^*$ is the rendered intensity and $\hat{I}_{i,j}^*$ is the reference intensity at pixel $(i,j)$ for channel $*$ [S1].

The rendered intensity $I$ for a ray is computed via alpha compositing [S1]:
$$ I = \sum_{i \in \mathcal{N}} c_i \alpha_i \left( \prod_{j=1}^{i-1} (1 - \alpha_j) \right) $$
where $\mathcal{N}$ is the set of indices of intersecting Gaussians [S1].

The gradient of intensity $I$ with respect to color $c_i$ is [S1]:
$$ \frac{dI}{dc_i} = \begin{cases} \alpha_i \left( \prod_{j=1}^{i-1} (1 - \alpha_j) \right) & \text{if } i \in \mathcal{N} \\ 0 & \text{if } i \notin \mathcal{N} \end{cases} $$

The gradient of intensity $I$ with respect to opacity $\alpha_i$ is computed recursively [S1]:
For the first Gaussian ($i=1$), if $\alpha_1 \neq 1$:
$$ \frac{dI}{d\alpha_1} = \frac{c_1 - I}{1 - \alpha_1} $$
If $\alpha_1 = 1$, the "regular" formula (direct summation derivative) is used to avoid division by zero [S1].

For subsequent Gaussians ($i > 1$), if $\alpha_i \neq 1$:
$$ \frac{dI}{d\alpha_i} = \frac{\frac{dI}{d\alpha_{i-1}}(1 - \alpha_{i-1}) + (c_i - c_{i-1}) \left( \prod_{j=1}^{i-1} (1 - \alpha_j) \right)}{1 - \alpha_i} $$
If $\alpha_i = 1$, the "regular" formula is used [S1]. Note that if $\alpha_i=1$, transmittance for all subsequent Gaussians is 0, so they do not contribute to the forward pass or gradient accumulation for $k > i$ [S1].

The opacity $\alpha_i$ is defined as [S1]:
$$ \alpha_i = \sigma(\bar{\alpha}_i) \cdot e^{-\frac{1}{2} D_i^2} $$
where $\sigma(\bar{\alpha}_i) = \frac{1}{1 + e^{-\bar{\alpha}_i}}$ is the sigmoid function, and $D_i^2$ is the squared Mahalanobis distance of the ray from the Gaussian center in the transformed space [S1]:
$$ D_i^2 = \left\| \mathbf{o}' - \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \left\langle \frac{\mathbf{d}'}{\|\mathbf{d}'\|}, \mathbf{o}' \right\rangle \right\|^2 = \langle \mathbf{o}', \mathbf{o}' \rangle - \frac{\langle \mathbf{d}', \mathbf{o}' \rangle^2}{\langle \mathbf{d}', \mathbf{d}' \rangle} $$
Here, $\mathbf{o}'$ and $\mathbf{d}'$ are the ray origin and direction transformed into the Gaussian's local coordinate system defined by its position, rotation, and scale [S1].

The gradient of opacity $\alpha_i$ with respect to its logit $\bar{\alpha}_i$ is [S1]:
$$ \frac{d\alpha_i}{d\bar{\alpha}_i} = \sigma(\bar{\alpha}_i) (1 - \sigma(\bar{\alpha}_i)) \cdot e^{-\frac{1}{2} D_i^2} $$

The gradient of opacity $\alpha_i$ with respect to other trainable parameters $\square \neq \bar{\alpha}$ (geometric parameters) is [S1]:
$$ \frac{d\alpha_i}{d\square_i} = -\frac{1}{2} \sigma(\bar{\alpha}_i) \cdot e^{-\frac{1}{2} D_i^2} \cdot \frac{d D_i^2}{d\square_i} $$
where the gradient of the squared distance term is [S1]:
$$ \frac{d D_i^2}{d\square_i} = 2 \left\langle \mathbf{o}', \frac{d\mathbf{o}'}{d\square_i} \right\rangle - \frac{\frac{d}{d\square_i} (\langle \mathbf{d}', \mathbf{o}' \rangle^2) \cdot \langle \mathbf{d}', \mathbf{d}' \rangle - \langle \mathbf{d}', \mathbf{o}' \rangle^2 \cdot \frac{d}{d\square_i} (\langle \mathbf{d}', \mathbf{d}' \rangle)}{\langle \mathbf{d}', \mathbf{d}' \rangle^2} $$
The term $\frac{d}{d\square_i} (\langle \mathbf{d}', \mathbf{o}' \rangle^2)$ expands to $2 \langle \mathbf{d}', \mathbf{o}' \rangle \left( \langle \frac{d\mathbf{d}'}{d\square_i}, \mathbf{o}' \rangle + \langle \mathbf{d}', \frac{d\mathbf{o}'}{d\square_i} \rangle \right)$ and $\frac{d}{d\square_i} (\langle \mathbf{d}', \mathbf{d}' \rangle)$ expands to $2 \langle \mathbf{d}', \frac{d\mathbf{d}'}{d\square_i} \rangle$ [S1]. The derivatives $\frac{d\mathbf{o}'}{d\square_i}$ and $\frac{d\mathbf{d}'}{d\square_i}$ depend on the specific parameter $\square_i$ (position, rotation, scale) and the transformation matrix from world to local space [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def compute_ray_gradients(gaussians, rendered_I, ref_I, lambda_w, ssim_grad, h, w):
    """
    Computes gradients for a single ray.
    gaussians: List of dicts/objects sorted by depth (closest first).
               Each has: 'c' (color), 'bar_alpha' (opacity logit), 
               'o_prime', 'd_prime', 'grad_o_prime(param)', 'grad_d_prime(param)', 'id', 'geometric_params'.
    rendered_I: Scalar I for this ray.
    ref_I: Scalar I_hat for this ray.
    lambda_w: Lambda for D-SSIM.
    ssim_grad: Callable returning d(L_SSIM)/d(I) for the pixel.
    h, w: Image height and width.
    Returns: Dictionary of gradients for each Gaussian's parameters.
    """
    N = len(gaussians)
    dI_d_alpha = [0.0] * N
    T_list = [0.0] * N  # Stores product_{j=1}^{i-1} (1 - alpha_j)
    
    grad_alpha_term = 0.0
    transmittance_term = 1.0
    eps = 1e-6  # [G] numerical stability threshold for float comparison
    
    for i, g in enumerate(gaussians):
        o = g['o_prime']
        d = g['d_prime']
        d_sq = dot(o, o) - (dot(d, o)**2) / dot(d, d)
        alpha_i = sigmoid(g['bar_alpha']) * math.exp(-0.5 * d_sq)
        
        T_list[i] = transmittance_term
        
        if i == 0:
            if abs(1.0 - alpha_i) < eps:
                dI_d_alpha_i = g['c'] - rendered_I
            else:
                dI_d_alpha_i = (g['c'] - rendered_I) / (1.0 - alpha_i)
        else:
            if abs(1.0 - alpha_i) < eps:
                # Regular formula fallback for alpha_i = 1
                dI_d_alpha_i = g['c'] * transmittance_term
            else:
                c_prev = gaussians[i-1]['c']
                numerator = grad_alpha_term + (g['c'] - c_prev) * transmittance_term
                dI_d_alpha_i = numerator / (1.0 - alpha_i)
        
        dI_d_alpha[i] = dI_d_alpha_i
        grad_alpha_term = dI_d_alpha_i * (1.0 - alpha_i)
        transmittance_term = transmittance_term * (1.0 - alpha_i)
        
    # Loss gradient factor per pixel
    dL_SSIM_dI = ssim_grad(rendered_I)
    dL_dI = (2.0 * (1.0 - lambda_w) / (h * w)) * (rendered_I - ref_I) - (lambda_w / 2.0) * dL_SSIM_dI
    
    gradients = {}
    for i, g in enumerate(gaussians):
        o = g['o_prime']
        d = g['d_prime']
        d_sq = dot(o, o) - (dot(d, o)**2) / dot(d, d)
        sigma = sigmoid(g['bar_alpha'])
        exp_term = math.exp(-0.5 * d_sq)
        alpha_i = sigma * exp_term
        
        # Color gradient
        dc_i = alpha_i * T_list[i]
        gradients[g['id']]['c'] = dL_dI * dc_i
        
        # Opacity logit gradient
        d_alpha_d_bar = sigma * (1.0 - sigma) * exp_term
        gradients[g['id']]['bar_alpha'] = dL_dI * dI_d_alpha[i] * d_alpha_d_bar
        
        # Geometric parameter gradients
        d_alpha_d_sq = -0.5 * sigma * exp_term
        for param_name in g['geometric_params']:
            grad_o = g['grad_o_prime'](param_name)
            grad_d = g['grad_d_prime'](param_name)
            
            term1 = 2.0 * dot(o, grad_o)
            dot_do = dot(d, o)
            dot_dd = dot(d, d)
            
            d_dot_do_d_param = 2.0 * dot_do * (dot(grad_d, o) + dot(d, grad_o))
            d_dot_dd_d_param = 2.0 * dot(d, grad_d)
            
            numerator_term2 = d_dot_do_d_param * dot_dd - (dot_do**2) * d_dot_dd_d_param
            denominator_term2 = dot_dd**2
            term2 = numerator_term2 / denominator_term2
            
            d_D2_d_param = term1 - term2
            d_alpha_d_param = d_alpha_d_sq * d_D2_d_param
            gradients[g['id']][param_name] = dL_dI * dI_d_alpha[i] * d_alpha_d_param
            
    return gradients
```

### Parameters and Typical Values
*   $\lambda$: Weight for D-SSIM in the loss function. Not given in the sources.

### Edge Cases and Pitfalls
*   **Division by Zero:** If $\alpha_i = 1$ for any $i$, the denominator $(1 - \alpha_i)$ in the opacity gradient formulas becomes zero. The method specifies using the "regular" formula (direct derivative of the sum) in this case [S1]. For $i=1$, this is $c_1 - I$. For $i>1$, if $\alpha_i=1$, the transmittance for all subsequent Gaussians is 0, so the gradient simplifies to $c_i \cdot T_{i-1}$ [S1].
*   **Sorting:** The correctness of the gradient relies on the Gaussians being sorted by intersection distance. Gaussians must be sorted by intersection distance from the camera origin to ensure correct transmittance and gradient computation [S1].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray for the backward pass, where $N$ is the number of intersecting Gaussians. The recursive computation of $\frac{dI}{d\alpha_i}$ avoids the $O(N^2)$ complexity of naive differentiation [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides exact gradients for ray-traced Gaussian splatting, enabling differentiable training with ray-based visibility and occlusion [S1].
*   **Limitations:** Requires sorting Gaussians per ray, which can be costly if not optimized [S1].

## Background
RaySplat Gradient Computation is introduced in the paper "RaySplats: Ray Tracing based Gaussian Splatting" by Kopanas et al. (2021/2022 extensions) [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
