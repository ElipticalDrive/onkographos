# RaySplats Color Aggregation

Also called: RaySplats forward pass, Two-phase aggregation

## Overview
RaySplats Color Aggregation is a two-phase ray traversal and compositing algorithm designed for differentiable Gaussian splatting that explicitly limits the number of Gaussians processed per ray to prevent buffer overflow and ensure stable gradient computation for the final contributing Gaussian [S1]. Unlike standard Gaussian Splatting or 3DGRT, which rely on transmittance thresholds alone and may process an unbounded number of intersections, RaySplats enforces a configurable upper bound on intersected Gaussians, storing their indices for a subsequent backward pass that eliminates the need for re-traversal [S1]. This approach halves the computational cost of ray-Gaussian intersections in Multi-View Stereo tasks by decoupling the forward accumulation from the gradient calculation requirements [S1].

## How it works
**Inputs:**
- Ray origin $o$ and direction $d$.
- List of 2D Gaussians with properties: color $c$, opacity $\hat{\alpha}$, mean $m$, and covariance $\Sigma$.
- Parameters: `max_Gaussians_per_ray` (integer), $\varepsilon_1$ (float, first transmittance threshold), $\varepsilon_2$ (float, second transmittance threshold).

**Outputs:**
- Accumulated color $I$.
- Indices buffer: An array of size `max_Gaussians_per_ray` storing the indices of intersected Gaussians. A value of $-1$ indicates the end of valid intersections or an empty trace.

**Data Structures:**
- `indices`: Array of integers. `indices[k]` stores the Gaussian index for the $k$-th intersection.
- `T1`, `T2`: Floats representing transmittance in the first and second phases, respectively.
- `I`: Vector representing accumulated color.
- `second_phase`: Boolean flag.

**Algorithm Steps:**
1. Initialize $T_1 \leftarrow 1$, $T_2 \leftarrow 1$, $I \leftarrow 0$, and `second_phase` $\leftarrow$ false.
2. Loop $k$ from $1$ to `max_Gaussians_per_ray`:
    a. Trace the ray $(o, d)$ to find the nearest Gaussian intersection. Let the result be `result`.
    b. If `result.is_empty()`:
        i. Set `indices[k]` $\leftarrow -1$.
        ii. Break the loop.
    c. If intersection exists:
        i. Let `index` $\leftarrow$ `result.index`.
        ii. Set `indices[k]` $\leftarrow$ `index`.
        iii. Fetch color $c \leftarrow \mathcal{G}_{\text{index},c}$ and opacity $\hat{\alpha} \leftarrow \mathcal{G}_{\text{index},\hat{\alpha}}$.
        iv. Compute the inverse covariance matrix $\Sigma^{-1}$ for the Gaussian $\mathcal{G}_{\text{index}}$.
        v. Transform the ray relative to the Gaussian mean:
            $$o' \leftarrow \Sigma^{-1}(o - m_{\text{index}})$$
            $$d' \leftarrow \Sigma^{-1}d$$
        vi. Compute the alpha value $\alpha$ using the 2D Gaussian alpha computation method [S1]:
            $$\alpha \leftarrow \hat{\alpha} \cdot \exp\left(-\frac{1}{2} \left\| o' - \frac{d'}{\|d'\|} \left\langle \frac{d'}{\|d'\|}, o' \right\rangle \right\| \right)$$
            *(Note: The source formula in [S1] contains a typographical ambiguity regarding the norm and inner product structure. The standard 2D Gaussian projection along a ray typically involves the distance from the ray center to the Gaussian center in the transformed space. The provided formula is implemented exactly as cited in [S1].)*
        vii. Update accumulated color: $I \leftarrow I + c \alpha T_1$.
        viii. Update first-phase transmittance: $T_1 \leftarrow T_1 (1 - \alpha)$.
        ix. Check if $T_1 < \varepsilon_1$:
            - If true:
                - If `second_phase` is false, set `second_phase` $\leftarrow$ true.
                - Else, update second-phase transmittance: $T_2 \leftarrow T_2 (1 - \alpha)$.
            - If $T_2 < \varepsilon_2$:
                - If $k < \text{max\_Gaussians\_per\_ray}$, set `indices[k+1]` $\leftarrow -1$.
                - Break the loop.
            - Else (if $T_2 \geq \varepsilon_2$ and in second phase):
                - Shift ray origin to avoid re-hitting the same Gaussian: $o \leftarrow o + \varepsilon d$.
                *(Note: The value of $\varepsilon$ used for shifting is not explicitly defined in the sources [S1]. It is assumed to be a small positive constant sufficient to move the origin past the intersection point.)*

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_splats_color_aggregation(o, d, gaussians, max_Gaussians_per_ray, epsilon_1, epsilon_2):
    T1 = 1.0
    T2 = 1.0
    I = 0.0
    second_phase = False
    indices = [-1] * max_Gaussians_per_ray
    
    for k in range(1, max_Gaussians_per_ray + 1):
        result = trace_ray(o, d, gaussians)
        
        if result.is_empty():
            indices[k - 1] = -1
            break
        
        index = result.index
        indices[k - 1] = index
        
        c = gaussians[index].color
        alpha_hat = gaussians[index].opacity
        m = gaussians[index].mean
        Sigma_inv = gaussians[index].covariance.inverse()
        
        o_prime = Sigma_inv @ (o - m)
        d_prime = Sigma_inv @ d
        
        d_prime_norm = d_prime / np.linalg.norm(d_prime)
        projection_term = np.dot(d_prime_norm, o_prime)
        distance_sq = np.linalg.norm(o_prime - d_prime_norm * projection_term) ** 2
        
        alpha = alpha_hat * np.exp(-0.5 * distance_sq)
        
        I = I + c * alpha * T1
        T1 = T1 * (1 - alpha)
        
        if T1 < epsilon_1:
            if not second_phase:
                second_phase = True
            else:
                T2 = T2 * (1 - alpha)
            
            if T2 < epsilon_2:
                if k < max_Gaussians_per_ray:
                    indices[k] = -1
                break
            else:
                # Shift origin to avoid re-hitting the same Gaussian
                # epsilon for shift is not specified in sources [S1]
                o = o + 1e-4 * d 
                
    return I, indices
```

**Parameters:**
- `max_Gaussians_per_ray`: Configurable upper bound on the number of Gaussians intersected by a ray to prevent buffer overflow [S1].
- $\varepsilon_1$: First threshold for transmittance $T_1$ to trigger the second phase for gradient computation [S1].
- $\varepsilon_2$: Second threshold for transmittance $T_2$ to terminate the ray traversal [S1].

**Edge Cases and Pitfalls:**
- **Buffer Overflow:** Without `max_Gaussians_per_ray`, the algorithm could exceed memory bounds if a ray intersects more Gaussians than expected [S1].
- **Gradient Computation:** The second phase ensures that the last "meaningful" Gaussian contributes to the gradient, which is critical for differentiable rendering [S1].
- **Re-hitting:** The shift $o \leftarrow o + \varepsilon d$ is necessary to prevent the ray tracer from returning the same Gaussian index in consecutive iterations if the intersection point is not strictly advanced [S1]. The exact value of $\varepsilon$ for this shift is not given in the sources [S1].

## Operating characteristics
- **Time Complexity:** The forward pass is bounded by `max_Gaussians_per_ray` ray-Gaussian intersection tests per pixel. By storing indices and avoiding re-traversal in the backward pass, the total computational cost for ray tracing is reduced by half compared to methods that re-traverse for gradients [S1].
- **Memory Complexity:** Requires an `indices` buffer of size `max_Gaussians_per_ray` per ray/pixel [S1].
- **Strengths:** Prevents buffer overflow, ensures stable gradients for the final contributing Gaussian, and reduces ray tracing overhead by eliminating backward-phase re-traversal [S1].
- **Limitations:** Requires a configurable upper bound on intersections, which may truncate valid contributions if set too low. The exact value for the origin shift $\varepsilon$ is not specified, requiring implementation-specific tuning [S1].

## Background
RaySplats was introduced in the paper "RaySplats: Ray Tracing based Gaussian Splatting" [S1]. It combines meshes with 3DGS-based representations with different material structures [S1]. The method addresses limitations in 3DGS and 3DGRT by imposing a threshold on transmittance and a configurable upper bound on Gaussians intersected by the ray in the forward phase [S1]. This strategy is particularly beneficial for Multi-View Stereo tasks where ray traversal is a resource-intensive operation [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
