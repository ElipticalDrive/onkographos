# À-trous Cross-Bilateral Filtering

Also called: Cross-Bilateral Filter, spatiotemporal gradient filtering

## Overview
À-trous cross-bilateral filtering is a spatial filtering technique applied to gradients and their associated first and second moment buffers in inverse rendering, implemented as a sequence of à-trous filters to enable fast optimization on regular 2D or 3D grids [S1]. It differs from standard bilateral filters by using the underlying parameter values $\theta$ rather than the noisy gradient values themselves for the edge-stopping data term, which prevents over-smoothing across parameter discontinuities while maintaining bounded step sizes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Gradients $\nabla_\theta f_t$ and associated moment buffers $m_t$ (first moment) and $v_t$ (second moment) defined on a regular 2D or 3D grid [S1].
*   **Output:** Filtered gradients and moments $\tilde{\nabla}_\theta f_t, \tilde{m}_t, \tilde{v}_t$ [S1].

**Data Structures:**
*   The method operates on tensors representing the grid [S1]. For 2D, the grid is $H \times W$; for 3D, it is $H \times W \times D$ [S1].
*   Buffers $m_t$ and $v_t$ have the same shape and data type as the parameters $\theta$ and gradients [S1].

**Parameters:**
*   $F$: Number of à-trous filters in the sequence. Typical values: $F=5$ for texture recovery, $F=3$ for volume recovery and Laplacian smoothing [S1].
*   $\sigma_d$: Data term scale for the bilateral filter. Typical values: $0.1$ for texture recovery, $0.001$ for albedo $\rho$ and $0.2$ for density $\sigma_t$ in volume recovery [S1].
*   $\beta_1$: Temporal filtering coefficient for $m_t$. Typical value: $0.2$. Range: $(0.2, 0.5)$ [S1].
*   $\beta_2$: Temporal filtering coefficient for $v_t$. Set satisfying $1-\beta_1 = 1-\beta_2$ [S1].
*   $\sigma_s$: Controls the scale of the spatial weight $w_s$. Implicitly determined by $F$ in the à-trous implementation [S1].

**Method Steps:**

1.  **Temporal Filtering:**
    Update the moment buffers using exponential moving averages [G]:
    $$ m_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1) \nabla_\theta f_t $$
    $$ v_t \leftarrow \beta_2 v_{t-1} + (1-\beta_2) (\nabla_\theta f_t)^2 $$
    [G] If $t=0$, initialize $m_0 = 0, v_0 = 0$.

2.  **Spatial Filtering via À-trous Cross-Bilateral Filter:**
    Apply a sequence of $F$ à-trous cross-bilateral filters to the gradients and the moment buffers [S1]. The filter function for a function $h$ is defined as:
    $$ \tilde{h}(x) = \frac{1}{z(x)} \int_{\Omega} h(y) w_s(x,y) w_d(\theta(y),\theta(x)) dy $$
    where:
    *   $x, y$ are spatial coordinates in the domain $\Omega$ [S1].
    *   $w_s(x,y) = \exp(-||x-y||/\sigma_s)$ is the spatial isotropic low-pass filter weight [S1].
    *   $w_d(\theta_x,\theta_y) = \exp(-||\theta_x-\theta_y||/\sigma_d)$ is the data term weight preventing smoothing across discontinuities [S1].
    *   $z(x) = \int_{\Omega} w_s(x,y) w_d(\theta(y),\theta(x)) dy$ is the normalization term [S1].

    In the discrete à-trous implementation:
    *   For each of the $F$ passes, use a dilated kernel [S1]. For 2D, use a $3 \times 3$ kernel with dilation factor $d$ increasing with the pass index (e.g., $1, 2, 4, \dots$) [S1]. For 3D, use a $3 \times 3 \times 3$ kernel with similar dilation [S1].
    *   The number of filters $F$ indirectly specifies the effective spatial standard deviation $\sigma_s$ [S1].
    *   **Crucial Constraint:** Use the **same** parameter values $\theta$ for the data term $w_d$ in all filtering operations (gradients, $m_t$, and $v_t$) [S1].

3.  **Postfiltering:**
    Apply the same cross-bilateral filter sequence to both $m_t$ and $v_t$ to obtain $\tilde{m}_t$ and $\tilde{v}_t$ [S1]. This ensures the ratio $|\tilde{m}_t|/\tilde{v}_t < 1$ is bounded, preventing instability [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def atrous_cross_bilateral_filter(h, theta, sigma_s, sigma_d, kernel_size=3, dilation=1):
    """
    Applies a single pass of the discrete à-trous cross-bilateral filter.
    h: 2D or 3D array of values to filter.
    theta: 2D or 3D array of parameter values.
    sigma_s: Spatial weight scale.
    sigma_d: Data weight scale.
    kernel_size: Spatial kernel dimension (3).
    dilation: Spacing between sampled neighbors.
    """
    filtered = [[0.0 for _ in range(h.shape[1])] for _ in range(h.shape[0])]
    if len(h.shape) == 3:
        filtered = [[[0.0 for _ in range(h.shape[2])] for _ in range(h.shape[1])] for _ in range(h.shape[0])]
        
    half = kernel_size // 2
    dims = len(h.shape)
    
    # Generate all kernel offsets
    offsets = []
    for _ in range(dims):
        offsets.append(range(-half, half + 1))
        
    import itertools
    for idx in itertools.product(*[range(h.shape[i]) for i in range(dims)]):
        num = 0.0
        den = 0.0
        for offset in itertools.product(*offsets):
            # Compute neighbor coordinates with dilation
            neighbor = tuple(idx[i] + offset[i] * dilation for i in range(dims))
            # Clamp to grid boundaries
            neighbor = tuple(max(0, min(neighbor[i], h.shape[i] - 1)) for i in range(dims))
            
            # Spatial weight
            dist_sq = sum((idx[i] - neighbor[i]) ** 2 * (dilation ** 2) for i in range(dims))
            w_s = math.exp(-math.sqrt(dist_sq) / sigma_s)
            
            # Data weight
            diff = [h[i] - theta[i] for i in range(dims)] # Note: theta is scalar per pixel in general, but here we assume vector/multi-channel or scalar. 
            # For scalar parameters, norm is absolute difference. For vectors, use Euclidean.
            # Assuming scalar or channel-wise independent filtering as per standard inverse rendering grids:
            theta_diff = abs(theta[idx] - theta[neighbor]) if isinstance(theta[idx], (int, float)) else math.sqrt(sum((theta[idx][c] - theta[neighbor][c])**2 for c in range(len(theta[idx]))))
            w_d = math.exp(-theta_diff / sigma_d)
            
            weight = w_s * w_d
            num += h[neighbor] * weight
            den += weight
            
        filtered[idx] = num / den if den > 1e-8 else h[idx]
        
    return filtered

def filter_gradients_and_moments(grads, m, v, theta, F, sigma_d, sigma_s, beta1, beta2, prev_m, prev_v):
    """
    Performs spatiotemporal gradient filtering using à-trous cross-bilateral filtering.
    """
    # 1. Temporal Filtering
    if beta1 > 0:
        m = [[prev_m[i][j] * beta1 + (1 - beta1) * grads[i][j] for j in range(len(grads[0]))] for i in range(len(grads))]
        if len(grads.shape) == 3:
            m = [[[prev_m[i][j][k] * beta1 + (1 - beta1) * grads[i][j][k] for k in range(len(grads[0][0]))] for j in range(len(grads[0]))] for i in range(len(grads))]
    if beta2 > 0:
        v = [[prev_v[i][j] * beta2 + (1 - beta2) * grads[i][j]**2 for j in range(len(grads[0]))] for i in range(len(grads))]
        if len(grads.shape) == 3:
            v = [[[prev_v[i][j][k] * beta2 + (1 - beta2) * grads[i][j][k]**2 for k in range(len(grads[0][0]))] for j in range(len(grads[0]))] for i in range(len(grads))]
        
    # 2. Spatial Filtering (À-trous sequence)
    current_grads = grads
    current_m = m
    current_v = v
    
    for i in range(F):
        dilation = 2 ** i
        current_grads = atrous_cross_bilateral_filter(current_grads, theta, sigma_s, sigma_d, dilation=dilation)
        current_m = atrous_cross_bilateral_filter(current_m, theta, sigma_s, sigma_d, dilation=dilation)
        current_v = atrous_cross_bilateral_filter(current_v, theta, sigma_s, sigma_d, dilation=dilation)
        
    return current_grads, current_m, current_v
```

**Edge Cases and Pitfalls:**
*   Filtering only one of $m_t$ or $v_t$ violates the bound $|\tilde{m}_t|/\tilde{v}_t < 1$, resulting in much larger step sizes that significantly worsen recovery [S1].
*   Violating the constraint of using the same parameters $\theta$ for the data term $w_d$ in all filtering operations significantly degrades recovery and causes instability [S1].
*   Using higher values of $\beta_1, \beta_2$ increases temporal bias, slowing down convergence within limited iteration budgets [S1].

## Subtopics

### [Grid-based Implementation of Cross-Bilateral Filter](13144-grid-based-implementation-of-cross-bilateral-filter.md)
This method implements the cross-bilateral filter on regular 2D or 3D grids to enable real-time spatial filtering of gradients and associated buffers in inverse rendering. It differs from standard bilateral filters by decomposing the operation into a series of à-trous filters, which allows for fast optimization with a fixed number of non-zero elements per filter pass. It builds on [À-trous Cross-Bilateral Filtering](13139-trous-cross-bilateral-filtering.md).

### Purely Spatial Filtering
A configuration where temporal filtering is turned off by setting $\beta_1 = \beta_2 = 0$, making the optimizer memoryless and eliminating the need to maintain buffers $m_t$ and $v_t$ [S1]. This results in a 2/3rd reduction in memory usage compared to methods maintaining these buffers [S1]. Unlike Adam which makes constant sized steps, purely spatial filtering allows postfiltering to dynamically adjust learning rates, resulting in faster convergence [S1].

## Operating characteristics
*   **Time Complexity:** The à-trous implementation uses a fixed number of non-zero elements per filter pass, making it efficient [S1]. The method introduces little overhead (<4%) for both 2D and 3D filtering compared to baseline optimizers [S1].
*   **Memory Complexity:** Requires storage for gradients, $m_t$, and $v_t$, same as Adam [S1]. Purely spatial filtering reduces this by 2/3 [S1].
*   **Performance:** Tested on NVIDIA GeForce RTX 3080 GPU using Mitsuba 3 and PyTorch [S1].
*   **Strengths:** Recovers fine details better than Laplacian smoothing and standard bilateral filtering; less noisy than Adam in texture recovery; bounded steps ensure stability [S1].
*   **Limitations:** Requires careful tuning of $\sigma_d$ and $F$ per application (texture vs. volume) [S1].

## Background
The method is based on the cross-bilateral filter introduced by Eisemann and Durand [2004] and Petschnigg et al. [2004], adapted for inverse rendering by applying it to gradients and moments using parameter values for edge stopping [S1]. The à-trous implementation follows the approach of Dammertz et al. [2010] for efficient multi-scale filtering [S1]. The specific application to spatiotemporal gradient filtering for inverse rendering is detailed in [S1].

## Sources
[S1] Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering, https://doi.org/10.1145/3680528.3687606, fetched 2026-10-29
