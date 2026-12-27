# Surface-Concentrated Opacity

Also called: Scale-Invariant Density Parameterization

## Overview
Surface-Concentrated Opacity is an opacity formulation that encourages transparent free space and early termination at compact surfaces, combined with a scale-invariant density parameterization [S1, unofficial]. It replaces prior softplus density activation, which does not address scale-invariant gradient biases [S1, unofficial]. It sets itself apart from alternatives by canceling the dependency on segment length in the gradient, ensuring that cells of equal opacity receive identically scaled gradients regardless of their size [S1, unofficial]. This prevents the systematic bias against finely tiled surface detail and reduces floaters and persistent haze in large empty cells [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The loss gradient with respect to the opacity of a sample, $\frac{\partial L}{\partial \alpha_i}$, and the current opacity value $\alpha_i$ [S1, unofficial].
*   **Output:** The gradient with respect to the optimized density parameter $\rho$, $\frac{\partial L}{\partial \rho}$ [S1, unofficial].

**Data Structures**
*   **Optimized Parameter $\rho$:** A scalar value stored per cell or site [S1, unofficial]. The physical density $\sigma$ is derived from $\rho$ [S1, unofficial].
*   **Opacity $\alpha_i$:** Computed as $\alpha_i = 1 - e^{-\sigma_i \delta_i}$, where $\delta_i$ is the segment length representing the distance to a cell's Voronoi neighbor [S1, unofficial].

**Steps**
1.  Compute the current opacity $\alpha_i$ for the cell using the current density $\sigma_i = \exp(\rho_i)$ and segment length $\delta_i$ [S1, unofficial].
2.  Calculate the scale-invariant scaling term $(1 - \alpha_i) \ln \frac{1}{1 - \alpha_i}$ [S1, unofficial].
3.  Multiply the incoming gradient $\frac{\partial L}{\partial \alpha_i}$ by this term to obtain $\frac{\partial L}{\partial \rho}$ [S1, unofficial].

**Formulas**
The core mechanism is the reparameterization of density:
$$ \sigma = \exp(\rho) $$
This implies the derivative:
$$ \frac{\partial \sigma}{\partial \rho} = \sigma $$
The gradient with respect to the optimized parameter $\rho$ is derived as follows:
1.  Chain rule from Loss to $\rho$:
    $$ \frac{\partial L}{\partial \rho} = \frac{\partial L}{\partial \sigma_i} \frac{\partial \sigma_i}{\partial \rho} = \frac{\partial L}{\partial \sigma_i} \sigma_i $$
2.  Substitute the gradient w.r.t density $\frac{\partial L}{\partial \sigma_i} = \frac{\partial L}{\partial \alpha_i} \delta_i (1 - \alpha_i)$ [S1, unofficial]:
    $$ \frac{\partial L}{\partial \rho} = \left( \frac{\partial L}{\partial \alpha_i} \delta_i (1 - \alpha_i) \right) \sigma_i $$
3.  Use the identity $\sigma_i \delta_i = -\ln(1 - \alpha_i)$ [S1, unofficial]:
    $$ \frac{\partial L}{\partial \rho} = \frac{\partial L}{\partial \alpha_i} (1 - \alpha_i) \ln \frac{1}{1 - \alpha_i} $$
Where $L$ is the loss, $\alpha_i$ is the opacity of sample $i$, $\delta_i$ is the segment length, $\sigma_i$ is the physical density, and $\rho_i$ is the optimized parameter.

**Parameters**
*   **Scale-invariant density parameterization:** The use of $\sigma = \exp(\rho)$ is the key parameter choice [S1, unofficial]. It avoids biases caused by varying cell sizes [S1, unofficial]. Typical values for $\rho$ are not given in the sources.

**Edge Cases and Pitfalls**
*   **Floaters and Haze:** Using softplus density activation causes floaters and persistent haze because smaller cells require higher density for the same opacity but receive weaker gradients, while large cells in free space settle at low non-zero density [S1, unofficial]. This parameterization removes that bias [S1, unofficial].
*   **Gradient Scaling:** Unlike softplus, which scales gradient linearly with segment length $\delta_i$, this parameterization cancels segment length, treating small and large cells on equal footing [S1, unofficial].
*   **Optimization Stability:** The fixed-budget training setup optimizes site positions, densities, and textures at the target image resolution for the full training run, without pruning, densification, or progressive-resolution schedules [S1, unofficial]. This relies on the stability provided by the scale-invariant gradients [S1, unofficial].

## Operating characteristics
*   **Complexity:** The computation of the gradient is $O(1)$ per cell, involving basic arithmetic and logarithmic operations [G].
*   **Performance:** By encouraging a bimodal opacity distribution where cells are either near-transparent or near-opaque, it enables early ray termination [S1, unofficial]. The associated VoroTracing renderer reaches high quality with roughly half the cells (2.0M vs. 4.1M) compared to softplus models, and renders 2.1× faster than the fastest prior baseline while matching rasterized quality to within 0.2 dB [S1, unofficial].
*   **Strengths:** Eliminates the bias against small cells, reducing floaters and haze [S1, unofficial]. Allows for a fixed-budget training pipeline without structural heuristics like pruning or densification [S1, unofficial].
*   **Limitations:** The fixed cell budget remains a limitation in regions observed by few training views, where dense feature matching may provide too few reliable sites [S1, unofficial].

## Background
This method is introduced in the context of Differentiable Voronoi Ray Tracing [S1, unofficial]. It replaces prior softplus density activation, which leaves cells semi-transparent and causes floaters [S1, unofficial]. The approach is part of a broader design philosophy that includes surface-concentrated opacity, scale-invariant density parameterization, and simplified heuristic-free training to achieve real-time novel view synthesis speeds [S1, unofficial].

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
