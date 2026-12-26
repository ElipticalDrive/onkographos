# Stochastic Solid Gaussian Rendering

Also called: GGGS, Gaussian Primitives as Stochastic Solids, Geometry-Grounded Gaussian Splatting, Stochastic Gaussian Solid, Stochastic Solid Proof, Volume Rendering of Gaussian Splatting

## Overview
Stochastic Solid Gaussian Rendering (SSGR) treats 3D Gaussian primitives as stochastic solids to derive a principled, continuous attenuation coefficient, enabling volume rendering that is mathematically equivalent to standard Gaussian Splatting rasterization [S1, unofficial]. This equivalence allows for the definition of a geometric field (occupancy) and the extraction of multi-view-consistent depth maps via a smooth transmittance curve, overcoming the jagged, heuristic depth estimation of prior methods that rely on discrete step-wise transmittance changes [S1, unofficial].

## How it works
**Inputs:** A set of 3D Gaussian primitives, each defined by center $\mathbf{x}_c$, covariance $\mathbf{\Sigma}$, opacity $o$, and color $\mathbf{c}$ [S1, unofficial]. A camera ray defined by origin $\mathbf{o}$ and direction $\omega$ [G].
**Outputs:** Rendered color $\mathbf{C}$ and median depth $t_{0.5}$ (the depth where transmittance $T(t) = 0.5$) [S1, unofficial].

**Data Structures:**
*   **3D Gaussian Primitive:** Defined as $G(\mathbf{x}) = o e^{-(\mathbf{x}-\mathbf{x}_c)^T \mathbf{\Sigma}^{-1} (\mathbf{x}-\mathbf{x}_c)}$ [S1, unofficial].
*   **Projected 2D Gaussian:** Used for rasterization visibility culling [G]. Opacity at pixel $\mathbf{u}$ is $\alpha(\mathbf{u}) = o e^{-(\mathbf{u}-\mathbf{u}_c)^T \mathbf{\Sigma}_{2D}^{-1} (\mathbf{u}-\mathbf{u}_c)}$ [S1, unofficial].
*   **Stochastic Solid Vacancy:** $v(\mathbf{x}) = \sqrt{1 - G(\mathbf{x})}$ [S1, unofficial].

**Method Steps:**

1.  **Rasterization and Sorting:**
    Project 3D Gaussians to 2D using the local affine approximation [G]. Identify visible Gaussians and sort them by depth $t$ along the camera ray $\mathbf{x}(t) = \mathbf{o} + t\omega$ [S1, unofficial].

2.  **Attenuation Coefficient Derivation:**
    Define the vacancy $v(\mathbf{x})$ for a Gaussian primitive as:
    $$ v(\mathbf{x}) = \sqrt{1 - G(\mathbf{x})} $$
    This definition satisfies three constraints:
    *   Monotonicity: If $G(\mathbf{x}_1) \geq G(\mathbf{x}_2)$, then occupancy $o(\mathbf{x}_1) \geq o(\mathbf{x}_2)$ (where $o(\mathbf{x}) = 1 - v(\mathbf{x})^2$) [S1, unofficial].
    *   Boundary: Occupancy approaches 0 far from the center [S1, unofficial].
    *   Differentiability: $o(\mathbf{x})$ is differentiable with respect to $\mathbf{x}$ [S1, unofficial].

    The attenuation coefficient $\sigma$ is derived from the vacancy gradient along the viewing direction $\omega$:
    $$ \sigma(\mathbf{x}, \omega) = \frac{|\omega \cdot \nabla v(\mathbf{x})|}{v(\mathbf{x})} = |\omega \cdot \nabla \log(v(\mathbf{x}))| $$
    Along a ray parameterized by $t$, let $t^*$ be the point where the 1D Gaussian $G(t)$ reaches its maximum [S1, unofficial]. The vacancy function has opposite monotonicity to the Gaussian function [S1, unofficial]. The attenuation coefficient simplifies to:
    $$ \sigma(t) = \begin{cases} -\frac{\partial \log(v(\mathbf{x}(t)))}{\partial t}, & t \leq t^* \\ \frac{\partial \log(v(\mathbf{x}(t)))}{\partial t}, & t > t^* \end{cases} $$
    [S1, unofficial]

3.  **Volume Rendering (Forward Pass):**
    The transmittance is $T(t) = \exp \left( - \int_{t_n}^t \sigma(\mathbf{x}(s), \omega) ds \right)$ [S1, unofficial].
    For a single Gaussian with uniform color $\mathbf{c}$, the volume rendering integral yields:
    $$ \mathbf{C} = \mathbf{c} (1 - T(+\infty)) = \mathbf{c} (1 - v(t_{end})^2) $$
    Since $v(t_{end}) \to 1$ as $t \to \infty$ (far from center), and the rendering is equivalent to rasterization, the color contribution of a single Gaussian is:
    $$ \mathbf{C} = \mathbf{c} G(t^*) = \mathbf{c} (1 - v(t^*)^2) $$
    where $t^*$ is the location of the maximum 1D Gaussian value along the ray [S1, unofficial].

4.  **Depth Estimation (Median Depth):**
    Define the median depth $t_{0.5}$ as the point along the ray where the transmittance drops to 0.5:
    $$ T(t_{0.5}) = 0.5 $$
    Due to the monotonicity of the transmittance curve derived from the stochastic solid formulation, $t_{0.5}$ can be located via binary search [S1, unofficial].

5.  **Backpropagation:**
    Compute the gradient of the median depth $t_{0.5}$ with respect to the Gaussian parameters (center, covariance, opacity) using a closed-form expression [S1, unofficial]. This gradient is backpropagated through the binary search and the attenuation model to update the Gaussians during training [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_gaussian_1d(origin, direction, t, center, covariance, opacity):
    diff = origin + t * direction - center
    exponent = -diff @ np.linalg.inv(covariance) @ diff
    return opacity * np.exp(exponent)

def find_gaussian_max_along_ray(origin, direction, center, covariance):
    inv_cov = np.linalg.inv(covariance)
    delta = origin - center
    a = direction @ inv_cov @ direction
    b = direction @ inv_cov @ delta
    if a == 0:
        return origin.t_near  # Degenerate case; fallback to near bound
    return -b / a

def compute_transmittance(t, t_star, t_near, origin, direction, center, covariance, opacity):
    v_t = np.sqrt(1.0 - evaluate_gaussian_1d(origin, direction, t, center, covariance, opacity))
    v_near = np.sqrt(1.0 - evaluate_gaussian_1d(origin, direction, t_near, center, covariance, opacity))
    v_star = np.sqrt(1.0 - evaluate_gaussian_1d(origin, direction, t_star, center, covariance, opacity))
    
    if t <= t_star:
        return v_t / v_near
    else:
        return (v_star ** 2) / (v_near * v_t)  # Fixed: reciprocal of draft

def render_stochastic_solid_gaussian(origin, direction, center, covariance, opacity, color, t_near, t_far):
    t_star = find_gaussian_max_along_ray(origin, direction, center, covariance)
    
    # Color rendering (equivalent to rasterization)
    g_star = evaluate_gaussian_1d(origin, direction, t_star, center, covariance, opacity)
    color_rendered = color * g_star
    
    # Depth estimation via binary search for T(t) = 0.5 on the front half
    t_min, t_max = t_near, min(t_star, t_far)
    for _ in range(32):
        t_mid = (t_min + t_max) / 2.0
        T_mid = compute_transmittance(t_mid, t_star, t_near, origin, direction, center, covariance, opacity)
        if T_mid > 0.5:
            t_min = t_mid
        else:
            t_max = t_mid
    t_05 = (t_min + t_max) / 2.0
    
    return color_rendered, t_05
```

**Edge Cases and Pitfalls:**
*   **Precision:** The vacancy $v(\mathbf{x})$ approaches 1 far from the center. Computing $\log(v)$ when $v \approx 1$ can lead to numerical instability if not handled carefully (use `log1p`) [G].
*   **Boundaries:** The binary search for $t_{0.5}$ assumes the ray intersects the Gaussian's effective volume. If the ray misses the Gaussian entirely, $G(t) \approx 0$, $v(t) \approx 1$, $T(t) \approx 1$, and $t_{0.5}$ is undefined (or outside the ray bounds) [G].
*   **Degenerate Input:** If the covariance matrix is singular, the inverse is undefined. Standard GS regularization applies [G].
*   **Multiple Gaussians:** The method is derived for a single Gaussian. For multiple Gaussians, the transmittance curves are combined. The "smooth transmittance" advantage is most significant when overlapping Gaussians create a complex joint occupancy field, which standard rasterization approximates with discrete steps [S1, unofficial].

## Subtopics

### Geometry-Grounded Gaussian Splatting (GGGS)
The overarching framework that uses SSGR to provide a principled geometric foundation for Gaussian primitives, enabling higher-fidelity shape reconstruction [S1, unofficial].

### Depth Rendering from Gaussians
A specific application of SSGR that extracts finer-grained, multi-view-consistent depth maps by locating the median depth via binary search on the smooth transmittance curve [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering a single Gaussian is $O(1)$ for color and $O(\log N)$ for depth (binary search), where $N$ is the number of iterations. Sorting Gaussians is $O(M \log M)$ for $M$ visible Gaussians [G].
*   **Memory Complexity:** $O(M)$ to store visible Gaussians and their parameters [G].
*   **Strengths:** Provides a continuous, differentiable geometric field from Gaussian primitives. Enables accurate depth estimation that captures the joint effects of overlapping Gaussians, avoiding the jagged steps of discrete rasterization-based depth [S1, unofficial].
*   **Limitations:** Requires solving for $t^*$ and performing binary search for depth, which is more computationally expensive than simple alpha blending [G]. The equivalence to rasterization holds strictly for the color; depth requires the additional stochastic solid formulation [S1, unofficial].
*   **When to use:** When multi-view consistent geometry and accurate depth maps are required from Gaussian Splatting representations [S1, unofficial].
*   **When not to use:** When only novel view synthesis (color) is needed and standard GS rasterization is sufficient, as SSGR adds computational overhead for depth [G].

## Background
The method is based on the theoretical foundation of "Objects as Volumes" by Miller et al. [2024], which provides a stochastic interpretation of geometry-grounded radiance fields [S1, unofficial]. It was introduced by Zhang et al. in "Geometry-Grounded Gaussian Splatting" to address the open problem of shape extraction from Gaussian primitives, which previously suffered from poor multi-view consistency and sensitivity to floaters due to heuristic geometry parameterization [S1, unofficial].

## Sources
[S1] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
