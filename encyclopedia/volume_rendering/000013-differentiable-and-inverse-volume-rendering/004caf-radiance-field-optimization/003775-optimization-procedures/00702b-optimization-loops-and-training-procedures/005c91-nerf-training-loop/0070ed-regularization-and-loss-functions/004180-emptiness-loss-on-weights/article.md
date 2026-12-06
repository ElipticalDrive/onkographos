# Emptiness Loss on Weights

Also called: Emptiness loss on $w_i$, Empty Loss

## Overview
Emptiness Loss on Weights is a ray regularization technique that penalizes rendering weights in empty regions to push them toward zero [S1, S2]. It distinguishes itself from sibling methods like [Ray Density Entropy](8582-regnerf.md) and [Depth and Geometry Supervision](8727-depth-and-geometry-supervision.md) by directly minimizing the magnitude of weights in the background volume rather than enforcing distributional properties or explicit geometric consistency [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training rays $\mathcal{D}$, rendering weights $w(t)$ along each ray, estimated surface depth $z(\mathbf{r})$, empty region boundary offset $\epsilon$, and nearest sampling point $t_n$ [S1].
*   **Output:** Scalar loss $\mathcal{L}_{\text{empty}}$ [S1].

**Data Structures:**
*   $w(t)$: Rendering weight density function along the ray; discretized as $w_i$ at sample points $t_i$ [S1, S2].
*   $t_n$: Depth of the nearest sampling point on the ray [S1].
*   $z(\mathbf{r})$: Estimated surface depth for ray $\mathbf{r}$ [S1].

**Steps:**
1.  **Define Empty Region:** For each ray $\mathbf{r}$, identify the interval $[t_n, z(\mathbf{r}) - \epsilon]$, which spans from the nearest sample to just before the surface region covered by $\mathcal{L}_{\text{near}}$ [S1].
2.  **Compute Integral:** Calculate the integral of the squared weights $(w(t))^2$ over this empty region [S1].
3.  **Expectation:** Average the integral over the training ray distribution $\mathcal{D}$ [S1].

**Formula:**
The emptiness loss is defined as [S1]:
$$ \mathcal{L}_{\text{empty}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{t_n}^{z(\mathbf{r})-\epsilon} (w(t))^2 dt \right] $$

Where:
*   $\mathbf{r}$ is a ray sampled from $\mathcal{D}$ [S1].
*   $t_n$ is the depth of the nearest sampling point [S1].
*   $z(\mathbf{r})$ is the estimated surface depth [S1].
*   $\epsilon$ is a small offset defining the surface region boundary [S1].
*   $w(t)$ is the rendering weight at depth $t$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def emptiness_loss(weights, depths, t_n, surface_depths, epsilon):
    """
    Computes Emptiness Loss on Weights.
    Args:
        weights: 2D list/array (num_rays, num_samples) of rendering weights w_i.
        depths: 2D list/array (num_rays, num_samples) of sample depths t_i.
        t_n: 1D list/array (num_rays,) of nearest sample depths.
        surface_depths: 1D list/array (num_rays,) of estimated surface depths z(r).
        epsilon: float, boundary offset.
    Returns:
        Scalar loss value approximating the expectation of the integral.
    """
    loss_sum = 0.0
    num_rays = len(weights)
    for i in range(num_rays):
        ray_loss = 0.0
        for j in range(len(weights[i])):
            t_i = depths[i][j]
            # Check if sample falls in empty region [t_n, z(r) - epsilon)
            if t_i >= t_n[i] and t_i < surface_depths[i] - epsilon:
                ray_loss += weights[i][j] ** 2
        loss_sum += ray_loss
    return loss_sum / num_rays
```

**Parameters:**
*   $\epsilon$: Small offset for the surface boundary [S1].
*   $t_n$: Nearest sampling point, determined by the ray sampling strategy [S1].

**Edge Cases and Pitfalls:**
*   **Biased Geometry Proxy:** The method performs poorly because $w_i$ in NeRF is a biased geometry proxy [S2].
*   **Depth Estimation Error:** The empty region definition relies on $z(\mathbf{r})$ [S1]; inaccurate depth estimates may incorrectly include surface points or exclude empty space, degrading regularization [G].

## Subtopics

### Ray Density Entropy
Encourages a unimodal distribution for ray densities, setting it apart by enforcing probabilistic structure rather than direct weight suppression. Choose it when a probabilistic interpretation of density is preferred. [Ray Density Entropy](8582-regnerf.md)

### Depth and Geometry Supervision
Uses explicit depth or normal constraints, setting it apart by prioritizing geometric accuracy over appearance-only regularization. Choose it when geometric fidelity is required. [Depth and Geometry Supervision](8727-depth-and-geometry-supervision.md)

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of rays and $S$ is the number of samples per ray, due to per-sample evaluation [G].
*   **Memory Complexity:** $O(N \cdot S)$ to store weights and depths during evaluation [G].
*   **Scaling:** Not given in the sources.
*   **Measured Performance:** Achieves 19.33 PSNR on DTU 3-view, performing worse than Model-C (20.01 PSNR) and AR-NeRF (20.07 PSNR) [S2].
*   **Strengths:** Directly targets empty space artifacts by penalizing background weights [S1].
*   **Limitations:** Underperforms compared to adaptive or entropy-based methods due to the biased nature of $w_i$ as a geometry proxy [S2].
*   **When to Use:** When simple background suppression is sufficient and advanced regularization is unnecessary [S1, S2].
*   **When Not to Use:** When high geometric fidelity or state-of-the-art PSNR is required, as it yields lower scores than AR-NeRF's ray density regularization [S2].

## Background
Emptiness Loss on Weights was introduced in the context of joint pose and dynamic radiance fields optimization for stereo endoscopic videos [S1]. It was later evaluated and compared against other ray density regularization techniques in the context of few-shot NeRF by Adaptive Rendering Loss Regularization (AR-NeRF) [S2]. The method is based on the intuition that rendering weights in empty regions should be minimized to prevent spurious geometry [S1].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
[S2] Few-shot NeRF by Adaptive Rendering Loss Regularization, https://core.ac.uk/download/708671746.pdf, fetched 2026-10-30
