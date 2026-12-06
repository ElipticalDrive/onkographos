# Visibility Parameterization

Also called: Mixture of Logistics Visibility, NeuRay Visibility Parameterization, Visibility from occlusion probability

## Overview
Visibility Parameterization is a method to represent the visibility function $v(z)$ along a ray as a continuous, differentiable function using a neural network [S1]. It solves the problem of time-consuming sphere tracing for occlusion by replacing iterative ray-surface intersection tests with a learned MLP that maps surface point location and direction to visibility [S2]. It sets itself apart from recursive path tracing by directly decoding a feature vector into a mixture of logistic distributions that yields the occlusion probability CDF [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A visibility feature vector $\mathbf{g}$ (decoded from an input view's feature map) and a depth $z$ along the ray originating from the location of $\mathbf{g}$ [S1].
*   **Output:** The visibility value $v(z)$, the occlusion CDF $t(z)$, and the hitting probability density $h_i$ for sample points [S1].

**Data Structures:**
*   **Visibility Feature Map $\mathbf{G}$:** A 2D map where each element is a feature vector $\mathbf{g}$ [S1].
*   **MLP Decoder:** A neural network that takes $\mathbf{g}$ and outputs parameters for the mixture of logistics: means $\{\mu_i\}$, standard deviations $\{\sigma_i\}$, and mixing weights $\{w_i\}$ [S1].

**Parameters:**
*   $N_l$: Number of logistic distributions in the mixture. Typical value: 2 [S1].
*   $K_t$: Number of sample points on the test ray [S1].

**Formulas:**
1.  **Visibility Definition:**
    $$v(z) = 1 - t(z)$$
    where $t(z)$ is the occlusion probability CDF [S1].

2.  **Occlusion CDF (Mixture of Logistics):**
    $$t(z;\{\mu_i,\sigma_i,w_i\})=\sum_{i=1}^{N_{l}} w_i S\left(\frac{z-\mu_i}{\sigma_i}\right)$$
    where $S(\cdot)$ is the sigmoid function, $\mu_i$ is the mean, $\sigma_i$ is the standard deviation, and $w_i$ is the mixing weight with $\sum w_i = 1$ [S1].

3.  **Alpha Value (from CDF):**
    The alpha value $\alpha_k$ for a sample interval is derived from the CDF [S1]. For a depth range $(z_0, z_1)$, it is computed as:
    $$\alpha(z_0, z_1) = \frac{t(z_1) - t(z_0)}{1 - t(z_0)}$$
    [S1].

4.  **Hitting Probability Density:**
    $$h_{i}=\prod _{k=1}^{i-1} (1-\alpha _k)\alpha _i$$
    where $\alpha_k$ is the alpha value derived from the distribution for the $k$-th interval [S1].

5.  **Final Color Aggregation:**
    $$\bm {c}=\sum _{i=1}^{K_t} \bm {c}_{i} h_{i}$$
    where $\bm {c}_{i}$ is the local feature or color at sample point $i$ [S1].

**Steps:**
1.  Decode the visibility feature vector $\mathbf{g}$ using an MLP to obtain parameters $\{\mu_i, \sigma_i, w_i\}$ for $i=1 \dots N_l$ [S1].
2.  For a given depth $z$, compute the occlusion CDF $t(z)$ using the mixture of logistics formula [S1].
3.  Compute visibility $v(z) = 1 - t(z)$ [S1].
4.  For rendering, compute alpha values $\alpha_k$ for consecutive sample intervals along the ray using the CDF difference formula [S1].
5.  Compute hitting probabilities $h_i$ using the product formula [S1].
6.  Aggregate colors $\bm{c}_i$ weighted by $h_i$ to produce the final pixel color [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    """Standard sigmoid function."""
    return 1.0 / (1.0 + math.exp(-x))

def compute_occlusion_cdf(z, mus, sigmas, weights):
    """Compute the occlusion CDF t(z) for a given depth z."""
    t_z = 0.0
    for i in range(len(mus)):
        t_z += weights[i] * sigmoid((z - mus[i]) / sigmas[i])
    return t_z

def render_ray(sample_depths, sample_colors, mus, sigmas, weights):
    """Render a ray by aggregating colors weighted by hitting probabilities."""
    K_t = len(sample_depths)
    
    # Precompute CDF values for all sample points
    t_values = [compute_occlusion_cdf(z, mus, sigmas, weights) for z in sample_depths]
    
    # Compute alpha for each interval (z_{i-1}, z_i)
    # For i=0, assume z_0 = 0.0
    alphas = []
    z_prev = 0.0
    t_prev = compute_occlusion_cdf(z_prev, mus, sigmas, weights)
    
    for i in range(K_t):
        z_curr = sample_depths[i]
        t_curr = t_values[i]
        denom = 1.0 - t_prev
        alpha_i = (t_curr - t_prev) / denom if denom > 1e-6 else 0.0
        alphas.append(alpha_i)
        t_prev = t_curr
        
    # Compute hitting probabilities h_i = alpha_i * prod_{k=0}^{i-1} (1 - alpha_k)
    final_color = 0.0
    prod_survival = 1.0
    for i in range(K_t):
        alpha_i = alphas[i]
        h_i = prod_survival * alpha_i
        final_color += sample_colors[i] * h_i
        prod_survival *= (1.0 - alpha_i)
        
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Precision:** The product formula for hitting probabilities can suffer from underflow if many intervals have high alpha values. [G] Use log-space arithmetic or iterative updates if numerical stability is an issue.
*   **Boundaries:** The CDF $t(z)$ must be non-increasing and $0 \le v(z) \le 1$. The mixture of logistics ensures $t(z)$ is monotonic if weights are positive and sum to 1. [S1]
*   **Degenerate Input:** If $\sigma_i$ is very small, the logistic distribution becomes a step function, potentially causing discontinuities in gradients. [G] Add a small epsilon to $\sigma_i$ during training.

## Subtopics

### NeuRay Coarse-to-Fine Sampling
A method to accelerate rendering by computing a coarse hitting probability $\hat{h}_i$ from NeuRay to identify relevant sample points, avoiding feature aggregation on empty points [S1]. It sets itself apart by using input view visibility to estimate test ray occupancy without full fine-grained sampling [S1]. Choose it when rendering speed is critical and the scene has large empty regions [S1]. Link: [NeuRay](16669-neuray.md).

**Definition:**
Uses a coarse hitting probability $\hat{h}_i$ to identify points with large probability, sampling fine points only around these locations for feature aggregation [S1].

**Steps:**
1.  Compute alpha value $\tilde{\alpha}$ in depth range $(z_0, z_1)$ on an input ray [S1].
2.  Compute coarse alpha $\hat{\alpha}_i$ for point $p_i$ on test ray [S1].
3.  Compute coarse hitting probability $\hat{h}_i$ [S1].
4.  Use $\hat{h}_i$ to identify points with large probability [S1].
5.  Sample fine points around these locations for feature aggregation [S1].

**Formulas:**
1.  **Alpha Value on Input Ray:**
    $$\tilde {\alpha }(z_0,z_1)=\frac {t(z_1)-t(z_0)}{1-t(z_0)}$$
    [S1].

2.  **Coarse Alpha:**
    $$\hat {\alpha }_{i}=\frac {\sum _{j}\tilde {\alpha }_{i,j}(z_{i,j},z_{i,j}+l_i) v_{i,j}}{\sum _{j} v_{i,j}}$$
    where $j$ indexes input views, $z_{i,j}$ is depth on view $j$, $l_i$ is distance to next point, and $v_{i,j}$ is visibility [S1].

3.  **Coarse Hitting Probability:**
    $$\hat {h}_{i}=\prod _{k=1}^{i-1} (1-\hat {\alpha }_k)\hat {\alpha }_i$$
    [S1].

**Parameters:**
*   $l_i$: Distance between point $p_i$ and its subsequent point $p_{i+1}$ on the test ray [S1].

**Pitfalls:**
*   The consistency loss $\ell_{consist} = \frac{1}{K_t}\sum_{i=1}^{K_t} CE(\tilde{h}_i, h_i)$ is used to enforce consistency between coarse and fine hitting probabilities [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is faster than sphere tracing because it replaces iterative tracing with MLP decoding [S2]. The MLP decoding complexity is $O(N_l)$ per sample point [S1].
*   **Memory Complexity:** Requires storing the visibility feature map $\mathbf{G}$ and the MLP parameters [S1].
*   **Measured Performance:** On synthetic objects, NeuRay achieves higher PSNR and SSIM than baselines like PixelNeRF and MVSNeRF [S1]. On real objects (DTU), it also shows improvements [S1].
*   **Strengths:** Compact representation, differentiable, avoids expensive tracing [S2].
*   **Limitations:** Functions as a generalization method that uses a pre-trained network and a fixed number of working views ($N_w=8$); performance depends on input view quality and feature map resolution [S1].
*   **When to use:** When indirect illumination needs to be modeled efficiently and differentiability is required [S2].
*   **When not to use:** If real-time rendering with very limited memory is required and the scene is simple enough for traditional ray tracing [S2].

## Background
Developed in "Neural Rays for Occlusion-aware Image-based Rendering" (CVPR 2022) [S1] and "Modeling Indirect Illumination for Inverse Rendering" (CVPR 2022) [S2]. It was created to address the computational cost of sphere tracing in inverse rendering and image-based rendering [S2]. It is used in general radiance field rendering via MLPs, specifically within the NeuRay framework [S1].

## Sources
[S1] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26
[S2] Modeling Indirect Illumination for Inverse Rendering, https://doi.org/10.1109/cvpr52688.2022.01809, fetched 2026-10-26
