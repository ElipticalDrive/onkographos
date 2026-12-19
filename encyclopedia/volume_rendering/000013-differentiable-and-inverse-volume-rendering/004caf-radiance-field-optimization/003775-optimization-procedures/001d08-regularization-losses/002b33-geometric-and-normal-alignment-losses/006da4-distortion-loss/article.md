# Distortion Loss

Also called: Distortion Loss for Surface Concentration, distloss

## Overview
Distortion Loss is a regularization term used in differentiable volume rendering to prevent "floaters" (small disconnected regions of volumetrically dense space) and "background collapse" (distant surfaces modeled as semi-transparent clouds close to the camera) [S1]. It minimizes the integral of distances between all pairs of points along the 1D step function parameterized by ray distances and weights, effectively encouraging the accumulated weights to concentrate around a single depth plane to model an opaque surface [S1][S2, unofficial][S4, unofficial]. Unlike depth supervision which compares rendered pixels to ground truth, Distortion Loss operates directly on the internal weight distribution of the volume rendering equation [S1]. It sets itself apart from its siblings by penalizing the spread of weights along the ray rather than geometric distances between points or normal consistency [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** For each ray, a set of $N$ sample positions (distances) $t$ and corresponding compositing weights $w$.
*   **Outputs:** A scalar loss value $\mathcal{L}_{\text{dist}}$ per ray (or batch), and its gradient with respect to $w$.

**Data Structures:**
*   $t$: Array of shape $(B, N+1)$ containing the near and far clipping distances for $N$ intervals along $B$ rays. $t_{i, k}$ is the start of interval $k$ for ray $i$. [S4, unofficial]
*   $w$: Array of shape $(B, N)$ containing the compositing weights for each interval. $w_{i, k} = T_{i, k} \alpha_{i, k}$, where $T$ is the accumulated transmittance and $\alpha$ is the opacity. [S4, unofficial]
*   $s$: Array of shape $(B, N+1)$ containing the normalized ray distances. [S1]

**Preprocessing (Normalization):**
The raw metric depth $t$ must be mapped to a bounded disparity-like coordinate $s \in [0, 1]$ to prevent distant intervals from being upweighted [S1][S4, unofficial]. The transformation is:
$$ s(t) = 1 - \frac{1}{1+t} $$
Let $s_{i, k}$ be the normalized distance for the $k$-th sample point on ray $i$. [S1]

**Formulas:**
The distortion loss is defined as the expected distance between two independent samples from the weight distribution [S5, unofficial][S8, unofficial]. It is decomposed into an inter-interval term and an intra-interval term [S1][S2, unofficial]:

$$ \mathcal{L}_{\text{dist}} = \mathcal{L}_{\text{inter}} + \mathcal{L}_{\text{intra}} $$

Where:
1.  **Inter-interval loss:** Penalizes the distance between midpoints of different intervals. [S1]
    $$ \mathcal{L}_{\text{inter}} = \sum_{k=0}^{N-1} \sum_{l=0}^{N-1} w_{i,k} w_{i,l} |m_{i,k} - m_{i,l}| $$
    Here, $m_{i,k}$ is the midpoint of the $k$-th interval in normalized space:
    $$ m_{i,k} = \frac{s_{i,k} + s_{i,k+1}}{2} $$

2.  **Intra-interval loss:** Penalizes the width of intervals carrying weight. [S1]
    $$ \mathcal{L}_{\text{intra}} = \frac{1}{3} \sum_{k=0}^{N-1} w_{i,k}^2 (s_{i,k+1} - s_{i,k}) $$

**Efficient O(N) Computation:**
The naive computation of the inter-interval term is $O(N^2)$, which consumes excessive GPU memory for large $N$ (e.g., >256 samples) [S2, unofficial]. An efficient $O(N)$ implementation uses prefix and suffix sums [S2, unofficial].

Let $m_k = \frac{s_k + s_{k+1}}{2}$. The inter-interval term can be rewritten by eliminating the diagonal ($k=l$) and exploiting symmetry:
$$ \mathcal{L}_{\text{inter}} = 2 \sum_{k=1}^{N-1} \sum_{l=0}^{k-1} w_k w_l (m_k - m_l) $$
$$ \mathcal{L}_{\text{inter}} = 2 \sum_{k=1}^{N-1} \left( w_k m_k \sum_{l=0}^{k-1} w_l - w_k \sum_{l=0}^{k-1} w_l m_l \right) $$

Define prefix sums for ray $i$:
*   $P_w[k] = \sum_{l=0}^{k-1} w_l$ [S2, unofficial]
*   $P_{wm}[k] = \sum_{l=0}^{k-1} w_l m_l$ [S2, unofficial]

Then:
$$ \mathcal{L}_{\text{inter}} = 2 \sum_{k=1}^{N-1} w_k (m_k P_w[k] - P_{wm}[k]) $$

**Gradient Computation:**
To backpropagate, we need $\frac{\partial \mathcal{L}_{\text{dist}}}{\partial w_k}$. [S2, unofficial]
The gradient of the intra-interval term is:
$$ \frac{\partial \mathcal{L}_{\text{intra}}}{\partial w_k} = \frac{2}{3} w_k (s_{k+1} - s_k) $$

The gradient of the inter-interval term with respect to $w_k$ is derived from the prefix/suffix sums [S2, unofficial]:
$$ \frac{\partial \mathcal{L}_{\text{inter}}}{\partial w_k} = 2 m_k \sum_{l=0}^{k-1} w_l - 2 \sum_{l=0}^{k-1} w_l m_l + 2 \sum_{l=k+1}^{N-1} w_l m_l - 2 m_k \sum_{l=k+1}^{N-1} w_l $$
This can be computed efficiently using prefix sums ($P_w, P_{wm}$) and suffix sums ($S_w, S_{wm}$):
*   $\sum_{l=0}^{k-1} w_l = P_w[k]$ [S2, unofficial]
*   $\sum_{l=0}^{k-1} w_l m_l = P_{wm}[k]$ [S2, unofficial]
*   $\sum_{l=k+1}^{N-1} w_l = S_w[k+1]$ [S2, unofficial]
*   $\sum_{l=k+1}^{N-1} w_l m_l = S_{wm}[k+1]$ [S2, unofficial]

Thus:
$$ \frac{\partial \mathcal{L}_{\text{inter}}}{\partial w_k} = 2 m_k P_w[k] - 2 P_{wm}[k] + 2 S_{wm}[k+1] - 2 m_k S_w[k+1] $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_distortion_loss(t, w):
    """
    Compute Distortion Loss and its gradient.
    
    Args:
        t: Tensor of shape (B, N+1), normalized ray distances s.
        w: Tensor of shape (B, N), compositing weights.
        
    Returns:
        loss: Tensor of shape (B,), distortion loss per ray.
        grad_w: Tensor of shape (B, N), gradient w.r.t weights.
    """
    B, N_plus_1 = t.shape
    N = N_plus_1 - 1
    
    # 1. Compute midpoints m and interval lengths delta_s
    # m shape: (B, N)
    m = (t[:, :-1] + t[:, 1:]) / 2.0
    # delta_s shape: (B, N)
    delta_s = t[:, 1:] - t[:, :-1]
    
    # 2. Compute Intra-interval Loss
    # L_intra = (1/3) * sum(w^2 * delta_s)
    loss_intra = (w ** 2 * delta_s).sum(dim=1) / 3.0
    
    # 3. Compute Inter-interval Loss efficiently O(N)
    # L_inter = 2 * sum_{k=1}^{N-1} w_k * (m_k * P_w[k] - P_wm[k])
    
    # Prefix sums: P_w[k] = sum_{l=0}^{k-1} w_l
    # torch.cumsum(w, dim=1) gives [w0, w0+w1, ...]
    # We need P_w[k] which is sum up to k-1.
    # cumsum_w[k] = sum_{l=0}^{k} w_l
    # So P_w[k] = cumsum_w[k-1] for k>0, and 0 for k=0.
    
    cumsum_w = torch.cumsum(w, dim=1) # Shape (B, N)
    cumsum_wm = torch.cumsum(w * m, dim=1) # Shape (B, N)
    
    # Shift to get prefix sums excluding current index
    # P_w[k] is sum of w[0]...w[k-1]
    # For k=0, P_w[0] = 0
    # For k=1, P_w[1] = w[0] = cumsum_w[0]
    # P_w[k] = cumsum_w[k-1]
    
    # Create tensor for indices 1 to N-1
    # We can compute the term for all k, but the formula sums k=1 to N-1.
    # Term k: w_k * (m_k * P_w[k] - P_wm[k])
    
    # P_w[k] for k in 0..N-1:
    # k=0: 0
    # k=1: cumsum_w[0]
    # ...
    # k=N-1: cumsum_w[N-2]
    P_w = torch.cat([torch.zeros(B, 1, device=w.device), cumsum_w[:, :-1]], dim=1)
    
    # P_wm[k] for k in 0..N-1:
    # k=0: 0
    # k=1: cumsum_wm[0]
    P_wm = torch.cat([torch.zeros(B, 1, device=w.device), cumsum_wm[:, :-1]], dim=1)
    
    # Calculate the inner term for each k
    # Note: The sum is from k=1 to N-1. The term for k=0 is 0 because P_w[0]=0 and P_wm[0]=0.
    inner_term = w * (m * P_w - P_wm)
    loss_inter = 2.0 * inner_term.sum(dim=1)
    
    loss = loss_inter + loss_intra
    
    # 4. Compute Gradient w.r.t w
    # dL_intra/dw_k = (2/3) * w_k * delta_s_k
    grad_intra = (2.0 / 3.0) * w * delta_s
    
    # dL_inter/dw_k = 2 * m_k * P_w[k] - 2 * P_wm[k] + 2 * S_wm[k+1] - 2 * m_k * S_w[k+1]
    # S_w[k+1] = sum_{l=k+1}^{N-1} w_l = Total_w - cumsum_w[k]
    # S_wm[k+1] = sum_{l=k+1}^{N-1} w_l * m_l = Total_wm - cumsum_wm[k]
    
    total_w = w.sum(dim=1, keepdim=True) # Shape (B, 1)
    total_wm = (w * m).sum(dim=1, keepdim=True) # Shape (B, 1)
    
    # S_w[k+1]
    S_w = total_w - cumsum_w
    # S_wm[k+1]
    S_wm = total_wm - cumsum_wm
    
    grad_inter = 2.0 * m * P_w - 2.0 * P_wm + 2.0 * S_wm - 2.0 * m * S_w
    
    grad_w = grad_inter + grad_intra
    
    return loss, grad_w
```

**Parameters:**
*   $\lambda_{\text{dist}}$: Hyperparameter balancing the data term and the distortion regularizer. Typical value: $0.01$ [S1]. Range $[1e-2, 1e-1]$ is reasonable [S3].
*   $N$: Number of sampled points per ray. The efficient implementation supports uneven numbers of sampled points across different rays [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Normalization:** Using unnormalized ray distances $t$ instead of normalized $s$ significantly upweights distant intervals, causing nearby intervals to be effectively ignored [S1].
*   **Memory:** The naive $O(N^2)$ implementation consumes excessive GPU memory (e.g., >3GB for a batch of 4,096 rays with >256 samples per ray) [S2, unofficial].
*   **Zero Weights:** The loss is minimized by setting $w=0$. This is acceptable as it drives weights to zero when possible (e.g., transparent rays) [S1].

## Subtopics

### [Depth Distortion Loss](9667-depth-distortion-loss.md)
Depth Distortion Loss (DD Loss) is a regularization term used in differentiable volume rendering and Gaussian Splatting optimization to penalize the spread of accumulated weights along a view ray. It encourages primitives to concentrate around a single depth plane, effectively modeling an opaque surface. It sets itself apart from standard depth supervision by operating directly on the internal weight distribution of the volume rendering equation rather than comparing rendered pixels to ground truth images. It is a specific instance of the broader Distortion Loss family [2755-distortion-loss.md].

### [2D-GS Loss Configuration](11300-2d-gs-loss-configuration.md)
The 2D-GS Loss Configuration is a differentiable regularization method applied to volume rendering weights to reduce distortion artifacts. It sets itself apart from its sibling [Distortion Loss](2755-distortion-loss.md) by decomposing the penalty into two distinct components: a uniform term that penalizes weight magnitude, and a bi-directional term that penalizes the variance of depth distribution along rays.

### [Depth Distribution Constraint](15252-depth-distribution-constraint.md)
The Depth Distribution Constraint is a regularization term applied during 3D Gaussian splatting optimization to constrain Gaussians to aggregate at object surfaces, improving 3D structural reconstruction quality. It minimizes depth uncertainty by penalizing the variance of the depth distribution along rays, driving Gaussians toward the true surface. It is distinct from the sibling [Depth Distortion Loss](9667-depth-distortion-loss.md) by explicitly formulating the penalty as the difference between the second moment of depth and the square of the first moment.

### Occupancy Bias
Occupancy Bias is a heuristic used in Time of the Flight of the Gaussians to optimize depth indirectly [S10]. It decreases the learning rate for scene reflectivity by a factor of 10× compared to other parameters (position, opacity) [S10]. This encourages the optimizer to fit C-ToF data by varying occupancy (position/opacity) rather than reflectivity [S10]. Unlike Depth Distortion Loss which forces Gaussians to be close to each other, Occupancy Bias better encourages Gaussians to conform to true scene structure from the outset without forcing proximity [S10].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray with the efficient prefix/suffix sum implementation [S2, unofficial]. The naive implementation is $O(N^2)$ [S2, unofficial].
*   **Memory Complexity:** $O(N)$ per ray for storing prefix/suffix sums [S2, unofficial]. The naive implementation requires $O(N^2)$ memory for the pairwise distance matrix [S2, unofficial].
*   **Performance:** The efficient implementation allows handling point-based queries with >256 sampled points per ray, which was previously nontrivial [S2, unofficial]. It improves rendering quality and speeds up training by encouraging compactness [S2, unofficial].
*   **Strengths:** Effectively eliminates floaters and background collapse more effectively than NeRF's noise injection regularizer [S1]. It does not prescribe where the surface should lie, only encouraging existing weights to become compact [S4, unofficial].
*   **Limitations:** It is a regularizer, not a supervisory signal; it cannot correct incorrect depth placement if the weights are already compact but at the wrong location [S4, unofficial]. It requires normalized ray distances to function correctly [S1].
*   **When to use:** Use when training unbounded or forward-facing scenes where floaters and background collapse are prevalent [S1][S2, unofficial]. Use when computational resources allow for $O(N)$ operations per ray [S2, unofficial].

## Background
Distortion Loss was proposed in Mip-NeRF 360 [S1]. It was adopted to push optimization toward a thin, fully opaque surface, reducing compositing work and appearance evaluations [S4, unofficial]. It is derived from the concept of minimizing the expected distance between two samples from the same distribution [S5, unofficial][S8, unofficial]. The efficient $O(N)$ implementation was later introduced in Direct Voxel Grid Optimization (DVGO) to handle larger numbers of samples [S2, unofficial]. It is widely used in modern differentiable volume rendering pipelines, including Gaussian Splatting variants [S1][S2, unofficial][S10].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] Improved Direct Voxel Grid Optimization for Radiance Fields Reconstruction, https://doi.org/10.48550/arxiv.2206.05085, fetched 2026-10-26 (unofficial)
[S3] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
[S4] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
[S5] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S6] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S7] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S8] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S9] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S10] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
