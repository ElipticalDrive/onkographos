# Distortion Loss

Also called: Distortion Loss for Surface Concentration, distloss

## Overview
Distortion Loss is a regularization term used in differentiable volume rendering and neural radiance field (NeRF) optimization to prevent "floaters" (small, disconnected regions of volumetrically dense space) and "background collapse" (distant surfaces incorrectly modeled as semi-transparent clouds close to the camera) [S1]. It minimizes the integral of distances between all pairs of points along the 1D step function parameterized by ray distances and weights, effectively encouraging the accumulated weights to concentrate around a single depth plane [S1][S2, unofficial]. Unlike standard depth supervision, it does not prescribe where the surface should lie but rather encourages the rendering weights that already explain the image to become compact [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** For each ray in a batch, the normalized ray distances $s$ (a vector of size $N+1$) and the compositing weights $w$ (a vector of size $N$). $s_i$ represents the non-linearly normalized distance of the $i$-th sample boundary, mapped from metric depth $t$ to $[0, 1]$ to prevent overweighting distant intervals [S1][S4, unofficial]. $w_i$ is the weight for the $i$-th interval, typically computed as $w_k = T_k \alpha_k$ [S4, unofficial].
*   **Outputs:** A scalar loss value $\mathcal{L}_{\text{dist}}$ per ray, and gradients $\nabla_w \mathcal{L}_{\text{dist}}$ with respect to the weights [G].

**Data Structures:**
*   `s`: Tensor of shape `(B, N+1)` containing normalized sample positions.
*   `w`: Tensor of shape `(B, N)` containing interval weights.
*   `m`: Tensor of shape `(B, N)` containing interval midpoints.
*   `P_w`: Tensor of shape `(B, N+1)` storing prefix sums of $w$.
*   `P_wm`: Tensor of shape `(B, N+1)` storing prefix sums of $w \odot m$.
*   `total_w`: Scalar per ray for total weight sum.
*   `total_wm`: Scalar per ray for total weighted midpoint sum.

**Numbered Steps:**

1.  **Normalization:** If the input distances $t$ are metric depths, map them to normalized coordinates $s$ using the disparity-like transformation:
    $$ s(t) = 1 - \frac{1}{1+t} $$
    This ensures $s \in [0, 1]$ and prevents distant intervals from being significantly upweighted [S4, unofficial].

2.  **Interval Properties:** For each ray $r$ and interval $i \in \{0, \dots, N-1\}$:
    *   Compute the midpoint: $m_i = \frac{s_i + s_{i+1}}{2}$ [S2, unofficial].
    *   Compute the interval length: $\Delta s_i = s_{i+1} - s_i$ [S2, unofficial].

3.  **Compute Inter-Interval Loss ($\mathcal{L}_{\text{inter}}$):**
    The naive computation of $\sum_{i,j} w_i w_j |m_i - m_j|$ is $O(N^2)$ [S2, unofficial]. To achieve $O(N)$ complexity, eliminate the diagonal term ($i=j$) and rewrite the sum [S2, unofficial]:
    $$ \mathcal{L}_{\text{dist}}^{\text{1st}} = 2 \sum_{i=1}^{N-1} w_i m_i \sum_{j=0}^{i-1} w_j - 2 \sum_{i=1}^{N-1} w_i \sum_{j=0}^{i-1} w_j m_j $$
    *   Compute prefix sums: $P_w[i] = \sum_{k=0}^{i-1} w_k$ and $P_{wm}[i] = \sum_{k=0}^{i-1} w_k m_k$ [S2, unofficial].
    *   Compute the loss using the prefix sums:
        $$ \mathcal{L}_{\text{inter}} = \sum_{i=1}^{N-1} \left( 2 w_i m_i P_w[i] - 2 w_i P_{wm}[i] \right) $$

4.  **Compute Intra-Interval Loss ($\mathcal{L}_{\text{intra}}$):**
    $$ \mathcal{L}_{\text{intra}} = \frac{1}{3} \sum_{i=0}^{N-1} w_i^2 \Delta s_i $$

5.  **Total Loss:**
    $$ \mathcal{L}_{\text{dist}} = \mathcal{L}_{\text{inter}} + \mathcal{L}_{\text{intra}} $$

6.  **Gradient Computation:**
    To backpropagate efficiently in $O(N)$, compute prefix and suffix sums for $w$ and $w \odot m$ [S2, unofficial]. The gradient with respect to $w_k$ for the first term is [S2, unofficial]:
    $$ \frac{\partial \mathcal{L}_{\text{dist}}^{\text{1st}}}{\partial w_k} = 2m_k \sum_{j=0}^{k-1} w_j - 2 \sum_{j=0}^{k-1} w_j m_j + 2 \sum_{i=k+1}^{N-1} w_i m_i - 2m_k \sum_{i=k+1}^{N-1} w_i $$
    This can be computed using pre-calculated prefix sums (for terms up to $k-1$) and suffix sums (for terms from $k+1$ to $N-1$) [S2, unofficial]. The gradient for the second term is:
    $$ \frac{\partial \mathcal{L}_{\text{intra}}}{\partial w_k} = \frac{2}{3} w_k \Delta s_k $$

**Parameters:**
*   $\lambda_{\text{dist}}$: Hyperparameter balancing the data term and the distortion regularizer. Typical value: $0.01$ [S1]. Range: $[1e-2, 1e-1]$ [S3].

**Edge Cases and Pitfalls:**
*   **Unnormalized Distances:** Using unnormalized ray distances $t$ instead of normalized $s$ significantly upweights distant intervals, causing nearby intervals to be effectively ignored [S1].
*   **Memory Usage:** A naive $O(N^2)$ implementation consumes excessive GPU memory (e.g., >3GB for a batch of 4,096 rays with >256 samples per ray) [S2, unofficial]. The efficient $O(N)$ implementation is required for large batches or high sample counts [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_distortion_loss(s, w):
    """
    Compute Distortion Loss efficiently in O(N).
    
    Args:
        s: Tensor of shape (B, N+1), normalized ray distances.
        w: Tensor of shape (B, N), compositing weights.
        
    Returns:
        loss: Tensor of shape (B,), distortion loss per ray.
        grad_w: Tensor of shape (B, N), gradient w.r.t weights.
    """
    B, N_plus_1 = s.shape
    N = N_plus_1 - 1
    
    # 1. Interval properties
    m = (s[:, :-1] + s[:, 1:]) / 2.0  # (B, N)
    ds = s[:, 1:] - s[:, :-1]        # (B, N)
    
    # 2. Prefix sums
    # P_w[i] = sum(w[0]...w[i-1])
    P_w = torch.cat([torch.zeros(B, 1, device=w.device), torch.cumsum(w, dim=1)], dim=1) # (B, N+1)
    P_wm = torch.cat([torch.zeros(B, 1, device=w.device), torch.cumsum(w * m, dim=1)], dim=1) # (B, N+1)
    
    # 3. Compute Inter-Interval Loss
    # L_inter = sum_{i=1}^{N-1} (2 * w_i * m_i * P_w[i] - 2 * w_i * P_wm[i])
    w_mid = w[:, 1:N]
    m_mid = m[:, 1:N]
    P_w_mid = P_w[:, 1:N]
    P_wm_mid = P_wm[:, 1:N]
    
    L_inter = torch.sum(2.0 * w_mid * m_mid * P_w_mid - 2.0 * w_mid * P_wm_mid, dim=1)
    
    # 4. Compute Intra-Interval Loss
    L_intra = (1.0 / 3.0) * torch.sum(w**2 * ds, dim=1)
    
    loss = L_inter + L_intra
    
    # 5. Gradients
    # Gradient for intra term
    grad_intra = (2.0 / 3.0) * w * ds
    
    # Gradient for inter term:
    # dL/dw_k = 2*m_k * P_w[k] - 2*P_wm[k] + 2*(total_wm - P_wm[k+1]) - 2*m_k*(total_w - P_w[k+1])
    total_w = torch.sum(w, dim=1, keepdim=True)
    total_wm = torch.sum(w * m, dim=1, keepdim=True)
    
    grad_inter_k1 = 2.0 * m * P_w[:, :N]
    grad_inter_k2 = -2.0 * P_wm[:, :N]
    grad_inter_k3 = 2.0 * (total_wm - P_wm[:, 1:N+1])
    grad_inter_k4 = -2.0 * m * (total_w - P_w[:, 1:N+1])
    
    grad_inter = grad_inter_k1 + grad_inter_k2 + grad_inter_k3 + grad_inter_k4
    
    grad_w = grad_inter + grad_intra
    
    return loss, grad_w
```

## Subtopics

### [Depth Distortion Loss](9667-depth-distortion-loss.md)
Depth Distortion Loss (DD Loss) is a regularization term used in differentiable volume rendering and Gaussian Splatting optimization to penalize the spread of accumulated weights along a view ray. It encourages primitives to concentrate around a single depth plane, effectively modeling an opaque surface. It sets itself apart from standard depth supervision by operating directly on the internal weight distribution of the volume rendering equation rather than comparing rendered pixels to ground truth images. It is a specific instance of the broader Distortion Loss family [2755-distortion-loss.md].

### [2D-GS Loss Configuration](11300-2d-gs-loss-configuration.md)
The 2D-GS Loss Configuration is a differentiable regularization method applied to volume rendering weights to reduce distortion artifacts. It sets itself apart from its sibling [Distortion Loss](2755-distortion-loss.md) by decomposing the penalty into two distinct components: a uniform term that penalizes weight magnitude, and a bi-directional term that penalizes the variance of depth distribution along rays.

### [Depth Distribution Constraint](15252-depth-distribution-constraint.md)
The Depth Distribution Constraint is a regularization term applied during 3D Gaussian splatting optimization to constrain Gaussians to aggregate at object surfaces, improving 3D structural reconstruction quality. It minimizes depth uncertainty by penalizing the variance of the depth distribution along rays, driving Gaussians toward the true surface. It is distinct from the sibling [Depth Distortion Loss](9667-depth-distortion-loss.md) by explicitly formulating the penalty as the difference between the second moment of depth and the square of the first moment.

### Occupancy Bias
Occupancy Bias is a heuristic used in Time of the Flight of the Gaussians optimization to encourage Gaussians to conform to true scene structure from the outset without forcing proximity [S10]. Unlike Depth Distortion Loss which forces Gaussians to be close to each other, Occupancy Bias achieves this by decreasing the learning rate for scene reflectivity by a factor of $10\times$ compared to other parameters (position, opacity) [S10]. This encourages the optimizer to fit C-ToF data by varying occupancy rather than reflectivity [S10].

## Operating characteristics
*   **Time Complexity:** The naive implementation is $O(N^2)$ per ray [S2, unofficial]. The efficient implementation using prefix/suffix sums reduces this to $O(N)$ per ray [S2, unofficial].
*   **Memory Complexity:** The naive implementation requires $O(N^2)$ memory to store pairwise distance matrices, consuming >3GB for a batch of 4,096 rays with >256 samples [S2, unofficial]. The efficient implementation requires $O(N)$ memory for prefix/suffix sums [S2, unofficial].
*   **Performance:** The efficient implementation provides a 2–3× speedup over standard PyTorch operations when implemented as a CUDA extension [S2, unofficial].
*   **Strengths:** Effectively eliminates floaters and background collapse without reducing reconstruction quality, outperforming NeRF's noise injection regularizer [S1]. It encourages compact geometry, reducing compositing work and appearance evaluations [S4, unofficial].
*   **Limitations:** It does not prescribe surface location, only compactness [S4, unofficial]. It requires careful normalization of ray distances to avoid biasing distant intervals [S1].
*   **When to Use:** Use when optimizing unbounded or forward-facing scenes prone to floaters and background collapse, or when using point-based queries with high sample counts ($N > 256$) [S1][S2, unofficial].
*   **When Not to Use:** Avoid if computational resources are extremely limited and $N$ is small, as the overhead of prefix/suffix sums may not be justified over the naive $O(N^2)$ approach for very small $N$ [S2, unofficial].

## Background
Distortion Loss was proposed in Mip-NeRF 360 (Barron et al., 2022) to address artifacts in unbounded scene reconstruction [S1]. It was adopted from the Mip-NeRF 360 paper to push optimization toward a thin, fully opaque surface [S4, unofficial]. The loss is derived from the integral of distances between all pairs of points along the 1D step function parameterized by ray distances and weights [S1]. It has since been adapted for various NeRF-based methods, including Direct Voxel Grid Optimization (DVGO) [S2, unofficial].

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
