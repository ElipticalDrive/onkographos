# Differentiable Primitive Assembly

Also called: DPA-Net Primitive Assembly, Quadric Primitive Assembly

## Overview
Differentiable Primitive Assembly (DPA) models 3D shapes as an assembly of quadric primitives using differentiable intersection and union operations, trained with image-space losses only without 3D supervision [S1]. It differs from sibling methods like [Gaussian and Primitive-Based Representations](15011-gaussian-and-primitive-based-representations.md) by explicitly constructing geometric primitives (quadrics) grouped into convexes via a learnable selection matrix, rather than relying on implicit fields or Gaussian distributions alone [S1].

## How it works
**Inputs:** Fused image features $f$ (from a backbone like pixelNeRF [S1]), query points $\{(x_i, y_i, z_i)\}$ sampled along camera rays [S1].
**Outputs:** Primitive parameters, selection matrix, occupancy field, rendered color $C_b$, and mask $M_c$ [S1].

**Data Structures:**
1.  **Primitive Parameters Matrix $P$**: Shape $\mathbb{R}^{P \times 7}$ [S1]. Each row contains $(a, b, c, d, e, f, g)$ [S1]. The first three parameters $(a, b, c)$ are enforced to be non-negative to ensure convex quadric primitives [S1].
2.  **Selection Matrix $T$**: Shape $\mathbb{R}^{P \times C}$ [S1]. Entries are floating-point in $[0, 1]$ during training, ideally binary [S1]. Each column selects a subset of primitives for one convex [S1].
3.  **Weight Vector $w$**: Shape $\mathbb{R}^C$ [S1]. Learnable weights close to 1, computed via a shared single-layer MLP followed by a softmax function [S1].

**Parameters:**
*   $P = 4,096$ (Number of primitives) [S1].
*   $C = 256$ (Number of convexes) [S1].
*   Optimizer: Adam, learning rate $0.0001$ [S1].
*   Batch size: 4 object instances [S1].

**Steps:**

1.  **Compute Query Matrix $Q$**: For $N$ query points, construct matrix $Q \in \mathbb{R}^{N \times 7}$ where the $i$-th row is $(x_i^2, y_i^2, z_i^2, x_i, y_i, z_i, 1)$ [S1].
2.  **Compute Distance Matrix $D$**: Calculate $D = QP^\top \in \mathbb{R}^{N \times P}$. $D_{i,p}$ is the approximate signed distance between point $i$ and primitive $p$. $D_{i,p} < 0$ if inside, $> 0$ if outside [S1].
3.  **Compute Convex Occupancy $O$**: Calculate $O = \text{ReLU}(D)T \in \mathbb{R}^{N \times C}$. $O_{i,c} = 0$ if point $i$ is inside convex $c$, $O_{i,c} > 0$ if outside [S1].
4.  **Compute Exact Occupancy $a^*$**:
    $$a^*_i = \min_{1 \leq c \leq C} O_{i,c}$$
    $a^*_i = 0$ if inside, $> 0$ if outside [S1].
5.  **Compute Soft Occupancy $a^+$**:
    $$a^+_i = \mathcal{L}\left(\sum_{c=1}^C w_c \mathcal{L}(1 - O_{i,c})\right)$$
    where $\mathcal{L}(\cdot)$ clips input to $[0, 1]$. $a^+_i \approx 1$ if inside, $< 1$ if outside [S1].
6.  **Differentiable Rendering**:
    *   Opacity $\alpha_i$:
        *   Phase 1: $\alpha_i = a^+_i$ [S1].
        *   Phase 2 & 3: $\alpha_i = \exp(-10a^*_i)$ [S1].
    *   Transmittance $t_i = \prod_{k=1}^{i-1} (1 - \alpha_k)$ [S1].
    *   Color: $C_b = \sum_{i=1}^R t_i \alpha_i c_{b,i}$ [S1].
    *   Mask: $M_c = \sum_{i \in \Omega} t_i \alpha_i$, where $\Omega$ denotes sampled points along the ray [S1].
7.  **Loss Computation**:
    *   Photo/Mask Loss $L_{ph}$:
        $$L_{ph} = \frac{1}{B} \sum_{j=1}^B \| \hat{C}_j - C_j \|_2^2 + \frac{1}{B} \sum_{j=1}^B \| \hat{M}_j - M_j \|_2^2$$
        where $B$ is the number of pixels in the batch [S1].
    *   Selection Matrix Loss $L_T$:
        $$L_T = \sum_{i,j} \max(-T_{i,j}, 0) + \max(T_{i,j} - 1, 0)$$
        Keeps $T$ entries in $[0, 1]$ [S1].
    *   Weight Loss $L_w$:
        $$L_w = \sum_j |w_j - 1|$$
        Ensures $w$ elements are close to 1 [S1].
    *   Overlapping Loss $L_{over}$:
        $$h_i = \sum_{c=1}^C \exp(-10O_{i,c})$$
        $$L_{over} = \sum_{i \in \Omega} \max(h_i, 1.9)$$
        where $\Omega$ is the set of points where $a^*_i < 0.01$ [S1].
8.  **Training Phases**:
    *   **Pretraining/Phase 1**: Loss $L = L_{ph} + L_T + L_w$ [S1]. Parameters: network, $T$, $w$. Opacity $\alpha = a^+$ [S1].
    *   **Phase 2**: Loss $L = L_{ph} + L_T$ [S1]. Parameters: network, $T$. Opacity $\alpha = \exp(-10a^*)$ [S1].
    *   **Phase 3**: Binarize $T$ with threshold $0.01$ and freeze it [S1]. Loss $L = L_{ph} + L_{over}$ [S1]. Parameters: network. Opacity $\alpha = \exp(-10a^*)$ [S1].
9.  **Silhouette-aware Pixel Sampling**: Sample 256 pixels randomly across raster space and 1,000 pixels around object contours [S1]. Contours obtained by morphological closing on mask + Gaussian noise [S1].
10. **Primitive Dropout (Phase 3)**: Every 400 iterations, iterate through each row $p$ of binary $T$ [S1]. Set $p$-th row to zero, compute new occupancy $b^*$ using Eq. 1 [S1]. Quantify variation $v = \sum_{i=1}^K \mathbb{1}(\text{XOR}(b^*_i < 0.1, a^*_i < 0.1))$, where $K=40,960$ points are sampled around the shape [S1]. If $v$ is close to zero, keep row zero; else restore [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_query_matrix(points):
    """
    points: Tensor of shape (N, 3) containing (x, y, z)
    Returns: Q of shape (N, 7)
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    Q = torch.stack([x**2, y**2, z**2, x, y, z, torch.ones_like(x)], dim=-1)
    return Q

def compute_distances(Q, P_matrix):
    """
    Q: Tensor of shape (N, 7)
    P_matrix: Tensor of shape (P, 7) containing primitive parameters (a,b,c,d,e,f,g)
    Returns: D of shape (N, P)
    """
    D = torch.matmul(Q, P_matrix.t())
    return D

def compute_convex_occupancy(D, T):
    """
    D: Tensor of shape (N, P)
    T: Tensor of shape (P, C)
    Returns: O of shape (N, C)
    """
    relu_D = F.relu(D)
    O = torch.matmul(relu_D, T)
    return O

def compute_exact_occupancy(O):
    """
    O: Tensor of shape (N, C)
    Returns: a_star of shape (N,)
    """
    a_star = torch.min(O, dim=1)[0]
    return a_star

def compute_soft_occupancy(O, w):
    """
    O: Tensor of shape (N, C)
    w: Tensor of shape (C,)
    Returns: a_plus of shape (N,)
    """
    clipped = torch.clamp(1 - O, 0, 1)
    weighted_sum = torch.sum(w * clipped, dim=1)
    a_plus = torch.clamp(weighted_sum, 0, 1)
    return a_plus

def render_ray(alpha, colors):
    """
    alpha: Tensor of shape (R,) along ray
    colors: Tensor of shape (R, 3)
    Returns: color, mask
    """
    t = torch.ones_like(alpha)
    if len(alpha) > 1:
        t[1:] = torch.cumprod(1 - alpha[:-1], dim=0)
    contribution = t * alpha.unsqueeze(1) * colors
    color = torch.sum(contribution, dim=0)
    mask = torch.sum(t * alpha, dim=0)
    return color, mask

def loss_ph(pred_color, gt_color, pred_mask, gt_mask):
    l_color = torch.mean((pred_color - gt_color)**2)
    l_mask = torch.mean((pred_mask - gt_mask)**2)
    return l_color + l_mask

def loss_T(T):
    l_neg = torch.sum(F.relu(-T))
    l_pos = torch.sum(F.relu(T - 1))
    return l_neg + l_pos

def loss_w(w):
    return torch.sum(torch.abs(w - 1.0))

def loss_over(O, a_star):
    h = torch.sum(torch.exp(-10 * O), dim=1)
    mask_omega = a_star < 0.01
    h_omega = h[mask_omega]
    l_over = torch.sum(torch.clamp(h_omega - 1.9, min=0))
    return l_over

def primitive_dropout(T, Q, P_matrix, K=40960):
    """
    T: Binary selection matrix (P, C)
    Q: Query points (K, 3)
    P_matrix: Primitive params (P, 7)
    Returns: Updated T
    """
    P, C = T.shape
    D = compute_distances(Q, P_matrix)
    O = compute_convex_occupancy(D, T)
    a_star = compute_exact_occupancy(O)
    
    T_new = T.clone()
    
    for p in range(P):
        T_test = T_new.clone()
        T_test[p, :] = 0
        
        D_test = compute_distances(Q, P_matrix)
        O_test = compute_convex_occupancy(D_test, T_test)
        b_star = compute_exact_occupancy(O_test)
        
        cond_b = b_star < 0.1
        cond_a = a_star < 0.1
        xor_val = cond_b ^ cond_a
        v = torch.sum(xor_val.float())
        
        if v < 1e-3: # [G] Threshold for "close to zero"
            pass # Keep row zero
        else:
            T_new[p, :] = T[p, :]
            
    return T_new
```

## Operating characteristics
*   **Time Complexity**: Dominated by matrix multiplications $QP^\top$ ($O(N \cdot P)$) and $\text{ReLU}(D)T$ ($O(N \cdot P \cdot C)$) and rendering accumulation ($O(R)$ per ray) [G].
*   **Memory Complexity**: $O(P \cdot 7 + P \cdot C + N \cdot C)$ for storing parameters, selection matrix, and occupancy fields [G].
*   **Measured Performance**: Trained on 4 NVIDIA Tesla V100 GPUs with batch size 4 [S1].
*   **Strengths**: Explicit geometric abstraction, differentiable CSG operations, test-time adaptation for instance-specific refinement, handles complex topologies with silhouette-aware sampling [S1].
*   **Limitations**: Requires careful tuning of phases, primitive dropout adds overhead, sensitive to initialization [S1].
*   **When to use**: Sparse-view 3D reconstruction where explicit geometric primitives are desired, and instance-specific refinement is needed [S1].

## Background
DPA-Net was introduced in "DPA-Net: Structured 3D Abstraction from Sparse Views via Differentiable Primitive Assembly" (2024) [S1]. It builds on CAPRI-Net [S1] and uses differentiable intersection/union operations from [6, 55] (cited in S1). It addresses the limitation of generic dataset training by proposing multi-phase test-time adaptation [S1].

## Sources
[S1] DPA-Net: Structured 3D Abstraction from Sparse Views via Differentiable Primitive Assembly, https://arxiv.org/abs/2404.00875v3, fetched 2026-10-26
