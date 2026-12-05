# Bilateral Edge-Aware Constraint

Also called: Lbilateral

## Overview
The Bilateral Edge-Aware Constraint is a geometric regularization term that uses photometric differences between neighboring rays to dynamically weight geometric smoothness, preserving discontinuities at roofs, walls, and shadow transitions while suppressing local noise [S1]. It sets itself apart from standard smoothness constraints by adapting its regularization strength based on both spatial proximity and photometric similarity, addressing the lack of fixed connectivity in implicit NeRF representations [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** For a central ray $i$, the method requires the 3D position $P_i$, the unit surface normal $n_i$, and the albedo feature $c_i$ [S1]. It also samples $K$ neighboring rays $j \in N_i$ [S1].
*   **Outputs:** A scalar loss value $L_{bilateral}$ added to the total training loss [S1].

**Data Structures:**
*   **Ray Sample:** Contains 3D coordinate $P \in \mathbb{R}^3$, normal vector $n \in \mathbb{R}^3$, and albedo feature $c \in \mathbb{R}^d$ (dimension depends on the feature encoding) [G].
*   **Neighbor Set:** A list of $K$ indices or ray samples corresponding to image-plane offsets [S1].

**Parameters:**
*   $K$: Number of neighbors sampled per ray. Value: 4 [S1].
*   $\gamma_{bi}$: Weight for the bilateral edge-aware term. Selected from $\{0.1, 0.01, 0.001\}$ [S1].
*   $\sigma_d$: Adaptive spatial scale [S1].
*   $\sigma_w$: Adaptive photometric scale [S1].

**Steps:**
1.  **Neighbor Sampling:** For each ray $i$, sample $K=4$ neighbors by drawing integer image-plane offsets uniformly from $[-2, 2] \times [-2, 2]$ excluding the zero offset [S1].
2.  **Neighbor Rendering:** Render the corresponding neighbor rays to recover their 3D positions $P_j$ and albedo features $c_j$ [S1].
3.  **Compute Adaptive Scales:**
    *   Calculate the adaptive spatial scale $\sigma_d$ as the root-mean-square of the Euclidean distances between the central point and its neighbors [S1]:
        $$ \sigma_d = \sqrt{\frac{1}{K} \sum_{j \in N_i} \| P_i - P_j \|^2} $$
    *   Calculate the adaptive photometric scale $\sigma_w$ as the root-mean-square of the Euclidean distances between the central albedo feature and its neighbors [S1]:
        $$ \sigma_w = \sqrt{\frac{1}{K} \sum_{j \in N_i} \| c_i - c_j \|^2} $$
4.  **Calculate Bilateral Weights:** Compute the weight $w_{i,j}$ for each neighbor $j$ using the exponential terms for spatial and photometric distances [S1]:
    $$ w_{i,j} = \exp\left(-\frac{\| P_i - P_j \|^2}{2\sigma_d^2}\right) \cdot \exp\left(-\frac{\| c_i - c_j \|^2}{2\sigma_w^2}\right) $$
    where $P_i, P_j$ are 3D coordinates and $c_i, c_j$ are albedo features [S1].
5.  **Compute Normalization Factor:** Calculate $l_i$, the average edge length for normalization, defined as the mean Euclidean distance to neighbors [S1]:
    $$ l_i = \frac{1}{K} \sum_{j \in N_i} \| P_i - P_j \| $$
6.  **Calculate Loss:** Minimize the projected distance of neighboring points onto the tangent plane of the central point, weighted by $w_{i,j}$ and normalized by $l_i$ [S1]:
    $$ L_{bilateral} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{l_i} \sum_{j \in N_i, j \neq i} w_{i,j} \left( (P_i - P_j) \cdot n_i \right)^2 $$
    where $n_i$ is the unit normal at point $i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_bilateral_constraint(central_ray, neighbor_rays, K=4):
    """
    Computes the per-ray Bilateral Edge-Aware Constraint loss.
    The training loop must average the returned value over N rays.
    
    Args:
        central_ray: Object with attributes .P (3D pos), .n (normal), .c (albedo feature).
        neighbor_rays: List of K ray objects with attributes .P, .n, .c.
        K: Number of neighbors (default 4).
        
    Returns:
        loss_i: Scalar tensor representing the bilateral constraint loss for ray i.
    """
    import torch
    
    P_i = central_ray.P
    n_i = central_ray.n
    c_i = central_ray.c
    
    # Collect neighbor data
    P_j = torch.stack([r.P for r in neighbor_rays])
    c_j = torch.stack([r.c for r in neighbor_rays])
    
    # 1. Compute spatial distances and adaptive scale sigma_d
    dist_sq_d = torch.sum((P_i - P_j)**2, dim=1)
    sigma_d_sq = torch.mean(dist_sq_d)
    
    # 2. Compute photometric distances and adaptive scale sigma_w
    dist_sq_w = torch.sum((c_i - c_j)**2, dim=1)
    sigma_w_sq = torch.mean(dist_sq_w)
    
    # 3. Calculate bilateral weights w_i,j
    eps = 1e-8
    spatial_weight = torch.exp(-dist_sq_d / (2 * sigma_d_sq + eps))
    photometric_weight = torch.exp(-dist_sq_w / (2 * sigma_w_sq + eps))
    w = spatial_weight * photometric_weight
    
    # 4. Compute normalization factor l_i (average edge length)
    dist_norm = torch.sqrt(dist_sq_d + eps)
    l_i = torch.mean(dist_norm)
    
    # 5. Compute projected distance onto tangent plane
    diff = P_i - P_j
    proj = torch.sum(diff * n_i, dim=1)
    
    # 6. Compute loss term for this central ray
    loss_i = (1.0 / (l_i + eps)) * torch.sum(w * (proj**2))
    
    return loss_i
```

**Edge Cases and Pitfalls:**
*   **Implicit Geometry Lack of Connectivity:** Unlike explicit representations, NeRF does not provide fixed neighborhoods [S1]. This method handles this by sampling neighbors via image-plane offsets and rendering them to find 3D positions [S1].
*   **Zero Scale:** If all neighbors are identical to the central point (e.g., in a perfectly uniform region), $\sigma_d$ and $\sigma_w$ become zero, leading to division by zero in the weight calculation [G]. A small epsilon should be added to the denominators [G].
*   **Boundary Conditions:** Rays near the image boundary may not have valid neighbors within the $[-2, 2]$ offset range [G]. The implementation must handle missing neighbors, either by padding, clamping offsets, or skipping the loss for those rays [G].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of rays and $K$ is the number of neighbors (4) [G]. Rendering $K$ additional rays per central ray increases the forward pass cost significantly, as it requires $K+1$ ray marching operations per sample [G].
*   **Memory Complexity:** $O(N \cdot K \cdot D)$, where $D$ is the dimensionality of the albedo feature, to store neighbor positions and features during the backward pass [G].
*   **Strengths:** Preserves sharp geometric discontinuities (roofs, walls) that standard smoothness constraints would blur [S1]. Adapts to local scene statistics via adaptive scales [S1].
*   **Limitations:** Computationally expensive due to the need to render multiple neighbor rays per central ray [S1]. Sensitive to the choice of $\gamma_{bi}$ and the neighbor sampling range [S1].
*   **When to use:** Use when reconstructing scenes with sharp architectural or terrain boundaries where standard smoothness priors cause over-smoothing [G].
*   **When not to use:** Avoid when computational budget is strictly limited or when the scene lacks clear photometric discontinuities, as the adaptive weights may fail to distinguish noise from edges [G].

## Background
The Bilateral Edge-Aware Constraint was proposed in the context of enhancing 3D reconstruction and Digital Surface Model (DSM) accuracy using Neural Radiance Fields (NeRF) for multi-view satellite imagery [S1]. It was introduced as part of a geometric structure optimization method that includes a Normal Smoothness Constraint and this Bilateral Edge-Aware Constraint [S1]. The method was designed to address the issue where standard smoothness constraints lead to over-smoothed results, blurring distinct boundaries of buildings and terrain features [S1]. It draws inspiration from edge-preserving filtering techniques, utilizing photometric differences to weight geometric regularization dynamically [S1]. The method is detailed in the paper "Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images" published in Remote Sensing (2026) [S1].

## Sources
[S1] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
