# Bilateral Edge-Aware Constraint

Also called: Lbilateral

## Overview
The Bilateral Edge-Aware Constraint is a geometric regularization technique for NeRF-based volume rendering that preserves sharp structural discontinuities (such as building roofs and shadow boundaries) while suppressing high-frequency noise on continuous surfaces [S1]. Unlike standard smoothness constraints that blur distinct boundaries, this method dynamically weights geometric regularization based on photometric similarity between neighboring rays, ensuring that significant color changes are not penalized as geometric errors [S1].

## How it works
The method operates by enforcing a coplanarity constraint on neighboring points in the radiance field, where the influence of each neighbor is modulated by a bilateral weight derived from spatial proximity and photometric consistency [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Central ray $i$ with sampled point $P_i$, albedo feature $c_i$, and unit normal $n_i$ [S1].
    *   A set of $K$ neighboring rays, indexed by $j \in N_i$ [S1].
    *   Hyperparameters: $\gamma_{bi}$ (loss weight), $K$ (neighbor count) [S1].
*   **Outputs:**
    *   Scalar loss value $L_{\text{bilateral}}$ to be minimized during optimization [S1].

### Data Structures
*   **Point $P_i$**: 3D coordinate vector $(x, y, z)$ [S1].
*   **Albedo Feature $c_i$**: Feature vector representing surface color/intensity, independent of illumination [S1].
*   **Normal $n_i$**: Unit normal vector at $P_i$ [S1].
*   **Neighbor Set $N_i$**: A list of $K$ indices corresponding to neighboring rays [S1].

### Parameters
*   $K$: Number of neighbors sampled per ray. Value: 4 [S1].
*   $\gamma_{bi}$: Weight for the bilateral edge-aware term. Selected from $\{0.1, 0.01, 0.001\}$ based on validation performance [S1].
*   $\sigma_d$: Adaptive spatial scale [S1].
*   $\sigma_w$: Adaptive photometric scale [S1].

### Steps
1.  **Neighbor Sampling**: For each central ray $i$, sample $K=4$ neighbors by drawing integer image-plane offsets uniformly from $[-2, 2] \times [-2, 2]$, excluding the zero offset $(0,0)$ [S1].
2.  **Neighbor Rendering**: Render the corresponding neighbor rays to recover their 3D positions $P_j$ and albedo features $c_j$ [S1].
3.  **Compute Adaptive Scales**:
    *   Calculate the adaptive spatial scale $\sigma_d$ as the square root of the mean of the squared Euclidean distances between the central point and its neighbors [S1]:
        $$ \sigma_d = \sqrt{\frac{1}{K} \sum_{j \in N_i} \| P_i - P_j \|^2} $$
    *   Calculate the adaptive photometric scale $\sigma_w$ as the square root of the mean of the squared Euclidean distances between the central albedo feature and its neighbors [S1]:
        $$ \sigma_w = \sqrt{\frac{1}{K} \sum_{j \in N_i} \| c_i - c_j \|^2} $$
4.  **Calculate Bilateral Weights**: For each neighbor $j$, compute the weight $w_{i,j}$ using Gaussian kernels for spatial and photometric distances [S1]:
    $$ w_{i,j} = \exp\left(-\frac{\| P_i - P_j \|^2}{2\sigma_d^2}\right) \cdot \exp\left(-\frac{\| c_i - c_j \|^2}{2\sigma_w^2}\right) $$
    Here, $P_i, P_j$ are 3D coordinates and $c_i, c_j$ are albedo features [S1].
5.  **Compute Normalization Factor**: Calculate $l_i$, the average edge length for the central point, to ensure scale invariance [S1]:
    $$ l_i = \frac{1}{K} \sum_{j \in N_i} \| P_i - P_j \| $$
6.  **Calculate Loss**: Minimize the projected distance of neighboring points onto the tangent plane of the central point, weighted by $w_{i,j}$ and normalized by $l_i$ [S1]:
    $$ L_{\text{bilateral}} = \frac{1}{N} \sum_{i=1}^{N} l_i \sum_{j \in N_i, j \neq i} w_{i,j} \left( (P_i - P_j) \cdot n_i \right)^2 $$
    where $n_i$ is the unit normal at point $i$ and $N$ is the total number of rays [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_bilateral_loss(rays, neighbor_indices):
    """
    Computes the Bilateral Edge-Aware Constraint loss L_bilateral.
    
    Args:
        rays: List of dicts with keys 'P' (3D vector), 'c' (feature vector), 'n' (normal vector).
        neighbor_indices: List of lists. neighbor_indices[i] contains K indices for ray i.
        
    Returns:
        loss: Scalar loss value matching the formula.
    """
    total_loss = 0.0
    N = len(rays)
    K = 4

    for i in range(N):
        P_i = rays[i]['P']
        c_i = rays[i]['c']
        n_i = rays[i]['n']
        neighbors = [rays[idx] for idx in neighbor_indices[i]]

        # 1. Compute adaptive scales
        spatial_sq_diffs = [math.dist(P_i, n['P'])**2 for n in neighbors]
        photometric_sq_diffs = [math.dist(c_i, n['c'])**2 for n in neighbors]

        sigma_d = math.sqrt(sum(spatial_sq_diffs) / K)
        sigma_w = math.sqrt(sum(photometric_sq_diffs) / K)

        # Guard against zero scales to prevent numerical instability [G]
        if sigma_d < 1e-8: sigma_d = 1e-8
        if sigma_w < 1e-8: sigma_w = 1e-8

        # 2. Compute weights and accumulate loss terms
        loss_sum = 0.0
        edge_length_sum = 0.0

        for n in neighbors:
            P_j = n['P']
            c_j = n['c']

            dist_spatial_sq = math.dist(P_i, P_j)**2
            dist_photometric_sq = math.dist(c_i, c_j)**2

            w_ij = math.exp(-dist_spatial_sq / (2 * sigma_d**2)) * \
                   math.exp(-dist_photometric_sq / (2 * sigma_w**2))

            diff_vec = [P_i[k] - P_j[k] for k in range(3)]
            projected_dist = sum(d * n_i[k] for k in range(3))

            loss_sum += w_ij * (projected_dist ** 2)
            edge_length_sum += math.sqrt(dist_spatial_sq)

        # 3. Normalize by average edge length l_i and accumulate
        l_i = edge_length_sum / K
        total_loss += l_i * loss_sum

    return total_loss / N
```

### Edge Cases and Pitfalls
*   **Implicit Geometry Connectivity**: NeRF does not provide fixed surface connectivity [S1]. This method handles this by sampling neighbors via image-plane offsets and rendering them to find 3D positions, rather than relying on mesh topology [S1].
*   **Scale Invariance**: The loss is normalized by $l_i$ (average edge length) to ensure the regularization strength is not dependent on the absolute scale of the scene or the sampling density [S1].
*   **Degenerate Neighbors**: If neighbors are extremely close or identical, $\sigma_d$ or $\sigma_w$ may approach zero, causing numerical instability in the exponential weights [S1]. A small epsilon floor should be applied [G].

## Operating characteristics
*   **Complexity**: The method adds $O(K)$ rendering and computation steps per central ray, where $K=4$ [S1]. This increases training time compared to unregularized NeRF but is significantly cheaper than dense pairwise comparisons over all pixels [S1].
*   **Performance**: It effectively suppresses high-frequency noise on continuous surfaces while preserving distinct boundaries of buildings and terrain features, which standard smoothness constraints often blur [S1].
*   **Strengths**: Adaptive to local geometry and photometry; preserves edges at roofs, walls, and shadow transitions [S1].
*   **Limitations**: Requires rendering neighbor rays, which adds computational overhead [S1]. Performance is sensitive to the choice of $\gamma_{bi}$ and the sampling range $[-2, 2]$ [S1].

## Background
The Bilateral Edge-Aware Constraint was proposed in the context of Digital Surface Model (DSM) reconstruction from multi-view satellite images using Neural Radiance Fields [S1]. It addresses the limitation of standard smoothness constraints that lead to over-smoothed results, blurring distinct boundaries [S1]. The method is inspired by edge-preserving filtering techniques and integrates geometric features as external supervision signals to guide the network in learning the density field distribution [S1].

## Sources
[S1] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
