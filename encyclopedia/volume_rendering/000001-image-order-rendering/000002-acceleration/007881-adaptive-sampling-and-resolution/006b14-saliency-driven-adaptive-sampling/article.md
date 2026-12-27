# Saliency-Driven Adaptive Sampling

Also called: Feature-aware point cloud prior construction, Feature-aware point cloud prior generation

## Overview
Saliency-Driven Adaptive Sampling is a method for intelligently selecting an optimized subset from a dense, colored point cloud to serve as a high-quality initial point cloud for 3D Gaussian Splatting (3DGS), replacing unstable Structure-from-Motion (SfM) point clouds [S1]. It solves the problem of initializing 3DGS with legacy data consisting solely of high-precision laser scans without registered images [S1]. Unlike uniform downsampling, this method preserves global structure and critical details by dynamically adjusting retention probability based on comprehensive saliency scores derived from multi-modal geometric and color features [S1]. It sets itself apart from siblings like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) by operating on 3D point geometry rather than 2D image pixels, and from [Spatial Subdivision and Hierarchical Sampling](10997-spatial-subdivision-and-hierarchical-sampling.md) by using a learned saliency metric rather than simple spatial density or error bounds to drive the selection [G].

## How it works
The method consists of three sequential stages: (1) generation of a comprehensive multi-modal feature representation for each point, (2) evaluation of its importance for scene representation, and (3) adaptive sampling based on the assessed importance [S1].

### Inputs and Outputs
**Inputs:**
*   Dense point cloud $P = \{p_1, \dots, p_N\}$, where each point $p$ has a 3D position and color [S1].
*   Target sample count $M$ [S1].
*   Hyperparameters: $\gamma$ (exponent for probability mapping), $\sigma_r$ (Gaussian fusion width), $B$ (number of entropy bins) [S1].

**Outputs:**
*   Optimized point subset $S_f \subset P$ with $|S_f| \le M$ [S1].

### Data Structures
*   **Point Cloud:** List of points with attributes $(x, y, z, r, g, b)$ [S1].
*   **Feature Vector:** For each point $p$, a vector of normalized, fused features $\hat{f}(p)$ [S1].
*   **Saliency Score:** Scalar $S(p)$ for each point [S1].
*   **Voxel Grid:** Uniform 3D grid mapping points to voxels $v$ [S1].
*   **Exclusion Mask:** Boolean array `is_excluded` of size $|P|$ [S1].

### Step-by-Step Method

#### 1. Adaptive Multi-Scale Feature Representation
For each point $p \in P$, compute geometric and color features at multiple scales [S1].

1.  **Define Scales:** Generate a series of neighborhood radii $r_k$ for $k=1 \dots m$ that increase in a geometric progression [S1]. Let $\bar{r}$ be the geometric mean of these radii [S1].
2.  **Geometric Features:** For each radius $r_k$, compute the covariance matrix $\Sigma_{r_k}(p)$ of the points in the neighborhood $N_{r_k}(p)$:
    $$ \Sigma_{r_k}(p) = \frac{1}{|N_{r_k}(p)|} \sum_{q \in N_{r_k}(p)} (q - \mu_{r_k}(p))(q - \mu_{r_k}(p))^T $$
    where $\mu_{r_k}(p)$ is the centroid of the neighborhood [S1]. Perform eigendecomposition to obtain eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ [S1]. Compute four geometric descriptors:
    *   Curvature: $\kappa_{r_k}(p) = \frac{\lambda_1 - \lambda_2}{\lambda_1}$
    *   Linearity: $L_{r_k}(p) = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_3}$
    *   Planarity: $P_{r_k}(p) = \frac{\lambda_2 - \lambda_3}{\lambda_1 + \lambda_3}$
    *   Sphericity: $S_{r_k}(p) = \frac{\lambda_3}{\lambda_1}$ [S1]
3.  **Color Features:** Extract color-based features (variance and gradient magnitude) for each radius $r_k$ [S1]. Let the set of all raw features be $\mathcal{F} = \{\kappa, L, P, S, \text{Var}, \text{gradI}\}$ [S1].
4.  **Cross-Scale Fusion:** For each feature $f \in \mathcal{F}$, compute a single fused value $\hat{f}(p)$ using Gaussian weighting centered on $\bar{r}$:
    $$ \hat{f}(p) = \frac{\sum_{k=1}^m w_{r_k} f_{r_k}(p)}{\sum_{k=1}^m w_{r_k}}, \quad w_{r_k} = \exp\left(-\frac{(r_k - \bar{r})^2}{2\sigma_r^2}\right) $$
    where $\sigma_r = 0.5 \times \text{range}(\log(\bar{r}))$ [S1].
5.  **Normalization:** Normalize each fused feature $\hat{f}(p)$ to a standard range (e.g., $[0, 1]$) across the entire point cloud [S1].

#### 2. Saliency Score Computation
Compute a comprehensive saliency score $S(p)$ for each point based on the discriminative power of its features [S1].

1.  **Entropy Calculation:** For each feature $f$, discretize the distribution of $\hat{f}(p)$ across all points into $B$ bins [S1]. The number of bins is $B = 32 + \log_2(|P|)$ [S1]. Compute the probability $p_b$ for each bin $b$:
    $$ p_b = \frac{\text{count}(\hat{f}(p) \in \text{bin}_b)}{|P|} $$
    Compute the information entropy $H_f$:
    $$ H_f = -\sum_{b=1}^B p_b \log p_b $$ [S1]
2.  **Adaptive Weighting:** Assign an adaptive weight $w_f$ to each feature inversely proportional to its entropy:
    $$ w_f = \frac{1}{H_f + \epsilon} $$ [S1]
    Lower entropy indicates higher discriminative power [S1].
3.  **Final Score:** Compute the saliency score as the weighted sum of normalized features:
    $$ S(p) = \sum_{f \in \mathcal{F}} w_f \hat{f}(p) $$ [S1]

#### 3. Saliency-Driven Adaptive Density Sampling
Select the final subset $S_f$ using voxel-based probability mapping and greedy selection [S1].

1.  **Voxelization:** Discretize the point cloud space into a uniform 3D voxel grid [S1]. For each non-empty voxel $v$, compute the average saliency score $\bar{S}_v$:
    $$ \bar{S}_v = \frac{1}{|N_v|} \sum_{p \in N_v} S(p) $$
    where $N_v$ is the set of points in voxel $v$ [S1].
2.  **Probability Mapping:** Map voxel saliency to sampling probability $P_{\text{sample}}(v)$ using a power function:
    $$ P_{\text{sample}}(v) \propto \bar{S}_v^\gamma $$
    where $\gamma = 2.0$ is the typical exponent [S1]. This enhances retention for high-saliency regions and downsamples low-saliency regions [S1].
3.  **Greedy Selection:**
    *   Sort all points in $P$ in descending order of $S(p)$ [S1].
    *   Initialize $S_f = \emptyset$ and `is_excluded` array to false [S1].
    *   Set exclusion distance $d_{\text{exclusion}} = 0.001 \times \text{diagonal length of bounding box of } P$ [S1].
    *   Iterate through sorted points. If a point $p_i$ is not excluded:
        *   Add $p_i$ to $S_f$ [S1].
        *   Mark all points $p_j$ within distance $d_{\text{exclusion}}$ of $p_i$ as excluded [S1].
        *   Stop if $|S_f| \ge M$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_covariance_eigenvalues(neighborhood_points):
    """Compute sorted eigenvalues of the covariance matrix of a point set."""
    if len(neighborhood_points) < 3:
        return np.array([0.0, 0.0, 0.0])
    points = np.array(neighborhood_points)
    centroid = np.mean(points, axis=0)
    diff = points - centroid
    cov = np.dot(diff.T, diff) / len(points)
    eigenvalues = np.linalg.eigvalsh(cov)
    return np.sort(eigenvalues)[::-1]

def compute_geometric_features(eigenvalues):
    """Compute curvature, linearity, planarity, sphericity from eigenvalues."""
    l1, l2, l3 = eigenvalues
    if l1 == 0:
        return 0.0, 0.0, 0.0, 0.0
    curvature = (l1 - l2) / l1
    linearity = (l1 - l2) / (l1 + l3)
    planarity = (l2 - l3) / (l1 + l3)
    sphericity = l3 / l1
    return curvature, linearity, planarity, sphericity

def compute_color_features(neighborhood_colors):
    """Compute color variance and gradient magnitude."""
    colors = np.array(neighborhood_colors)
    var_val = np.mean(np.var(colors, axis=0))
    grad_val = np.mean(np.abs(np.diff(colors, axis=0)))
    return var_val, grad_val

def saliency_driven_adaptive_sampling(P, M, gamma=2.0, sigma_r_factor=0.5):
    """
    P: List of points, each point is a dict/object with 'pos' (3D) and 'color' (3D).
    M: Target number of points.
    gamma: Exponent for probability mapping.
    sigma_r_factor: Factor for sigma_r calculation.
    """
    N = len(P)
    if N == 0:
        return []

    # 1. Define Scales [G]
    all_pos = np.array([p['pos'] for p in P])
    extent = np.max(all_pos, axis=0) - np.min(all_pos, axis=0)
    max_extent = np.linalg.norm(extent)
    min_extent = max_extent * 0.01
    m = 5
    radii = np.geomspace(min_extent, max_extent, m)
    r_bar = np.exp(np.mean(np.log(radii)))
    sigma_r = sigma_r_factor * (np.max(np.log(radii)) - np.min(np.log(radii)))

    # 2. Feature Extraction and Fusion
    feature_names = ['kappa', 'L', 'P', 'S', 'Var', 'gradI']
    raw_features = np.zeros((N, m, len(feature_names)))

    for i, p in enumerate(P):
        pos = p['pos']
        for k, r_k in enumerate(radii):
            neighbors = [q for q in P if np.linalg.norm(q['pos'] - pos) <= r_k]
            if len(neighbors) < 3:
                continue
            eigs = compute_covariance_eigenvalues([n['pos'] for n in neighbors])
            k_val, L_val, P_val, S_val = compute_geometric_features(eigs)
            var_val, grad_val = compute_color_features([n['color'] for n in neighbors])
            raw_features[i, k, :] = [k_val, L_val, P_val, S_val, var_val, grad_val]

    # Cross-Scale Fusion
    fused_features = np.zeros((N, len(feature_names)))
    weight_sums = np.zeros(len(feature_names))
    for k, r_k in enumerate(radii):
        w_rk = math.exp(-((r_k - r_bar)**2) / (2 * sigma_r**2))
        fused_features += w_rk * raw_features[:, k, :]
        weight_sums += w_rk
    fused_features /= weight_sums

    # Normalization
    normalized_features = np.zeros_like(fused_features)
    for j in range(len(feature_names)):
        vals = fused_features[:, j]
        min_val, max_val = np.min(vals), np.max(vals)
        if max_val > min_val:
            normalized_features[:, j] = (vals - min_val) / (max_val - min_val)
        else:
            normalized_features[:, j] = 0.0

    # 3. Saliency Score
    B = 32 + int(math.log2(N))
    entropies = np.zeros(len(feature_names))
    for j in range(len(feature_names)):
        vals = normalized_features[:, j]
        hist, _ = np.histogram(vals, bins=B, range=(0, 1))
        probs = hist / N
        probs = probs[probs > 0]
        entropies[j] = -np.sum(probs * np.log(probs))

    epsilon = 1e-8
    weights = 1.0 / (entropies + epsilon)
    S = np.dot(normalized_features, weights)

    # 4. Greedy Selection
    min_pos = np.min(all_pos, axis=0)
    max_pos = np.max(all_pos, axis=0)
    diagonal = np.linalg.norm(max_pos - min_pos)
    d_exclusion = 0.001 * diagonal

    sorted_indices = np.argsort(-S)
    is_excluded = np.zeros(N, dtype=bool)
    S_f = []

    for idx in sorted_indices:
        if is_excluded[idx]:
            continue
        S_f.append(P[idx])
        if len(S_f) >= M:
            break
        p_i_pos = P[idx]['pos']
        for j in range(N):
            if not is_excluded[j] and np.linalg.norm(P[j]['pos'] - p_i_pos) <= d_exclusion:
                is_excluded[j] = True
    return S_f
```

### Parameters
*   $\gamma$: Exponent controlling the intensity of the non-linear mapping between voxel saliency and sampling probability. Typical value: 2.0. A larger value creates greater disparity in sampling probability between high- and low-saliency regions [S1].
*   $d_{\text{exclusion}}$: Minimum exclusion distance for greedy point selection. Dynamically set to 0.1% of the diagonal length of the input point cloud’s bounding box [S1].
*   $\sigma_r$: Controls the rate of weight decay in Gaussian fusion. Set to 0.5 times the range of the logarithmic mean radius [S1].
*   $B$: Number of discretization bins for entropy calculation. Set to $B = 32 + \log_2(|P|)$, where $|P|$ is the total number of points [S1].

### Edge Cases and Pitfalls
*   **Degenerate Neighborhoods:** If a neighborhood contains fewer than 3 points, the covariance matrix is rank-deficient and eigenvalues are undefined [G]. The implementation should skip feature computation for that radius or default to zero [G].
*   **Precision:** Floating-point precision in entropy calculation can lead to $\log(0)$. A small constant $\epsilon$ is added to the denominator of the weight calculation [S1].
*   **Boundary Conditions:** Points near the boundary of the bounding box may have asymmetric neighborhoods. Standard spatial indexing handles boundary voxels implicitly [G].

## Operating characteristics
*   **Time Complexity:** Dominated by neighbor search and sorting. Neighbor search is $O(N \log N)$ with a KD-tree, or $O(N^2)$ with brute force. Sorting is $O(N \log N)$. Greedy selection is $O(N \cdot k)$ where $k$ is average neighborhood size. Overall complexity is roughly $O(N \log N)$ with efficient spatial indexing [G].
*   **Memory Complexity:** $O(N)$ to store features, saliency scores, and exclusion masks [G].
*   **Strengths:** Produces a high-quality initial point cloud for 3DGS that preserves critical details and global structure. It is robust to the lack of image data. It is deterministic and reproducible [S1].
*   **Limitations:** Computationally intensive due to multi-scale feature extraction. Requires careful tuning of hyperparameters ($\gamma$, $\sigma_r$). Performance depends on the quality of the input point cloud [S1].
*   **When to Use:** When initializing 3DGS with dense, colored point clouds from laser scans without associated images [S1].
*   **When Not to Use:** When image data is available and SfM is reliable. When real-time performance is critical and $N$ is very large [G].

## Background
The method was introduced in "A dual-prior driven Gaussian splatting framework for high-fidelity reconstruction of museum artifacts" (2026) [S1]. It addresses the challenge of reconstructing cultural heritage artifacts from legacy 3D scan data that lacks the registered images typically used for Structure-from-Motion (SfM) [S1]. The method replaces the unstable SfM point cloud with a feature-aware point cloud prior constructed through saliency-driven adaptive sampling [S1]. It is part of a broader trend in 3D Gaussian Splatting to improve initialization quality for challenging datasets [G].

## Sources
[S1] A dual-prior driven Gaussian splatting framework for high-fidelity reconstruction of museum artifacts, https://doi.org/10.1038/s40494-026-02330-z, fetched 2026-10-30
