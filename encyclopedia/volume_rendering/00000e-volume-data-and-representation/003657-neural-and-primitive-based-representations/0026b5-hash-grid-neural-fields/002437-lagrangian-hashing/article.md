# Lagrangian Hashing

Also called: LagHash

## Overview
Lagrangian Hashing is a hybrid neural field representation that combines the memory efficiency of Eulerian hierarchical hash grids with the adaptive density control of Lagrangian point-based representations [S1]. It solves the problem of high-frequency detail reconstruction in neural rendering by allowing features to move freely in space, thereby allocating representation budget only where needed [S1]. Unlike its siblings, it replaces static feature vectors in high-resolution hash buckets with a mixture of isotropic Gaussians, enabling continuous, position-dependent feature retrieval without requiring careful initialization or heuristic point growth and pruning [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A continuous coordinate vector $\mathbf{x} \in \mathbb{R}^D$ representing a spatial position, optionally augmented with viewing direction or time [S1].
*   **Output:** A signal vector $\mathcal{F}(\mathbf{x}) \in \mathbb{R}^F$ representing properties such as density and color [S1].

**Data Structures:**
The representation consists of a stack of $L$ regular grids (hash tables) with resolutions following a geometric progression $N_l = N_{\min} \cdot b^l$ for $l = 1, \dots, L$ [S1].
*   **Feature Tensor $\mathbf{F}_l$:** If $N_l < B$, the shape is $\mathbb{R}^{N_l \times F}$; if $N_l \ge B$, the shape is $\mathbb{R}^{B \times F}$ [S1].
*   **Hash Function $H_l$:** Maps input coordinate $\mathbf{x}$ to indices in $\mathbf{F}_l$ [S1]. If $N_l < B$, $H_l$ acts as an injective map: $H_l: \mathbb{R}^D \rightarrow [1, N_l - 1]$ [S1]. If $N_l \ge B$, $H_l$ acts as a hash function: $H_l: \mathbb{R}^D \rightarrow [0, B - 1]$ [S1].
*   **Lagrangian Points:** In the high-resolution layers (typically the deepest levels), each hash bucket stores a small set of points, each equipped with a feature vector and a field of influence [S1].

**Parameters:**
*   $L$: Number of levels of detail in the stack of regular grids [S1].
*   $N_{\min}$: Minimum resolution base for the geometric progression [S1].
*   $b$: Base of the geometric progression for grid resolution scaling [S1].
*   $B$: Bucket size threshold for the hash table, used when $N_l \ge B$ [S1].
*   $\boldsymbol{\theta}$: Parameters of the shared MLP decoder [S1].

**Numbered Steps:**
1.  **Grid Construction:** Initialize a stack of $L$ hash tables [S1]. For shallow levels $l < L - \tilde{L}$, store standard Eulerian feature vectors [S1]. For deep levels $l \ge L - \tilde{L}$, store a set of Lagrangian points within each hash bucket [S1].
2.  **Feature Retrieval (Per-Level):** For a query $\mathbf{x}$, compute the feature $\mathbf{f}_l(\mathbf{x})$ for each level $l$ [S1]. Identify the grid corners $\mathcal{V}$ of the voxel containing $\mathbf{x}$ using $H_l$ [S1]. Compute interpolation weights $\alpha_v$ based on the relative position of $\mathbf{x}$ within the voxel [S1]. Retrieve the per-bucket feature $\mathbf{F}_l[v](\mathbf{x})$ for each corner $v \in \mathcal{V}$ [S1]. Sum the weighted features:
    $$ \mathbf{f}_l(\mathbf{x}) = \sum_{v \in \mathcal{H}_l(\mathbf{x})} \alpha_v \cdot \mathbf{F}_l[v](\mathbf{x}) $$
    where $V = 2^D$ is the number of corners [S1]. For deep levels, $\mathbf{F}_l[v](\mathbf{x})$ is computed as a weighted sum of isotropic Gaussians centered at learnable means, with standard deviation implicitly proportional to the grid resolution and non-trainable [S1].
3.  **Concatenation:** Concatenate the features from all levels:
    $$ \mathbf{f}_{\text{concat}} = \mathbf{f}_1(\mathbf{x}) \oplus \mathbf{f}_2(\mathbf{x}) \oplus \dots \oplus \mathbf{f}_L(\mathbf{x}) $$
4.  **Decoding:** Pass the concatenated feature vector through a shared Multi-Layer Perceptron (MLP) with parameters $\boldsymbol{\theta}$ to produce the final output:
    $$ \mathcal{F}(\mathbf{x}) = \text{MLP}(\mathbf{f}_{\text{concat}}; \boldsymbol{\theta}) $$
    where $\mathcal{F}(\mathbf{x}): \mathbb{R}^D \rightarrow \mathbb{R}^F$ [S1].
5.  **Training:** Minimize a reconstruction loss augmented with a guidance loss that encourages the movement of Gaussians towards regions requiring more representation budget [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard primes for hashing D dimensions (up to 7D)
PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

def lagrangian_hash_forward(x, grids, offsets, L, C, D, N_min, b, B, num_lagrangian_levels):
    """
    x: input coordinate vector of size D, normalized to [0, 1]
    grids: list of L feature arrays or bucket structures
    offsets: list of L+1 integers, cumulative hash table sizes
    L: number of resolution levels
    C: feature channels per level
    D: input dimensionality
    N_min: minimum resolution base
    b: base of geometric progression
    B: bucket size threshold
    num_lagrangian_levels: number of deepest levels using Lagrangian points
    """
    concatenated_features = []

    for l in range(L):
        N_l = N_min * (b ** l)
        scale = N_l
        hashmap_size = offsets[l + 1] - offsets[l]

        # Map to grid space
        pos = [x[d] * scale + 0.5 for d in range(D)]
        pos_grid = [math.floor(p) for p in pos]
        frac = [p - pos_grid[d] for d in range(D)]

        level_feat = [0.0] * C

        # Iterate over 2^D voxel corners
        for idx in range(1 << D):
            w = 1.0
            local_grid = [0] * D

            for d in range(D):
                if (idx >> d) & 1:
                    w *= frac[d]
                    local_grid[d] = pos_grid[d] + 1
                else:
                    w *= (1.0 - frac[d])
                    local_grid[d] = pos_grid[d]

            # Hash lookup
            hash_val = 0
            for i in range(D):
                hash_val ^= local_grid[i] * PRIMES[i]

            # Determine hash range based on N_l vs B
            if N_l < B:
                # Injective map: indices in [1, N_l - 1]
                base_idx = ((hash_val % (N_l - 1)) + 1) * C
            else:
                # Hash function: indices in [0, B - 1]
                base_idx = (hash_val % B) * C

            # Feature retrieval
            if l >= L - num_lagrangian_levels:
                # Lagrangian: evaluate Gaussian mixture at x
                feature_val = evaluate_lagrangian_bucket(grids[l][base_idx // C], x, N_l)
            else:
                # Eulerian: static lookup
                feature_val = grids[l][base_idx : base_idx + C]

            # Accumulate weighted features
            for ch in range(C):
                level_feat[ch] += w * feature_val[ch]

        concatenated_features.extend(level_feat)

    return concatenated_features

def evaluate_lagrangian_bucket(bucket_data, x, resolution):
    """
    bucket_data: list of dicts/objects with 'mean', 'feature', 'weight'
    resolution: grid resolution N_l for sigma calculation
    """
    # Standard deviation is implicitly proportional to the grid resolution [S1]
    sigma = resolution * 0.5
    C = len(bucket_data[0]['feature'])
    total_feat = [0.0] * C
    for point in bucket_data:
        mean = point['mean']
        weight = point['weight']
        feat = point['feature']
        dist_sq = sum((x[d] - mean[d])**2 for d in range(len(x)))
        gauss_val = weight * math.exp(-dist_sq / (2 * sigma**2))
        for k in range(C):
            total_feat[k] += gauss_val * feat[k]
    return total_feat
```

**Edge Cases and Pitfalls:**
*   **Precision:** The standard deviation of the Gaussians in deep levels is implicitly proportional to the grid resolution and is non-trainable [S1].
*   **Boundaries:** The hash function behavior switches between an injective map on `[1, N_l - 1]` when $N_l < B$ and a modular hash on `[0, B - 1]` when $N_l \ge B$ [S1].
*   **Degenerate Input:** The method does not require careful initialization (e.g., from depth, COLMAP, or LiDAR) and does not rely on heuristics to grow or prune points, making it robust to degenerate initial scenes compared to pure point-based methods [S1].

## Subtopics

### [Lagrangian Per-Bucket Feature Representation](3527-lagrangian-per-bucket-feature-representation.md)
This method defines the feature retrieval mechanism for the deepest levels of a hierarchical hash grid in Lagrangian Hashing. Instead of storing static feature vectors in hash buckets, it computes features as a weighted sum of isotropic Gaussians centered at learnable means. This allows for continuous, position-dependent feature retrieval, distinguishing it from the static bucket lookups of InstantNGP. Choose this variant when adaptive, high-frequency detail reconstruction is required without manual point-cloud initialization overhead.

## Operating characteristics
*   **Time Complexity:** Feature retrieval is $O(1)$ per level due to hash table lookups, with interpolation cost proportional to the number of corners ($2^D$) [S1].
*   **Memory Complexity:** More memory efficient than traditional Eulerian grids for high-frequency details because points can adaptively allocate representation budget [S1].
*   **Measured Performance:** Achieves a PSNR of 35.60 dB with 6.68M parameters, compared to a baseline PSNR of 27.31 dB with 6.68M parameters [S1].
*   **Strengths:** High-quality novel view synthesis, memory efficiency, and no need for careful initialization or heuristic point management [S1].
*   **Limitations:** Requires a shared MLP decoder, and the Lagrangian component adds computational complexity to feature retrieval in deep levels compared to pure Eulerian methods [S1].
*   **When to Use:** Use when high-frequency detail reconstruction is needed with a limited memory budget, and when avoiding the complexity of point cloud initialization and growth heuristics is desired [S1].
*   **When Not to Use:** Avoid when strict deterministic grid indexing is required or when hardware lacks efficient floating-point Gaussian evaluation capabilities [G].

## Background
Lagrangian Hashing was introduced in 2024 by researchers from Simon Fraser University, University of Trento, University of Toronto, University of British Columbia, and Google DeepMind [S1]. It builds upon the hierarchical hash tables of InstantNGP and incorporates a point-based representation inspired by 3D Gaussian Splatting and PointNeRF [S1]. The method addresses the limitations of both Eulerian grids (fixed resolution, inefficient for high-frequency details) and Lagrangian point clouds (complex indexing, reliance on initialization) by combining them into a hybrid representation [S1]. It is primarily used for compact neural field representations and high-quality novel view synthesis [S1].

## Sources
[S1] Lagrangian Hashing for Compressed Neural Field Representations, https://doi.org/10.1007/978-3-031-73383-3_11, fetched 2026-10-26
