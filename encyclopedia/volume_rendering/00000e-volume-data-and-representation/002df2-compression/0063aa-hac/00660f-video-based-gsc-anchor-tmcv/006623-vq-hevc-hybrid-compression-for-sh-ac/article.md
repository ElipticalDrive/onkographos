# VQ-HEVC Hybrid Compression for SH-AC

Also called: Two-Stage VQ with HEVC

## Overview
This method replaces the direct HEVC coding of Spherical Harmonics (SH) coefficient (SH-AC) attribute maps in the Video-based GSC Anchor pipeline with a Vector Quantization (VQ)-based representation, targeting the low spatial correlation of SH-AC data [S1]. It preserves the anchor procedure for all other attributes (position, scale, rotation, opacity, SH-DC), isolating the effect of the SH-AC representation change [S1]. Unlike standalone methods that prune Gaussians or modify multiple attributes, this approach integrates VQ indices into the existing video coding framework by packing them into 2D index maps compressed via HEVC lossless mode [S1].

## How it works
**Inputs:** A trained 3D Gaussian Splatting (3DGS) model with $N$ Gaussians, each having 45 SH-AC coefficients [S1].
**Outputs:** Compressed bitstream containing HEVC-coded index maps and metadata (codebooks, grouping info, normalization parameters) [S1].

### Data Structures
1. **Codebooks:**
    *   **Stage 1 Codebook ($C_1$):** Size $1024 \times 45$, stores 45-dimensional centroid vectors [S1].
    *   **Stage 2 Codebooks ($C_{2,g}$):** For each group $g \in \{1, \dots, G\}$, a codebook of size $1024 \times D_g$, where $D_g = 45/G$ is the number of dimensions in group $g$ [S1].
2. **Index Maps:**
    *   **Coarse Index Map ($I_1$):** 2D array of shape $(H, W)$, storing 10-bit integers (indices into $C_1$) [S1].
    *   **Residual Index Maps ($I_{2,g}$):** $G$ separate 2D arrays of shape $(H, W)$, storing indices into respective $C_{2,g}$ [S1].
3. **Metadata:**
    *   Min/Max values for each of the 45 SH-AC dimensions (original and residual) [S1].
    *   Grouping information mapping original dimensions to sub-vector groups [S1].
    *   Trained codebooks for Stage 1 and all Stage 2 groups [S1].

### Algorithm Steps

1. **PLAS Reordering:** Apply PLAS-based reordering to the 3DGS model to spatially correlate attributes, as defined in the parent [Video-based GSC Anchor (TMCV)](19527-video-based-gsc-anchor-tmcv.md) [S1].
2. **Normalization:** Normalize the 45 SH-AC coefficient dimensions independently across all $N$ Gaussians [S1]. For dimension $d \in \{1, \dots, 45\}$, find min $x_d^{min}$ and max $x_d^{max}$ [S1]. Compute normalized coefficient $\tilde{x}_{i,d}$ for Gaussian $i$:
    $$ \tilde{x}_{i,d} = \frac{x_{i,d} - x_d^{min}}{\max(x_d^{max} - x_d^{min}, \epsilon)} $$
    where $\epsilon = 10^{-8}$ [S1].
3. **Stage 1 VQ (Coarse Quantization):** Train a codebook $C_1$ of size $1024$ on the full 45-dimensional normalized vectors $\tilde{\mathbf{x}}_i$ using MiniBatch K-means [S1]. For each Gaussian $i$, find the nearest codeword $\mathbf{c}_{1,i} \in C_1$ [S1]. Store the index $idx_{1,i}$ and compute the residual vector $\mathbf{r}_i = \mathbf{x}_i - \mathbf{c}_{1,i}$ for each Gaussian $i$, where $\mathbf{x}_i$ is the original SH-AC vector [S1]. Collect dimension-wise residuals $\mathbf{r}_d = [r_{1,d}, \dots, r_{N,d}]^T$ [S1].
4. **Residual Processing and Grouping:** Normalize each dimension-wise residual vector independently:
    $$ \bar{r}_{i,d} = \frac{r_{i,d} - r_d^{min}}{\max(r_d^{max} - r_d^{min}, \epsilon)} $$
    where $r_d^{min}, r_d^{max}$ are min/max of $\mathbf{r}_d$ [S1]. Define normalized residual-dimension vector $\bar{\mathbf{r}}_d = [\bar{r}_{1,d}, \dots, \bar{r}_{N,d}]^T$ [S1]. Compute pairwise Euclidean distance between dimensions $d$ and $j$:
    $$ \delta(d,j) = ||\bar{\mathbf{r}}_d - \bar{\mathbf{r}}_j||_2 $$
    [S1]. Perform KNN-based greedy grouping: Select an unassigned dimension as reference, greedily add nearest unassigned dimensions until the group size $D_g = 45/G$ is reached [S1]. Repeat until every SH-AC dimension is assigned exactly once to $G$ non-overlapping groups [S1].
5. **Stage 2 VQ (Residual Quantization):** For each group $g$, extract the sub-vectors of residuals corresponding to the dimensions in group $g$ [S1]. Train a codebook $C_{2,g}$ of size $1024$ on these sub-vectors using MiniBatch K-means [S1]. Perform Product Quantization (PQ): For each Gaussian $i$, find the nearest codeword $\mathbf{c}_{2,i,g} \in C_{2,g}$ for each group $g$ [S1]. Store indices $idx_{2,i,g}$ [S1].
6. **Zero-Masked Residual VQ:** Identify residual vectors with small magnitudes [S1]. Explicitly map these small residual vectors to the zero index in the respective codebooks to increase sparsity in the index maps [S1].
7. **Index Map Packing:** Pack the first-stage indices into a single 2D map $I_1$ (YUV400 format, 10-bit depth) [S1]. Pack the residual indices for each group $g$ into $G$ separate 2D maps $I_{2,g}$ (YUV400 format) [S1]. Total frames: $G + 1$ [S1].
8. **HEVC Encoding:** Compress the sequence of $G+1$ index maps using HEVC in lossless mode [S1]. Transmit codebooks and metadata as side information [S1].
9. **Decoding (Reconstruction):** Decode HEVC bitstream to retrieve indices $idx_{1,i}$ and $idx_{2,i,g}$ [S1]. Retrieve coarse codeword $\mathbf{c}_{1,i}$ from $C_1$ [S1]. Retrieve residual codewords from the second-stage codebooks [S1]. Reorder residual codewords using the transmitted grouping information, add to the coarse codeword, and inverse-normalize to reconstruct the 45-dimensional SH-AC vector [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from sklearn.cluster import MiniBatchKMeans

def get_grid_shape(n):
    """Derive 2D grid dimensions from N Gaussians based on PLAS reordering [G]."""
    h = int(np.ceil(np.sqrt(n)))
    w = int(np.ceil(n / h))
    return h, w

def vq_hevc_shac_compress(gaussians, N, G=9, K=1024, epsilon=1e-8):
    """
    Compress SH-AC coefficients using Two-Stage VQ with HEVC.
    
    Args:
        gaussians: List of N Gaussians, each with 45 SH-AC coefficients.
        N: Number of Gaussians.
        G: Number of residual groups.
        K: Codebook size for both stages (1024) [S1].
        epsilon: Numerical stability constant (1e-8) [S1].
        
    Returns:
        metadata: Dict containing codebooks, grouping, min/max values.
        index_maps: List of 2D numpy arrays (coarse + G residual maps).
    """
    # 1. Extract and Normalize SH-AC
    # Shape: (N, 45)
    sh_ac = np.array([g.sh_ac for g in gaussians])
    
    # Min/Max for normalization
    sh_min = np.min(sh_ac, axis=0)
    sh_max = np.max(sh_ac, axis=0)
    
    # Normalize
    sh_norm = (sh_ac - sh_min) / np.maximum(sh_max - sh_min, epsilon)
    
    # 2. Stage 1 VQ
    # Train codebook on full 45-dim normalized vectors
    kmeans1 = MiniBatchKMeans(n_clusters=K, random_state=42)
    kmeans1.fit(sh_norm)
    c1 = kmeans1.cluster_centers_
    
    # Get indices and residuals
    idx1 = kmeans1.predict(sh_norm)
    # Reconstruct coarse vectors in normalized space
    c1_recon_norm = c1[idx1]
    
    # Compute residual as difference between original and reconstructed vectors [S1]
    # Scale reconstructed back to original space for accurate residual calculation
    c1_recon_orig = c1_recon_norm * np.maximum(sh_max - sh_min, epsilon) + sh_min
    residuals = sh_ac - c1_recon_orig  # Shape: (N, 45)
    
    # 3. Residual Grouping
    # Normalize residuals per dimension independently [S1]
    res_min = np.min(residuals, axis=0)
    res_max = np.max(residuals, axis=0)
    res_norm = (residuals - res_min) / np.maximum(res_max - res_min, epsilon)
    
    # Compute pairwise Euclidean distance between dimensions [S1]
    # res_norm shape: (N, 45). Distance between columns d and j.
    D = np.zeros((45, 45))
    for d in range(45):
        for j in range(45):
            D[d, j] = np.linalg.norm(res_norm[:, d] - res_norm[:, j])
            
    # KNN-based greedy grouping [S1]
    groups = []
    unassigned = set(range(45))
    dim_per_group = 45 // G
    
    while unassigned:
        # Pick first unassigned as reference
        ref = min(unassigned)
        group = [ref]
        unassigned.remove(ref)
        
        # Greedily add nearest unassigned until group size is reached [S1]
        while len(group) < dim_per_group and unassigned:
            best_dim = None
            best_dist = float('inf')
            for u in unassigned:
                # Distance to group: min distance to any member in current group
                dist_to_group = min(D[u, g] for g in group)
                if dist_to_group < best_dist:
                    best_dist = dist_to_group
                    best_dim = u
            
            group.append(best_dim)
            unassigned.remove(best_dim)
            
        groups.append(group)
        
    # 4. Stage 2 VQ (PQ)
    idx2_maps = []
    c2_list = []
    
    for g_idx, group_dims in enumerate(groups):
        # Extract sub-vectors for this group
        # Shape: (N, len(group_dims))
        sub_vectors = residuals[:, group_dims]
        
        # Train codebook independently on residual sub-vectors [S1]
        kmeans2 = MiniBatchKMeans(n_clusters=K, random_state=42)
        kmeans2.fit(sub_vectors)
        c2 = kmeans2.cluster_centers_
        c2_list.append(c2)
        
        # Quantize
        idx2 = kmeans2.predict(sub_vectors)
        
        # Zero-masking: Map small residual vectors to index 0 [S1]
        # Threshold value not specified in sources [G]
        threshold = 1e-6
        sub_residuals_norm = np.linalg.norm(sub_vectors, axis=1)
        small_residuals = sub_residuals_norm < threshold
        idx2[small_residuals] = 0
        
        idx2_maps.append(idx2)
        
    # 5. Pack Index Maps
    # Reshape (N,) to 2D grid (H, W) based on PLAS ordering [G]
    H, W = get_grid_shape(N)
    
    coarse_map = idx1.reshape(H, W)
    residual_maps = [idx.reshape(H, W) for idx in idx2_maps]
    
    index_maps = [coarse_map] + residual_maps
    
    # 6. Metadata
    metadata = {
        'c1': c1,
        'c2': c2_list,
        'groups': groups,
        'sh_min': sh_min,
        'sh_max': sh_max,
        'res_min': res_min,
        'res_max': res_max,
        'epsilon': epsilon
    }
    
    return metadata, index_maps

def vq_hevc_shac_decode(metadata, index_maps):
    """
    Reconstruct SH-AC coefficients from decoded index maps.
    """
    c1 = metadata['c1']
    c2_list = metadata['c2']
    groups = metadata['groups']
    sh_min = metadata['sh_min']
    sh_max = metadata['sh_max']
    res_min = metadata['res_min']
    res_max = metadata['res_max']
    epsilon = metadata['epsilon']
    
    coarse_map = index_maps[0]
    residual_maps = index_maps[1:]
    
    # Flatten maps to 1D
    idx1 = coarse_map.flatten()
    idx2_list = [idx.flatten() for idx in residual_maps]
    
    N = len(idx1)
    sh_ac_recon = np.zeros((N, 45))
    
    # Stage 1 Reconstruction
    c1_recon = c1[idx1]
    # Inverse normalize Stage 1
    sh_ac_recon += c1_recon * np.maximum(sh_max - sh_min, epsilon) + sh_min
    
    # Stage 2 Reconstruction
    for g_idx, group_dims in enumerate(groups):
        idx2 = idx2_list[g_idx]
        c2 = c2_list[g_idx]
        c2_recon = c2[idx2]
        
        # Inverse normalize Stage 2 residuals
        c2_recon_orig = c2_recon * np.maximum(res_max[group_dims] - res_min[group_dims], epsilon) + res_min[group_dims]
        
        # Add to corresponding dimensions [S1]
        sh_ac_recon[:, group_dims] += c2_recon_orig
        
    return sh_ac_recon
```

## Subtopics

### HEVC-Based Encoding of VQ Indices
This variant specifies the exact encoding parameters for the index maps [S1]. It uses HEVC lossless mode to ensure exact preservation of indices, as any change in an index selects a different codeword [S1]. The index frames are arranged as a YUV400 video sequence (single-channel scalar values) [S1]. The layout consists of 1 frame for coarse 10-bit indices and $G$ frames for residual indices (one per sub-vector group), totaling $G+1$ frames [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the MiniBatch K-means training for Stage 1 ($O(N \cdot 45 \cdot K \cdot T_1)$) and Stage 2 ($O(N \cdot \sum D_g \cdot K \cdot T_2)$), where $T$ is the number of iterations [G]. The KNN grouping is $O(45^2 \cdot N)$ for distance calculation and $O(45^2)$ for grouping [G]. HEVC encoding is $O(H \cdot W \cdot \text{complexity})$ [G].
*   **Memory Complexity:** Requires storing $N \times 45$ coefficients, codebooks ($K \times 45 + G \times K \times D_g$), and index maps ($N$ integers) [G].
*   **Strengths:** Isolates the SH-AC compression problem, allowing the use of efficient VQ for low-spatial-correlation data while leveraging HEVC for the rest [S1]. Zero-masking increases sparsity, improving HEVC lossless coding efficiency [S1].
*   **Limitations:** Requires lossless HEVC for indices, which may have higher bitrate than entropy-coded indices if sparsity is not high enough [S1].
*   **When to use:** When the GSC anchor pipeline is already in use and SH-AC coefficients are the bottleneck [S1]. When high fidelity is required (lossless indices) and computational resources allow for VQ training [S1].

## Background
This method was proposed to address the inefficiency of directly HEVC-coding SH-AC coefficients in the video-based MPEG GSC anchor [S1]. It builds on the observation that SH-AC vectors have low spatial correlation, making them poor candidates for standard video coding without transformation [S1]. The method integrates Residual Vector Quantization (RVQ) and Product Quantization (PQ) into the GSC anchor framework [S1]. It was evaluated under the GSC Common Test Conditions (CTC) [S1].

## Sources
[S1] Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC., https://doi.org/10.3390/s26134125, fetched 2026-10-27
