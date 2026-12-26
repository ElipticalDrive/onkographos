# Spherical Harmonics Vector Quantization

Also called: SH clustering, SH palette, SH VQ

## Overview
Spherical Harmonics Vector Quantization (SH VQ) is a compression technique for 3D Gaussian Splatting that replaces per-splat SH coefficients with indices pointing to a shared palette of distinct SH vectors, significantly reducing memory footprint at the cost of minor lighting artifacts [S1, unofficial][S2]. Unlike methods that exploit spatial correlation between neighboring Gaussians, SH VQ treats each splat's SH data independently, clustering millions of high-dimensional vectors into a fixed-size palette [S1, unofficial][S2]. This approach sets it apart from spatially-aware compression methods like [Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC](16750-hybrid-compression-method-for-trained-3d-gaussian-splatting-models-based-on-vq-and-hevc.md) by avoiding inter-splat prediction, which simplifies implementation but can introduce localized color inconsistencies [S2].

## How it works
**Inputs:** A set of $N$ 3D Gaussians, each with a spherical harmonic coefficient vector $\mathbf{c}_i \in \mathbb{R}^{45}$ (excluding the zeroth-order SH coefficient, which is treated as the base color) [S1, unofficial].
**Outputs:** A palette $\mathcal{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_K\}$ of $K$ distinct SH vectors, and an index map $\mathcal{I} = \{i_1, \dots, i_N\}$ where $i_j \in \{1, \dots, K\}$ is the index of the closest palette item to $\mathbf{c}_j$ [S1, unofficial].

**Data Structures:**
1.  **Palette:** A list of $K$ vectors, each of size 45. Stored as FP16 (16-bit floating point) [S1, unofficial].
    *   Size: $K \times 45 \times 2$ bytes. For $K=16,000$, this is $\approx 1.44$ MB [S1, unofficial].
2.  **Index Map:** A list of $N$ integers, each 16 bits wide, storing the index into the palette [S1, unofficial].
    *   Size: $N \times 2$ bytes. For $N=6.1 \times 10^6$ (bike scene), this is $\approx 12$ MB [S1, unofficial].

**Parameters:**
*   **Palette Size ($K$):** Typically 4,000 to 16,000 items [S1, unofficial].
    *   $K=16,000$ ("Low" preset): Retains shininess effects, PSNR $\approx 35.17$ (bike scene) [S1, unofficial].
    *   $K=4,000$ ("Very Low" preset): Lower quality, PSNR $\approx 32.27$ (bike scene) [S1, unofficial].
*   **SH Dimensionality:** 45 floats per splat (15 per RGB channel) [S1, unofficial].

**Algorithm Steps:**
1.  **Collect Data:** Gather all $N$ SH coefficient vectors $\mathbf{c}_j$ from the scene [S1, unofficial].
2.  **Cluster:** Perform vector quantization (clustering) on the dataset $\{\mathbf{c}_j\}$ to find $K$ centroid vectors $\mathbf{p}_k$ that minimize the distortion metric (typically Euclidean distance) [S1, unofficial].
    *   Implementation Note: Standard k-means is too slow for millions of splats in 45 dimensions due to the curse of dimensionality [S1, unofficial]. A mini-batch k-means variant is recommended [S1, unofficial].
    *   Performance: A custom mini-batch k-means implementation runs $\approx 3\times$ faster than Faiss and reportedly yields better quality for this task [S1, unofficial].
3.  **Assign Indices:** For each splat $j$, find the palette index $i_j$ such that:
    $$ i_j = \arg\min_{k \in \{1, \dots, K\}} \| \mathbf{c}_j - \mathbf{p}_k \|_2 $$
    [S1, unofficial].
4.  **Store:** Save the palette $\mathcal{P}$ and the index map $\mathcal{I}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spherical_harmonics_vector_quantization(sh_data: list, k: int, max_iters: int = 20) -> tuple:
    """
    Compress SH data using mini-batch vector quantization.
    
    Args:
        sh_data: List of N numpy arrays, each shape (45,), representing SH coefficients 
                 (excluding the 0th order color term).
        k: Number of palette items (e.g., 4000 or 16000).
        max_iters: Number of mini-batch iterations [G].
        
    Returns:
        palette: Array of shape (k, 45), the cluster centers.
        indices: Array of shape (N,), indices into the palette for each splat.
    """
    import numpy as np
    
    data = np.array(sh_data, dtype=np.float32)
    n_splats = data.shape[0]
    
    # Initialize centroids randomly from the data
    rng = np.random.default_rng(42)
    centroid_indices = rng.choice(n_splats, k, replace=False)
    centroids = data[centroid_indices].copy()
    
    # Tracking arrays for incremental updates
    counts = np.zeros(k, dtype=np.float32)
    sums = np.zeros((k, 45), dtype=np.float32)
    
    # Mini-batch K-Means Iteration
    for _ in range(max_iters):
        # Sample a mini-batch of data
        batch_size = 10000
        batch_indices = rng.choice(n_splats, batch_size, replace=False)
        batch = data[batch_indices]
        
        # Assign batch points to nearest centroid (squared Euclidean distance)
        batch_sq = np.sum(batch**2, axis=1, keepdims=True)
        cent_sq = np.sum(centroids**2, axis=1, keepdims=True).T
        cross = batch @ centroids.T
        dists = batch_sq + cent_sq - 2 * cross
        
        nearest_centroids = np.argmin(dists, axis=1)
        
        # Incremental update: accumulate batch statistics
        for c_idx in range(k):
            mask = nearest_centroids == c_idx
            if np.any(mask):
                counts[c_idx] += np.sum(mask)
                sums[c_idx] += np.sum(batch[mask], axis=0)
        
        # Update centroids
        safe_counts = np.maximum(counts, 1.0)
        centroids = sums / safe_counts[:, None]
        # Reset accumulators for next iteration
        counts[:] = 0.0
        sums[:] = 0.0
        
    # Final Assignment Pass
    data_sq = np.sum(data**2, axis=1, keepdims=True)
    cent_sq = np.sum(centroids**2, axis=1, keepdims=True).T
    cross = data @ centroids.T
    dists = data_sq + cent_sq - 2 * cross
    
    indices = np.argmin(dists, axis=1)
    
    return centroids, indices
```

**Edge Cases and Pitfalls:**
*   **Curse of Dimensionality:** Clustering millions of splats in 45 dimensions is computationally expensive and slow [S1, unofficial].
*   **Localized Color Inconsistency:** Because VQ codevector selection does not use reconstructed values or spatial predictions of neighboring Gaussians, a codevector with differing color characteristics may be assigned to an individual Gaussian, causing localized color artifacts [S2].
*   **Precision:** Storing indices as 16 bits is fixed, even if $K < 65,536$, wasting some bits [S1, unofficial].

## Subtopics

### VQ-Based SH-AC Compression
A variant that independently quantizes the SH-AC (Spherical Harmonics - Ambient Color) vector of each Gaussian by mapping it to a VQ codevector, rather than exploiting spatial correlation between neighbors [S2]. Unlike methods using HEVC spatial prediction, this approach does not use reconstructed values of neighboring Gaussians during codevector selection [S2]. This can lead to localized color distortions inconsistent with surrounding tones [S2]. However, it achieves smaller bitstream sizes (e.g., 7.44 MB vs 9.60 MB for the anchor on the Bartender dataset at RP2) [S2].

## Operating characteristics
**Time Complexity:** Clustering is the dominant cost. Standard k-means is slow for $N \gg K$ in high dimensions [S1, unofficial]. Mini-batch k-means reduces this but remains non-trivial [S1, unofficial]. Assignment computes distances for $N$ splats against $K$ centroids in $D=45$ dimensions, yielding $O(N \cdot K \cdot D)$ complexity [G].
**Memory Complexity:**
*   Palette: $O(K \cdot D)$ bytes. For $K=16,000$, $\approx 1.44$ MB [S1, unofficial].
*   Indices: $O(N)$ bits. For $N=6.1 \times 10^6$, $\approx 12$ MB [S1, unofficial].
*   Total: Significantly less than raw SH data (1.1 GB for bike scene) [S1, unofficial].
**Performance:**
*   Bike Scene (6.1M splats):
    *   Low (16k palette): 98MB total data, PSNR 35.17 [S1, unofficial].
    *   Very Low (4k palette): 79MB total data, PSNR 32.27 [S1, unofficial].
*   Retains "shininess" effects at the cost of minor lighting artifacts [S1, unofficial].
**Strengths:** Simple implementation, no external dependencies (if custom k-means is used), significant size reduction [S1, unofficial].
**Limitations:** Potential for localized color inconsistencies due to lack of spatial correlation exploitation [S2]. Clustering millions of splats in 45 dimensions is slow due to the curse of dimensionality [S1, unofficial]. While specialized libraries like Faiss are fast, a custom mini-batch k-means implementation runs $\approx 3\times$ faster and avoids external dependencies [S1, unofficial].

## Background
Originated as a practical compression technique for 3D Gaussian Splatting in real-time engines (e.g., Unity) to reduce the large memory footprint of SH coefficients [S1, unofficial]. The author of the primary source implemented a custom mini-batch k-means in C# to avoid dependencies like Faiss and scikit-learn, which were either too slow or added external requirements [S1, unofficial]. The method is used in "Low" and "Very Low" quality presets for Gaussian Splatting viewers [S1, unofficial]. A related academic approach, VQ-Based SH-AC Compression, formalized the independent quantization aspect for compressed 3DGS models [S2].

## Sources
[S1] Making Gaussian Splats more smaller, https://aras-p.info/blog/2023/09/27/Making-Gaussian-Splats-more-smaller/, fetched 2026-10-26 (unofficial)
[S2] Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC., https://doi.org/10.3390/s26134125, fetched 2026-10-27
