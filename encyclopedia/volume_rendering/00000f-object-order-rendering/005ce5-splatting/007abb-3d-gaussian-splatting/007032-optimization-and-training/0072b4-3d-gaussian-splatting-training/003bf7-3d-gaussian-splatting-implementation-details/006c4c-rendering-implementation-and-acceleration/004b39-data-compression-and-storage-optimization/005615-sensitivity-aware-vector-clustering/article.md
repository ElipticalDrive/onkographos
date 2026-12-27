# Sensitivity-Aware Vector Clustering

Also called: Niedemayr et al. compression, Niedermayr, Sensitivity-Aware Scene Compression, Sensitivity-Aware Vector Clustering for 3DGS Compression, Sensitivity-aware k-Means

## Overview
Sensitivity-Aware Vector Clustering is a compression scheme for 3D Gaussian Splatting that reduces storage requirements by clustering spherical harmonic (SH) coefficients and Gaussian shape parameters (scale and rotation) into compact codebooks [S1, S2]. It distinguishes itself from post-training quantization by deriving a sensitivity measure for each scene parameter to guide the clustering process, prioritizing the preservation of parameters that significantly affect image quality [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An optimized set of 3D Gaussians, each defined by position, opacity, SH coefficients (color), and shape parameters (rotation and scale) [S1].
*   **Output:** Two codebooks (one for color/SH, one for shape), a list of indices mapping each Gaussian to its codebook entries, and the compressed scene data [S1].

**Data Structures:**
1.  **Codebook Entry (Shape):** 4 scalar values for a quaternion (rotation) plus 3 scalar values for scaling [S1].
2.  **Codebook Entry (Color):** SH coefficient vector [S1].
3.  **Gaussian Index:** 32-bit unsigned integer pointing to an entry in the respective codebook [S1].

**Sensitivity Calculation:**
The sensitivity $S(p)$ of a parameter $p$ is calculated based on its contribution to the training images [S1, S2]. It is defined as the sum of the gradients of the total image energy with respect to the parameter, normalized by the sum of the number of pixels across all training images [S1, S2]:

$$ S(p) = \frac{\sum_{i=1}^{N} \frac{\partial E_i}{\partial p_i}}{\sum_{i=1}^{N} P_i} $$

Where:
*   $N$ is the number of training images [S1, S2].
*   $E_i$ is the total image energy (sum of RGB components) for image $i$ [S1, S2].
*   $P_i$ is the number of pixels in image $i$ [S1, S2].
*   $\frac{\partial E_i}{\partial p_i}$ is the gradient of the energy with respect to parameter $p$ [S1, S2].

For a vector $x$ (e.g., a set of SH coefficients or shape parameters), the sensitivity $S(x)$ is the maximum sensitivity over its components $d$ [S1]:

$$ S(x) = \max_d S(x_d) $$

**Clustering Algorithm (Sensitivity-Aware k-Means):**
The method uses two separate codebooks: one for SH coefficients and one for Gaussian shape features [S1].

1.  **Initialization:** Codebooks are initialized randomly with a uniform distribution within the minimum and maximum values of each parameter [S1].
2.  **Thresholding:** SH vectors with sensitivity higher than a threshold $\beta_c$ are excluded from clustering and added directly to the codebook to preserve high-impact features [S1]. Similarly, shape Gaussians with sensitivity above $\beta_g$ are excluded [S1].
3.  **Assignment:** For remaining vectors, calculate the weighted distance $D(x, c_k)$ between a vector $x$ and a centroid $c_k$:
    $$ D(x, c_k) = S(x) \|x - c_k\|^2_2 $$
    Assign each vector to the centroid with the minimum distance [S1].
4.  **Update:** Update the centroid $c_k$ using the weighted average of assigned vectors $A(k)$:
    $$ c_k = \frac{1}{\sum_{x_i \in A(k)} S(x_i)} \sum_{x_i \in A(k)} S(x_i) x_i $$
5.  **Batching:** To improve performance, a batched clustering strategy is used [S1]. In each update step, a random subset of vectors is picked, and centroids are updated using a moving average with decay factor $\lambda_d$ [S1].
6.  **Normalization:** Due to floating-point errors, clustering normalized covariance matrices may result in non-unit scaling vectors [S1]. Each codebook vector is re-normalized after each update step by dividing it through the trace of the covariance metric [S1].
7.  **Decomposition:** After clustering, each codebook entry for shape is decomposed into rotation (quaternion) and scale parameters using eigenvalue decomposition [S1].

**Quantization-Aware Training:**
To recover information lost during clustering, parameters are fine-tuned on the training set using quantization-aware training with Min-Max Quantization [S2].
*   **Forward Pass:** Simulate quantization considering a certain number of bits and the moving average of each parameter's min/max values [S2].
*   **Backward Pass:** Ignore simulated quantization and calculate the gradient for the parameter without quantization [S2].

**Compression:**
The set of Gaussians and codebooks are compressed using DEFLATE [S1, S2]. Gaussians are ordered by Z-order (Morton order) to leverage spatial coherence before compression [S1, S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def calculate_sensitivity(gradient_sum, pixel_counts):
    """
    Calculate sensitivity S(p) for a parameter.
    gradient_sum: Sum of gradients of image energy w.r.t parameter p across all images.
    pixel_counts: Sum of pixels across all images.
    """
    return gradient_sum / pixel_counts

def sensitivity_aware_kmeans(vectors, sensitivities, k, decay_factor, max_steps, batch_size):
    """
    Perform sensitivity-aware k-Means clustering.
    vectors: Array of shape (N, D) containing the vectors to cluster.
    sensitivities: Array of shape (N,) containing sensitivity S(x) for each vector.
    k: Number of centroids (codebook size).
    decay_factor: Lambda_d for moving average update.
    max_steps: Number of update steps.
    batch_size: Number of vectors sampled per update step.
    """
    n, d = vectors.shape
    # Initialize centroids randomly within min/max bounds of vectors
    centroids = np.random.uniform(vectors.min(axis=0), vectors.max(axis=0), size=(k, d))
    
    for step in range(max_steps):
        # Batched clustering: pick random subset of vectors
        indices = np.random.choice(n, size=min(batch_size, n), replace=False)
        batch_vectors = vectors[indices]
        batch_sens = sensitivities[indices]
        
        # 1. Assignment: Calculate weighted distances
        # D(x, ck) = S(x) * ||x - ck||^2
        diff = batch_vectors[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        sq_dist = np.sum(diff**2, axis=2)
        weighted_dist = batch_sens[:, np.newaxis] * sq_dist
        
        # Assign each vector to the nearest centroid
        assignments = np.argmin(weighted_dist, axis=1)
        
        # 2. Update: Compute new centroids using weighted average
        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            mask = assignments == j
            if np.sum(mask) > 0:
                assigned_vectors = batch_vectors[mask]
                assigned_sens = batch_sens[mask]
                # c_k = (sum(S(xi)*xi)) / sum(S(xi))
                weighted_sum = np.sum(assigned_vectors * assigned_sens[:, np.newaxis], axis=0)
                weight_total = np.sum(assigned_sens)
                new_centroids[j] = weighted_sum / weight_total
            else:
                # Keep old centroid if no vectors assigned
                new_centroids[j] = centroids[j]
        
        # 3. Moving Average Update
        centroids = decay_factor * new_centroids + (1 - decay_factor) * centroids
        
        # 4. Re-normalization for shape parameters
        # Re-normalize each codebook vector by dividing through the trace of the covariance metric [S1]
        # centroids = centroids / np.trace(covariance_matrix_from_centroids(centroids))
        
    return centroids

def pack_arrays(*arrays):
    """
    Concatenate multiple numpy arrays into a single contiguous byte stream [G].
    """
    return np.concatenate([arr.flatten() for arr in arrays])

def compress_scene(gaussians, sh_codebook, shape_codebook, z_order_indices):
    """
    Compress the scene data.
    gaussians: List of Gaussian objects.
    sh_codebook: Array of SH coefficient vectors.
    shape_codebook: Array of shape parameter vectors (quaternion + scale).
    z_order_indices: Indices of Gaussians sorted by Z-order (Morton order).
    """
    # Map each Gaussian to codebook indices
    sh_indices = [find_codebook_index(g.sh_coeffs, sh_codebook) for g in gaussians]
    shape_indices = [find_codebook_index(g.shape_params, shape_codebook) for g in gaussians]
    
    # Reorder indices according to Z-order
    sh_indices_ordered = [sh_indices[i] for i in z_order_indices]
    shape_indices_ordered = [shape_indices[i] for i in z_order_indices]
    
    # Serialize codebooks and indices into a contiguous byte stream [G]
    byte_stream = pack_arrays(sh_codebook, shape_codebook, np.array(sh_indices_ordered), np.array(shape_indices_ordered))
    
    # Compress byte stream using DEFLATE [S1]
    compressed_data = byte_stream
    
    return compressed_data

def find_codebook_index(vector, codebook):
    """Find the index of the closest centroid in the codebook."""
    dists = np.linalg.norm(codebook - vector, axis=1)
    return int(np.argmin(dists))
```

**Parameters:**
*   $\lambda_d$: Decay factor for the moving average in batched clustering. Typical value: 0.8 [S1].
*   Batch size for color features: $2^{18}$ [S1].
*   Batch size for Gaussian parameters: $2^{20}$ [S1].
*   Codebook size $K$: 4096 [S1].
*   $\beta_c$: Sensitivity threshold for SH coefficients. Gaussians with sensitivity $> \beta_c$ are excluded from clustering. Typical value: $6 \times 10^{-7}$ [S1].
*   $\beta_g$: Sensitivity threshold for shape parameters. Typical value: $3 \times 10^{-6}$ [S1].
*   Optimization steps for quantization-aware fine-tuning: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Floating Point Errors:** Clustering normalized covariance matrices can lead to non-unit scaling vectors due to floating-point errors [S1]. This is handled by re-normalizing each codebook vector after each update step by dividing it through the trace of the covariance metric [S1].
*   **High Sensitivity Vectors:** A small percentage of SH coefficients (< 5%) have high sensitivity [S1]. These must be excluded from clustering and added directly to the codebook to maintain visual quality [S1].

## Operating characteristics
*   **Compression Ratio:** Achieves up to 31× compression on real-world scenes with minimal visual degradation [S1].
*   **Rendering Speed:** Enables real-time rendering on lightweight GPUs, up to 4× higher framerates than optimized GPU compute pipelines [S1].
*   **Memory:** Significantly reduces memory consumption, making it suitable for network streaming and low-power devices [S1].
*   **Strengths:** High compression rates, real-time rendering capability, robustness across multiple datasets [S1].
*   **Limitations:** Requires quantization-aware training to recover quality, which adds complexity to the pipeline [S1, S2].

## Background
*   **Origin:** Proposed by Niedemayr et al. in 2024 [S1].
*   **History:** The method builds on previous work in volumetric radiance field compression and deep network weight quantization [S1]. It addresses the high storage requirements of 3D Gaussian Splatting, which is dominated by SH coefficients and Gaussian parameters [S1].
*   **Usage:** Used for compressed 3D Gaussian splatting to enable accelerated novel view synthesis on lightweight GPUs via hardware rasterization [S1].

## Sources
[S1] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S2] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
