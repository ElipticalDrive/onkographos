# Codebook Quantization

Also called: Clustering-based Codebook, K-means Codebook Quantization, Post-processing Quantization, Quantization via Codebooks

## Overview
Codebook Quantization is a post-processing compression technique for 3D Gaussian Splatting that replaces high-precision floating-point attribute values with indices into pre-computed codebooks [S1]. It solves the problem of excessive memory consumption in large-scale Gaussian representations by exploiting the low sensitivity of opacity, scale, rotation, and spherical harmonic (SH) coefficients to quantization errors [S1]. Unlike position data, which requires high precision to maintain geometric fidelity, these attributes can be clustered into a small set of representative values, achieving an average memory reduction of 96.3% (approximately 27x) with minimal visual degradation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The fully trained set of $N$ 3D Gaussians, where each Gaussian $i$ has position $\mathbf{p}_i$, scale $\mathbf{s}_i$, rotation quaternion $\mathbf{q}_i$, opacity $\alpha_i$, and SH coefficients $\mathbf{c}_i$ [S1].
*   **Output:** A compressed representation storing 16-bit half-float positions, 1-byte codebook indices for all other attributes, and 16-bit half-float codebook entries, along with the codebook tables themselves [S1].

**Data Structures:**
1.  **Codebook:** A lookup table mapping a 1-byte index ($0 \dots 255$) to a quantized value [S1].
2.  **Primitive Attributes:**
    *   Position: Stored as 16-bit half-floats (3 components) [S1].
    *   Other Attributes: Stored as 1-byte indices pointing to the respective codebooks [S1].

**Numbered Steps:**

1.  **Attribute Selection:** Identify attributes suitable for quantization [S1]. These are opacity, scale (3 components), rotation (quaternion components), base color, and SH coefficients. Position is excluded [S1].
2.  **Codebook Generation (K-means Clustering):** For each attribute group, perform K-means clustering on the training data to generate a codebook of size $K=256$ [S1].
    *   **Opacity:** One codebook.
    *   **Scale:** One shared codebook for the 3D vector, but the three scalar components are treated separately, yielding one index per component [S1].
    *   **Rotation:** One codebook for the real part of the quaternion, and one for the imaginary components [S1].
    *   **Color/SH:** One codebook for base color coefficients [S1]. One codebook per 3-channel color component for each of the 15 SH coefficient groups [S1].
3.  **Index Assignment:** For each Gaussian $i$ and each quantized attribute, find the index $k$ in the corresponding codebook that minimizes the distance to the original value [S1].
4.  **Position Quantization:** Quantize the 32-bit float positions to 16-bit half-floats [S1].
5.  **Storage:** Store the 1-byte indices for attributes and 16-bit floats for positions [S1]. Store the codebook tables as overhead [S1]. Quantize the codebook entries themselves to 16-bit half-floats [S1].

**Formulas:**
*   **Scale Storage Cost:**
    Original cost: $3N \times 4$ bytes [S1].
    Quantized cost: $3N + 4 \times 256$ bytes [S1].
    Where $N$ is the number of Gaussians, $3N$ is the storage for indices (1 byte each), and $4 \times 256$ is the overhead for the shared codebook [S1].
*   **Total Attribute Storage Cost:**
    Original cost: $56N \times 4$ bytes [S1].
    Quantized cost: $56N + 20 \times 256 \times 4$ bytes [S1].
    The term $56N$ represents the storage for indices (1 byte each) for all quantized attributes [S1]. The term $20 \times 256 \times 4$ represents the overhead for the 20 distinct codebooks (opacity, 3 scale, quaternion parts, base color, 15 SH groups) [S1].

**Parameters:**
*   **Codebook Size:** 256 entries [S1].
*   **Index Size:** 1 byte [S1].
*   **Position Precision:** 16-bit half-float [S1].

**Pitfalls:**
*   **Position Quantization:** Reducing the accuracy of primitive positions leads to significant degradation in quality, so positions are excluded from codebook quantization [S1].
*   **Codebook Overhead:** For very small $N$, the constant overhead of the codebooks becomes significant, but for typical scenes with hundreds of thousands or millions of Gaussians, this overhead is negligible [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def quantize_to_half_float(value):
    """Convert a 32-bit float to a 16-bit half-float."""
    return struct.pack('e', value)

def find_nearest_centroid(point, centroids):
    """Find the index of the closest centroid to a point."""
    point = point if isinstance(point, (list, tuple)) else [point]
    min_dist = float('inf')
    nearest_idx = 0
    for i, centroid in enumerate(centroids):
        centroid = centroid if isinstance(centroid, (list, tuple)) else [centroid]
        dist = sum((p - c) ** 2 for p, c in zip(point, centroid))
        if dist < min_dist:
            min_dist = dist
            nearest_idx = i
    return nearest_idx

def kmeans_clustering(data, k, max_iters=100):
    """Perform K-means clustering on a list of points."""
    step = max(1, len(data) // k)
    centroids = [data[i] for i in range(0, len(data), step)]
    
    for _ in range(max_iters):
        assignments = [find_nearest_centroid(point, centroids) for point in data]
        new_centroids = []
        for i in range(k):
            cluster_points = [data[j] for j in range(len(data)) if assignments[j] == i]
            if cluster_points:
                dim = len(cluster_points[0])
                new_centroids.append([sum(p[d] for p in cluster_points) / len(cluster_points) for d in range(dim)])
            else:
                new_centroids.append(centroids[i])
        centroids = new_centroids
    return centroids

def codebook_quantization(gaussians, codebook_size=256):
    """
    Compress Gaussian attributes using K-means codebooks.
    
    Args:
        gaussians: List of dictionaries with keys: 'pos' (3 floats), 'scale' (3 floats),
                   'rot' (4 floats), 'opacity' (1 float), 'base_color' (3 floats),
                   'sh_coeffs' (list of 15 vectors, each 3 floats).
        codebook_size: Number of clusters (default 256).
    
    Returns:
        compressed_data: Dictionary with positions (half-floats),
                         indices (lists of ints), and codebooks (half-floats).
    """
    N = len(gaussians)
    compressed_data = {'positions': [], 'indices': {}, 'codebooks': {}}

    # 1. Extract attributes for clustering (wrap scalars in lists for uniform handling)
    opacities = [[g['opacity']] for g in gaussians]
    scales_x = [[g['scale'][0]] for g in gaussians]
    scales_y = [[g['scale'][1]] for g in gaussians]
    scales_z = [[g['scale'][2]] for g in gaussians]
    rot_real = [[g['rot'][0]] for g in gaussians]
    rot_imag_x = [[g['rot'][1]] for g in gaussians]
    rot_imag_y = [[g['rot'][2]] for g in gaussians]
    rot_imag_z = [[g['rot'][3]] for g in gaussians]
    base_colors = [g['base_color'] for g in gaussians]
    sh_groups = [g['sh_coeffs'][i] for i in range(15)]

    # 2. Generate Codebooks using K-means
    compressed_data['codebooks']['opacity'] = kmeans_clustering(opacities, codebook_size)
    compressed_data['codebooks']['scale'] = kmeans_clustering(scales_x, codebook_size)
    compressed_data['codebooks']['rot_real'] = kmeans_clustering(rot_real, codebook_size)
    compressed_data['codebooks']['rot_imag'] = kmeans_clustering(rot_imag_x, codebook_size)
    compressed_data['codebooks']['base_color'] = kmeans_clustering(base_colors, codebook_size)
    for i in range(15):
        compressed_data['codebooks'][f'sh_group_{i}'] = kmeans_clustering(sh_groups[i], codebook_size)

    # 3. Assign Indices
    compressed_data['indices']['opacity'] = [find_nearest_centroid(v, compressed_data['codebooks']['opacity']) for v in opacities]
    compressed_data['indices']['scale_x'] = [find_nearest_centroid(v, compressed_data['codebooks']['scale']) for v in scales_x]
    compressed_data['indices']['scale_y'] = [find_nearest_centroid(v, compressed_data['codebooks']['scale']) for v in scales_y]
    compressed_data['indices']['scale_z'] = [find_nearest_centroid(v, compressed_data['codebooks']['scale']) for v in scales_z]
    compressed_data['indices']['rot_real'] = [find_nearest_centroid(v, compressed_data['codebooks']['rot_real']) for v in rot_real]
    compressed_data['indices']['rot_imag_x'] = [find_nearest_centroid(v, compressed_data['codebooks']['rot_imag']) for v in rot_imag_x]
    compressed_data['indices']['rot_imag_y'] = [find_nearest_centroid(v, compressed_data['codebooks']['rot_imag']) for v in rot_imag_y]
    compressed_data['indices']['rot_imag_z'] = [find_nearest_centroid(v, compressed_data['codebooks']['rot_imag']) for v in rot_imag_z]
    compressed_data['indices']['base_color'] = [find_nearest_centroid(v, compressed_data['codebooks']['base_color']) for v in base_colors]
    for i in range(15):
        compressed_data['indices'][f'sh_group_{i}'] = [find_nearest_centroid(v, compressed_data['codebooks'][f'sh_group_{i}']) for v in sh_groups[i]]

    # 4. Quantize Positions to Half-Float
    for g in gaussians:
        compressed_data['positions'].append(quantize_to_half_float(g['pos']))

    # 5. Quantize Codebook Entries to Half-Float
    for key in compressed_data['codebooks']:
        compressed_data['codebooks'][key] = [quantize_to_half_float(v) for v in compressed_data['codebooks'][key]]

    return compressed_data
```

## Operating characteristics
*   **Time Complexity:** The dominant cost is the one-time K-means clustering step, which runs at the end of training [S1].
*   **Memory Complexity:** Storage reduces from $O(N)$ with a large constant (4 bytes per attribute) to $O(N)$ with a small constant (1 byte per index) plus a fixed overhead for the codebooks ($20 \times 256 \times 4$ bytes) [S1].
*   **Measured Performance:** Achieves an average memory reduction of 96.3% (almost 27x) compared to the original 3DGS file size, with an average PSNR drop of 0.21 dB [S1].
*   **Strengths:** Significant reduction in storage and bandwidth requirements with minimal visual impact. Simple to implement as a post-processing step [S1].
*   **Limitations:** Requires a one-time clustering step. Not suitable for dynamic attributes that change frequently during training [S1]. Position data cannot be quantized without significant quality loss [S1].
*   **When to use:** When storage or bandwidth is a bottleneck, and the Gaussian representation is static (e.g., for rendering or visualization) [S1].
*   **When not to use:** When Gaussian parameters are still being optimized or updated frequently, as the codebooks would need to be regenerated [S1].

## Background
Codebook Quantization was introduced in the paper "Reducing the Memory Footprint of 3D Gaussian Splatting" [S1]. The method was developed to address the high memory consumption of 3D Gaussian Splatting, which scales linearly with the number of primitives [S1]. The authors observed that many primitive attributes (opacity, scale, rotation, SH coefficients) do not require high dynamic range or precision, allowing them to be clustered into a small set of representative values [S1]. This approach was integrated into the 3DGS pipeline as a post-processing step after training and pruning [S1].

## Sources
[S1] Reducing the Memory Footprint of 3D Gaussian Splatting, https://doi.org/10.1145/3651282, fetched 2026-10-26
