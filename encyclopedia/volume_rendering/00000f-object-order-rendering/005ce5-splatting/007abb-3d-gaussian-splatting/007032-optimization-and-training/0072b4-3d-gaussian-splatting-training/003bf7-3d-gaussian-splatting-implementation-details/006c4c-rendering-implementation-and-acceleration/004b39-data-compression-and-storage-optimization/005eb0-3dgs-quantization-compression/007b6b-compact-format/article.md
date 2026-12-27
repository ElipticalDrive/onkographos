# Compact format

Also called: quantized splat format

## Overview
The compact format is a memory-efficient storage structure for 3D Gaussian Splatting scenes that reduces file size and GPU memory usage by replacing per-splat floating-point attributes with quantized values and shared codebooks [S1, unofficial]. It achieves an order-of-magnitude reduction in storage compared to standard PLY files while maintaining rendering quality, enabling faster loading and reduced memory bandwidth requirements [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A trained 3D Gaussian Splatting model with optimized positions, covariances, opacities, colors (spherical harmonics), and scales [S1, unofficial].
*   **Output:** A compact binary representation consisting of codebooks, box headers, and per-splat compact data [S1, unofficial].

**Data Structures**
The format organizes splats into boxes (octree cells) [S1, unofficial]. The core data layout is as follows:

1.  **Codebooks:**
    *   **Shape Codebook:** Stores quantized scale anisotropy and rotation. Contains 65,536 entries [S1, unofficial].
    *   **Color Codebook:** Stores quantized spherical harmonic coefficients for bands 1–3. Contains 65,536 entries [S1, unofficial].
2.  **Box Header:** A fixed-size header for each box containing metadata (e.g., centroid, bounds). Size: 16 bytes [S1, unofficial].
3.  **Per-Splat Data:** Each splat stores a compact record of 13 bytes [S1, unofficial]:
    *   **Position:** Relative to the octree cell of its box, 10 bits per axis (30 bits total) [S1, unofficial].
    *   **Opacity:** 8 bits [S1, unofficial].
    *   **DC Color:** Three coefficients, 8 bits each (24 bits total) [S1, unofficial].
    *   **Mean Log-Scale:** 8 bits [S1, unofficial].
    *   **Shape Index:** 16-bit index into the Shape Codebook [S1, unofficial].
    *   **Color Index:** 16-bit index into the Color Codebook [S1, unofficial].

**Construction Steps**
1.  **Shape Codebook Construction:** Cluster log-Euclidean features of the normalized covariance [S1, unofficial]. Isotropic splats share one shape code regardless of their rotation [S1, unofficial].
2.  **Codebook Weighting:** Weight k-means clustering by the training loss sensitivity of each splat [S1, unofficial]. Niedermayr et al. measure sensitivity with the sum of all pixel values, but this method uses the training loss directly [S1, unofficial].
3.  **Fine-Tuning:** Keep codebook assignments fixed and refine the codebook entries and the remaining per-splat values [S1, unofficial].
4.  **Quantization:** Quantize scalar values (position, opacity, DC color, mean log-scale) to 8 or 10 bits after fine-tuning [S1, unofficial].
5.  **Codebook Size:** 65,536 entries are used in experiments [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_compact_format(gaussians, training_loss_sensitivity):
    # Compute global min/max for quantization [G]
    pos_min = min(g.position for g in gaussians)
    pos_max = max(g.position for g in gaussians)
    op_min = min(g.opacity for g in gaussians)
    op_max = max(g.opacity for g in gaussians)
    dc_min = min(g.dc_color for g in gaussians)
    dc_max = max(g.dc_color for g in gaussians)
    scale_min = min(g.mean_log_scale for g in gaussians)
    scale_max = max(g.mean_log_scale for g in gaussians)

    # 1. Shape codebook construction
    shape_features = []
    for g in gaussians:
        norm_cov = [[g.covariance[i][j] / sum(g.covariance[k][k] for k in range(3)) for j in range(3)] for i in range(3)]
        feat = matrix_log_euclidean(norm_cov)  # Compute matrix logarithm via eigen decomposition [G]
        shape_features.append(feat)
    shape_codebook = weighted_kmeans(shape_features, k=65536, weights=training_loss_sensitivity)

    # 2. Color codebook construction
    color_features = [g.sh_coeffs[0:12] for g in gaussians]  # SH bands 1–3 [G]
    color_codebook = weighted_kmeans(color_features, k=65536, weights=training_loss_sensitivity)

    # 3. Assignment and fine-tuning (assignments fixed during fine-tuning)
    splat_data = []
    for g in gaussians:
        # Isotropic splats share one shape code regardless of rotation [S1, unofficial]
        if is_isotropic(g.covariance):
            shape_idx = 0
        else:
            shape_idx = min(range(len(shape_codebook)), key=lambda i: euclidean_dist(g.covariance, shape_codebook[i]))
        color_idx = min(range(len(color_codebook)), key=lambda i: euclidean_dist(g.sh_coeffs[0:12], color_codebook[i]))

        # Quantize scalar values to 8 or 10 bits [S1, unofficial]
        pos_rel = [g.position[i] - g.octree_cell_origin[i] for i in range(3)]
        pos_q = pack_bits([quantize_10bit(pos_rel[i], pos_min[i], pos_max[i]) for i in range(3)], 10)
        op_q = quantize_8bit(g.opacity, op_min, op_max)
        dc_q = pack_bits([quantize_8bit(g.dc_color[i], dc_min[i], dc_max[i]) for i in range(3)], 8)
        scale_q = quantize_8bit(g.mean_log_scale, scale_min, scale_max)

        # Pack into 13 bytes (30+8+24+8+16+16 = 102 bits, padded to 13 bytes)
        packed = pos_q + op_q + dc_q + scale_q + pack_16(shape_idx) + pack_16(color_idx)
        splat_data.append(packed)

    return shape_codebook, color_codebook, splat_data

def weighted_kmeans(features, k, weights):
    centroids = [features[i] for i in random.sample(range(len(features)), k)]
    for _ in range(100):
        assignments = [min(range(len(centroids)), key=lambda c: euclidean_dist(f, centroids[c])) for f in features]
        new_centroids = []
        for i in range(k):
            idxs = [j for j, a in enumerate(assignments) if a == i]
            if not idxs:
                new_centroids.append(centroids[i])
                continue
            w_sum = sum(weights[j] for j in idxs)
            new_centroids.append([sum(weights[j] * features[j][d] for j in idxs) / w_sum for d in range(len(features[0]))])
        if all_equal(centroids, new_centroids): break
        centroids = new_centroids
    return centroids

def quantize_10bit(value, vmin, vmax): return int(round((value - vmin) / (vmax - vmin) * 1023))
def quantize_8bit(value, vmin, vmax): return int(round((value - vmin) / (vmax - vmin) * 255))
def pack_bits(values, bits_per_value):
    out = bytearray(13)
    bit_pos = 0
    for v in values:
        for i in range(bits_per_value):
            if bit_pos < 104:
                out[bit_pos // 8] |= ((v >> i) & 1) << (bit_pos % 8)
                bit_pos += 1
    return bytes(out)
def pack_16(idx): return bytes([idx >> 8, idx & 0xFF])
def is_isotropic(cov): return all(abs(cov[i][j] - (1 if i==j else 0)) < 1e-6 for i in range(3) for j in range(3)) [G]
def euclidean_dist(a, b): return sum((a[i]-b[i])**2 for i in range(len(a)))**0.5
def all_equal(a, b): return a == b
```

**Edge Cases and Pitfalls**
*   **Isotropic Splats:** Ensure isotropic splats are mapped to a single shape code to save codebook entries, as rotation does not affect the shape code for isotropic cases [S1, unofficial].
*   **Fine-Tuning Requirement:** A fine-tuning step is required to maintain quality after quantization; skipping it degrades reconstruction error [S1, unofficial].
*   **Codebook Size:** A codebook size of 65,536 is used in experiments [S1, unofficial].

## Operating characteristics
*   **Storage Size:** The compact format with 16-byte headers results in a file size of 17.1 MB and GPU memory usage of 17.3 MB for the tested scene, compared to 248.0 MB (file) and 236.5 MB (GPU) for the standard 3DGS PLY format [S1, unofficial].
*   **Average Memory:** Including codebooks, box headers, and box centroids computed at load time, the average memory usage is 17.3 bytes per splat [S1, unofficial].
*   **Performance:** The compact format enables faster loading (e.g., 69 ms vs 293 ms for PLY) and reduced memory bandwidth during rendering [S1, unofficial]. The CUDA renderer can decode a variant of the format with larger box headers directly in the projection kernel without a separate decompression pass [S1, unofficial].
*   **Strengths:** Significant reduction in storage and memory footprint; faster loading; reduced memory bandwidth.
*   **Limitations:** Requires a fine-tuning step to maintain quality after quantization; codebook construction adds complexity to the training pipeline.

## Background
The compact format was introduced in the AbacusGS paper [S1, unofficial]. It builds on [3DGS Quantization Compression](17702-3dgs-quantization-compression.md) and addresses the large storage and memory requirements of standard 3DGS representations [S1, unofficial]. The method leverages codebook-based quantization and structured storage (boxes) to achieve high compression ratios [S1, unofficial].

## Sources
[S1] AbacusGS: Gaussian Splatting without Per-Splat Sorting, https://doi.org/10.48550/arxiv.2611.01534, fetched 2026-11-04 (unofficial)
