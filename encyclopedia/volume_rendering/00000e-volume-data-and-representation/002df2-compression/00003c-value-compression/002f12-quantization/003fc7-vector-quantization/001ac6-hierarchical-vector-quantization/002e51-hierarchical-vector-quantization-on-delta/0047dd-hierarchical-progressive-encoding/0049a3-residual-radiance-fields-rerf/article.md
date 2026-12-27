# Residual Radiance Fields — ReRF
Also called: ReRF, Residual Radiance Fields

## Overview
ReRF is a technique for compactly modeling long-duration dynamic scenes to enable streamable free-viewpoint videos [S1]. It solves the storage and streaming challenges of dynamic neural radiance fields by representing the spatial-temporal feature space using motion and residual grids in a sequential manner [S1]. Unlike sibling methods that suffer from blurring or deformation errors over long sequences, ReRF maintains high photorealism and sharpness regardless of frame count by using a keyframe-based residual compression strategy [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of dynamic scene captures (multiview video) and a target quantization factor for storage adjustment [S1].
*   **Output:** A compressed bitstream containing motion fields, residual grids, and PCA coefficients, enabling real-time decoding and rendering [S1].

**Data Structures:**
The method organizes feature grids into Groups Of Feature grids (GOF) [S1].
*   **GOF:** A sequence of $N$ frames. The implementation uses $N=20$ [S1].
*   **I-feature grid (Keyframe):** The first grid in a GOF, coded independently of all other grids [S1].
*   **P-feature grid (Residual):** Subsequent grids in a GOF, coded as deformable compensated residual grids relative to the previous grid [S1].
*   **Feature Matrix:** Feature grids are reshaped into matrices $f_t(m, n)$ and $r_t(m, n)$, where $m$ is the number of non-empty feature voxels and $n$ is the number of feature channels [S1].
*   **PCA Approximation:** The method reshapes the residual grid into an $m \times n$ matrix and applies linear PCA to approximate its singular value decomposition, yielding components $U$, $S$, and $V$ [S1].

**Steps:**
1.  **Segmentation:** Divide the feature grid sequence into GOFs of size 20 [S1].
2.  **I-feature Grid Encoding:** For the first frame $f_1$ in a GOF, encode the full feature grid $f_t$ [S1]. This grid contains the vital information for the subsequent P-feature grids in the group [S1].
3.  **P-feature Grid Encoding (Residual Compression):** For subsequent frames $t > 1$, compute the residual grid $r_t$ relative to the previous feature grid [S1]. Reshape $r_t$ into a matrix $r_t(m, n)$ [S1]. Perform PCA on $r_t(m, n)$ to obtain $U, S, V$ [S1]. Encode the PCA components and any necessary masks for empty space [S1].
4.  **Motion Field Encoding:** Encode the voxel motion field separately [S1].
5.  **Quantization:** Scale the quantization factor to flexibly adjust storage size [S1].

**Formulas:**
The residual grid $r_t$ is compressed using a PCA approximation of the singular value decomposition [S1]:
$$ r_t(m,n) = U \cdot \text{diag}(S) \cdot V^T $$
Where $U$ and $V$ are orthogonal matrices, $S$ is a diagonal matrix of singular values, and $m$ and $n$ are the dimensions of the reshaped residual matrix [S1].

**Parameters:**
*   **GOF Size:** 20 frames [S1].
*   **Quantization Factor:** Adjustable to trade off between storage and quality [S1].

**Edge Cases and Pitfalls:**
*   **Large Motion:** While ReRF handles large motions better than deformation-based methods like DeVRF, extreme motion may still impact residual compactness [S1].
*   **Training Time:** Training is slow (~10 mins per frame) compared to storage efficiency [S1].
*   **Rendering Speed:** Current rendering speed (20 fps) may not be fluent for all interactive applications [S1].
*   **Capture Requirements:** Requires expensive and hard-to-construct multiview capture systems [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_rerf(feature_grids, gof_size=20, quantization_factor=1.0):
    """Encodes a sequence of feature grids into ReRF format."""
    bitstream = []
    for i in range(0, len(feature_grids), gof_size):
        gof = feature_grids[i : i + gof_size]
        # I-feature grid (Keyframe)
        bitstream.append(encode_feature_grid(gof[0], quantization_factor))
        # P-feature grids (Residuals)
        for j in range(1, len(gof)):
            residual = [gof[j][k] - gof[j-1][k] for k in range(len(gof[j]))]
            m = len(residual)
            n = len(residual[0]) if m > 0 else 0
            r_matrix = [[residual[i * n + c] for c in range(n)] for i in range(m)]
            U, S, V = perform_pca(r_matrix)
            bitstream.append(encode_pca_components(U, S, V, quantization_factor))
        # Motion field encoding
        bitstream.append(encode_motion_field(gof, quantization_factor))
    return bitstream

def decode_rerf(bitstream, gof_size=20):
    """Decodes ReRF bitstream back to feature grids."""
    feature_grids = []
    idx = 0
    while idx < len(bitstream):
        # Decode I-feature grid
        feature_grids.append(decode_feature_grid(bitstream[idx]))
        idx += 1
        # Decode P-feature grids
        for j in range(1, gof_size):
            if idx >= len(bitstream):
                break
            U, S, V = decode_pca_components(bitstream[idx])
            m, n = len(U), len(V[0])
            # Reconstruct matrix: U * diag(S) * V^T
            r_matrix = [[sum(U[i][k] * S[k] * V[j][k] for k in range(len(S))) for j in range(n)] for i in range(m)]
            # Reshape back to grid
            residual = [r_matrix[i // n][i % n] for i in range(m * n)]
            prev = feature_grids[-1]
            feature_grids.append([prev[k] + residual[k] for k in range(len(prev))])
            idx += 1
        # Skip motion field data
        idx += 1
    return feature_grids

def encode_feature_grid(grid, q):
    # [G] Quantize and entropy encode the full feature grid
    return [round(x / q) for x in grid]

def encode_pca_components(U, S, V, q):
    # [G] Quantize and entropy encode the PCA coefficients
    return {"U": [[round(x / q) for x in row] for row in U],
            "S": [round(x / q) for x in S],
            "V": [[round(x / q) for x in row] for row in V]}

def encode_motion_field(frames, q):
    # [G] Encode voxel motion field data
    return "motion_data"

def decode_feature_grid(data):
    # [G] Entropy decode and dequantize keyframe data
    return [x * 1.0 for x in data]

def decode_pca_components(data):
    # [G] Entropy decode and dequantize PCA coefficients
    return data["U"], data["S"], data["V"]
```

## Subtopics

### Feature-level Residual Compression
A compression strategy for neural radiance fields that divides feature grid sequences into Groups Of Feature grids (GOF) to enable streaming and fast seeking [S1]. It uses I-feature grids (keyframes) coded independently and P-feature grids (residuals) coded relative to the previous grid [S1]. The GOF size determines the interval between keyframes, with a default implementation choosing a keyframe every 20 frames [S1]. This approach allows for variable bitrates by scaling the quantization factor [S1].

## Operating characteristics
*   **Storage:** Total average model size is 793KB [S1]. Storage breakdown: Origin Size 755.31 KB, Residual 31.80 KB, Motion 0.68 KB, PCA others 4.86 KB [S1]. The method achieves three orders of magnitude compression improvement compared to the original uncompressed size [S1].
*   **Training Time:** Approximately 10 minutes per frame [S1].
*   **Rendering Speed:** 20 fps [S1].
*   **Decoding/Rendering Latency:** Average time to decode one frame is 47.03ms; average time to render one frame is 44.62ms [S1]. Total processing time with parallel decoding and rendering is about 50ms [S1].
*   **Scalability:** Storage can be flexibly adjusted by scaling the quantization factor [S1].
*   **Strengths:** Maintains high photorealism and sharpness even as the number of frames increases (tested up to 4000 frames) [S1]. Outperforms dynamic methods like DeVRF, INGP-T, and TiNeuVox in long sequences with large motions [S1].
*   **Limitations:** Training time is slow compared to storage efficiency [S1]. Rendering speed (20 fps) may not be sufficient for highly fluent interaction [S1]. Requires expensive multiview capture systems [S1].

## Background
ReRF was introduced in the paper "Neural Residual Radiance Fields for Streamably Free-Viewpoint Videos" [S1]. It is designed for long-duration dynamic scenes and enables online dynamic radiance fields streaming and free-viewing [S1].

## Sources
[S1] Neural Residual Radiance Fields for Streamably Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52729.2023.00016, fetched 2026-10-26
