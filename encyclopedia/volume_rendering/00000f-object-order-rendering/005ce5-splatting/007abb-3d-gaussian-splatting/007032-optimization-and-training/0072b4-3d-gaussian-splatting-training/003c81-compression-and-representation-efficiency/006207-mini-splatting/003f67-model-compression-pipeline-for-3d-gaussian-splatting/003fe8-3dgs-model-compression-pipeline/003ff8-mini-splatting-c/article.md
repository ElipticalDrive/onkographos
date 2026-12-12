# Mini-Splatting-C

Also called: Ours+PP, Post-processed Compact 3D Gaussian

## Overview
Mini-Splatting-C is a storage-compression variant of the Mini-Splatting representation designed for scenarios requiring minimal model size [S1, S2]. It addresses the problem of high storage overhead in 3D Gaussian Splatting by applying post-processing compression techniques to the attributes of a pre-trained Mini-Splatting model [S1, S2]. It sets itself apart by achieving significantly smaller file sizes (e.g., 0.04x of standard 3DGS) while maintaining competitive rendering quality, primarily through transform coding and quantization of non-position attributes [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained Mini-Splatting model consisting of 3D Gaussian parameters: centers ($\mathbf{c}$), scales ($\mathbf{s}$), rotations ($\mathbf{q}$), opacities ($\alpha$), spherical harmonic (SH) coefficients ($\mathbf{c}_{SH}$), and hash grid parameters [S1, S2].
*   **Output:** A compressed bitstream containing the encoded attributes [S1, S2].

**Data Structures and Layout:**
The method does not alter the logical structure of the Gaussian attributes but changes their storage precision and encoding [S1, S2].
1.  **Centers:** Stored as `float32` (32-bit floating point) [S1].
2.  **Other Attributes (Scales, SH, Opacity, Hash Parameters):** Processed via transform coding and quantization [S1, S2].
3.  **Encoding:** The result is compressed using standard zip compression [S1] or specific entropy coding like Huffman encoding [S2].

**Steps:**
1.  **Train Pre-trained Model:** Obtain a trained Mini-Splatting model [S1].
2.  **Store Centers:** Encode Gaussian centers as `float32` values [S1].
3.  **Transform Coding:** Apply transform coding to non-center attributes (scales, SH coefficients) [S1].
4.  **Pruning:** Prune hash grid parameters with values below 0.1 [S2].
5.  **Quantization:** Apply 8-bit min-max quantization to opacity and pruned hash grid parameters [S2].
6.  **Entropy Coding:** Apply Huffman encoding to the quantized opacity, hash parameters, and Residual Vector Quantization (R-VQ) indices [S2].
7.  **Final Compression:** Apply standard zip compression to the combined bitstream [S1].

**Formulas and Parameters:**
*   **Min-Max Quantization:** For an attribute value $x$ with min $x_{min}$ and max $x_{max}$, the quantized value $q$ is:
    $$ q = \text{clip}\left( \text{round}\left( \frac{x - x_{min}}{x_{max} - x_{min}} \times 255 \right), 0, 255 \right) $$
    [S2]
*   **Pruning Threshold:** Hash grid parameters $h$ are removed if $|h| < 0.1$ [S2].
*   **Precision:** Centers are `float32` [S1]; opacity and hash parameters are quantized to 8-bit integers [S2].
*   **Edge Cases and Pitfalls:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_minisplatting_c(centers, scales, sh_coeffs, opacities, hash_params, rvq_indices):
    # Step 1: Store centers as float32 [S1]
    centers_bytes = bytes(centers)

    # Step 2: Transform coding for scales and SH coefficients [S1]
    # Standard transform coding algorithm [6] [G]
    scales_transformed = transform_coding(scales)
    sh_transformed = transform_coding(sh_coeffs)

    # Step 3: Prune hash grid parameters below 0.1 [S2]
    hash_pruned = [h for h in hash_params if abs(h) >= 0.1]

    # Step 4: Apply 8-bit min-max quantization to opacity and pruned hash parameters [S2]
    opacities_q = min_max_quantize(opacities, bits=8)
    hash_q = min_max_quantize(hash_pruned, bits=8)

    # Step 5: Apply Huffman encoding to quantized attributes and R-VQ indices [S2]
    # Standard Huffman encoding algorithm [G]
    opacity_huffman = huffman_encode(opacities_q)
    hash_huffman = huffman_encode(hash_q)
    rvq_huffman = huffman_encode(rvq_indices)

    # Step 6: Combine and apply standard zip compression [S1]
    # Standard zip compression algorithm [G]
    combined = centers_bytes + scales_transformed + sh_transformed + opacity_huffman + hash_huffman + rvq_huffman
    compressed_data = zip_compress(combined)

    return compressed_data

def min_max_quantize(values, bits=8):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [0] * len(values)
    scale = (2**bits - 1) / (max_val - min_val)
    return [int(round((v - min_val) * scale)) for v in values]

def prune(values, threshold=0.1):
    return [v for v in values if abs(v) >= threshold]

def transform_coding(values):
    # Standard transform coding (e.g., DCT/wavelet) [6] [G]
    return bytes(values)

def huffman_encode(data):
    # Standard Huffman encoding algorithm [G]
    return bytes(data)

def zip_compress(data):
    # Standard zip compression algorithm [G]
    return bytes(data)
```

## Subtopics

### [Feed-Forward 3DGS Compression](19101-feed-forward-3dgs-compression.md)
Feed-Forward 3DGS Compression (FCGS) is a post-training compression method that reduces the storage size of 3D Gaussian Splatting (3DGS) models generated by feed-forward reconstruction networks without requiring retraining or optimization. Unlike Mini-Splatting-C which is based on the Mini-Splatting architecture, FCGS applies a learned entropy model directly to the existing Gaussian attributes, enabling zero-shot generalization to scenes where ground-truth geometry is unavailable. It sets itself apart by handling the irregular data structures of feed-forward outputs (e.g., from LGM or MVSplat) where traditional mesh-based or optimization-based codecs fail due to the lack of a consistent reference.

### MesonGS
MesonGS employs universal Gaussian pruning by evaluating the importance of Gaussians through forward propagation, considering both view-dependent and view-independent features [S3]. It transforms rotation quaternions into Euler angles to reduce storage requirements and applies region adaptive hierarchical transform (RAHT) to reduce entropy in key attributes [S3]. Block quantization is performed on attribute channels by dividing them into multiple blocks and performing quantization for each block individually, using vector quantization for compressing less important attributes [S3]. Geometry is compressed using an octree, and all elements are packed with the LZ77 codec [S3]. A finetune scheme is implemented post-training to restore quality [S3].

### Model Compression (Post-processing)
This variant refers to a post-processing compression pipeline applied to the HyRF representation to reduce model size while maintaining rendering quality, compatible with existing 3DGS compression approaches [S4]. It stores point positions as half-precision tensors, applies residual vector quantization (R-VQ) and Huffman encoding to explicit Gaussian properties, and employs Huffman encoding with 8-bit min-max quantization for the hash table [S4]. It outperforms five state-of-the-art 3DGS compression methods in both model size and rendering quality, maintaining superior visual fidelity even after aggressive compression where conventional methods sacrifice quality for storage efficiency [S4].

## Operating characteristics
*   **Storage Size:** Mini-Splatting-C (Ours+PP) achieves 2.67 MB storage on the NeRF-Synthetic dataset, which is 0.04x the size of standard 3DGS [S2]. The base Mini-Splatting model (Ours) is 5.55 MB (0.08x) [S2].
*   **Rendering Quality:** On NeRF-Synthetic, Ours+PP achieves 32.88 PSNR, a slight drop from the base Ours' 33.33 PSNR [S2].
*   **Performance:** Rendering speed is 545 FPS on the tested hardware, which is 1.52x faster than the base Ours (359 FPS) [S2].
*   **Training Time:** The post-processing step adds minimal overhead; Ours+PP training time is 8m 04s vs 6m 14s for Ours [S2].
*   **Strengths:** Extremely low storage footprint; fast rendering due to reduced data size; compatible with standard compression tools (zip, Huffman) [S1, S2].
*   **Limitations:** Slight reduction in PSNR compared to uncompressed Mini-Splatting; relies on the quality of the pre-trained Mini-Splatting model [S1, S2].
*   **When to Use:** When storage bandwidth or disk space is the primary constraint, and a slight quality trade-off is acceptable [S1].
*   **When Not to Use:** When maximum possible visual fidelity is required without any compression artifacts [S2].

## Background
Mini-Splatting-C is a storage-compression variant within the Mini-Splatting framework [S1]. It specifically targets storage compression scenarios [S1]. It builds on the Mini-Splatting representation, which itself is a variant of 3D Gaussian Splatting [S1]. The post-processing techniques follow standard compression methodologies [S1, S2]. The method demonstrates superior performance compared to other methods primarily tailored for storage compression applied to standard 3DGS [S1].

## Sources
[S1] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S2] Compact 3D Gaussian Representation for Radiance Field, https://doi.org/10.1109/cvpr52733.2024.02052, fetched 2026-10-26
[S3] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S4] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis, https://doi.org/10.52202/085713-0617, fetched 2026-10-30
