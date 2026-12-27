# Independent vectors in every channel
## Overview
A multiresolution compression scheme that extracts $k$-dimensional vectors independently within each channel of the wavelet decomposition hierarchy, without correlating data across different resolution levels [S1, unofficial]. It addresses the trade-off between compression ratio and reconstruction quality by treating each subband separately, yielding higher signal-to-noise ratio (SNR) at high compression ratios compared to cross-scale methods, though it suffers a significant drop in compression ratio when higher detail levels are included in reconstruction [S1, unofficial].

## How it works
**Inputs:** Multiresolution decomposition (MD) coefficients of volume data, typically generated via a separable 1D filter bank [G].
**Outputs:** Compressed bitstream containing Huffman-coded indices of quantized vectors [S1, unofficial].

**Data Structures:**
*   **MD Hierarchy:** Organized by Mallat’s convention [S1, unofficial]. The lowest resolution image (LRI) is located at the left-bottom corner, with higher levels ordered as Detail Level 3 (DL3), Detail Level 2 (DL2), and Detail Level 1 (DL1) [S1, unofficial].
*   **Codebook:** A set of $N_c$ centroids used for Vector Quantization (VQ) [S1, unofficial].

**Parameters:**
*   **Wavelet Basis:** Daubechies-6 [S1, unofficial].
*   **Decomposition Levels:** 3 levels (LRI, DL1, DL2, DL3) [S1, unofficial].
*   **Vector Dimension ($k$):** Experimental values are 4 and 16 [S1, unofficial].
*   **Number of Centroids ($N_c$):** 256 or 512 [S1, unofficial].

**Steps:**
1.  **Decomposition:** Perform a three-level wavelet decomposition using the Daubechies-6 basis [S1, unofficial].
2.  **Histogram Equalization:** Apply histogram equalization to all coefficient sets prior to quantization to improve efficiency [S1, unofficial].
3.  **Vector Extraction:** Extract $k$-dimensional vectors independently within each channel of the MD hierarchy [S1, unofficial].
4.  **Quantization:** Apply Scalar Quantization (SQ) to the LRI coefficients [S1, unofficial]. Train a VQ codebook using the LBG (k-means) algorithm with an initialization procedure [S1, unofficial]. Apply VQ to the coefficients in DL1, DL2, and DL3 using the trained codebook [S1, unofficial].
5.  **Entropy Coding:** Perform Huffman coding on the resulting quantization indices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_independent_vectors(volume, basis="Daubechies-6", levels=3, Nc=256, k_lri=4, k_detail=16):
    # Step 1: Decomposition
    md = wavelet_decompose(volume, basis, levels)
    lri, dl1, dl2, dl3 = md['LRI'], md['DL1'], md['DL2'], md['DL3']

    # Step 2: Histogram Equalization
    lri = histogram_equalize(lri)
    dl1 = histogram_equalize(dl1)
    dl2 = histogram_equalize(dl2)
    dl3 = histogram_equalize(dl3)

    # Step 3: Vector Extraction
    vecs_lri = extract_vectors(lri, k_lri)
    vecs_dl1 = extract_vectors(dl1, k_detail)
    vecs_dl2 = extract_vectors(dl2, k_detail)
    vecs_dl3 = extract_vectors(dl3, k_detail)

    # Step 4: Quantization & Codebook Training
    # Train VQ codebook on detail levels using LBG (k-means) with initialization [S1, unofficial]
    codebook = train_lbg(vecs_dl1 + vecs_dl2 + vecs_dl3, Nc)
    indices_dl1 = vector_quantize(vecs_dl1, codebook)
    indices_dl2 = vector_quantize(vecs_dl2, codebook)
    indices_dl3 = vector_quantize(vecs_dl3, codebook)
    # Apply Scalar Quantization to LRI [S1, unofficial]
    indices_lri = scalar_quantize(lri)

    # Step 5: Entropy Coding
    bitstream = huffman_encode(indices_lri)
    bitstream += huffman_encode(indices_dl1)
    bitstream += huffman_encode(indices_dl2)
    bitstream += huffman_encode(indices_dl3)
    return bitstream, codebook

def wavelet_decompose(data, basis, levels):
    # Recursive separable 1D filter bank [G]
    if levels == 0: return {'LRI': data, 'DL1': [], 'DL2': [], 'DL3': []}
    approx, detail = separable_filter_bank(data, basis)
    sub = wavelet_decompose(approx, basis, levels - 1)
    sub[f'DL{levels}'] = detail
    return sub

def separable_filter_bank(data, basis):
    # Standard separable 1D filter bank [G]
    # Sources do not specify the exact filter implementation [G]
    return data, data

def histogram_equalize(data):
    # Standard cumulative distribution function mapping [G]
    # Sources do not specify the exact equalization algorithm [G]
    return data

def extract_vectors(data, k):
    # Non-overlapping spatial windows of size k applied per channel [G]
    # Conceptual extraction for multi-dimensional data [G]
    return [data[i:i+k] for i in range(0, len(data)-k+1, k)]

def train_lbg(vectors, Nc):
    # LBG (k-means) algorithm with initialization procedure [S1, unofficial]
    # Initialization procedure from [2] not specified [G]
    centroids = [sum(v)/len(v) for v in vectors[:Nc]]
    return centroids

def vector_quantize(vectors, codebook):
    # Find nearest centroid index for each vector [G]
    indices = []
    for vector in vectors:
        best_idx = 0
        best_dist = float('inf')
        for c_idx, centroid in enumerate(codebook):
            dist = sum((a - b) ** 2 for a, b in zip(vector, centroid))
            if dist < best_dist:
                best_dist = dist
                best_idx = c_idx
        indices.append(best_idx)
    return indices

def scalar_quantize(data):
    # Linear mapping to discrete levels [G]
    # Sources do not specify the exact scalar quantization scheme [G]
    return [int(v) for v in data]

def huffman_encode(indices):
    # Standard Huffman coding from index frequencies [G]
    # Sources do not specify the exact Huffman implementation [G]
    return ''.join(f'{i:08b}' for i in indices)
```

## Subtopics

### Vectors selected across scales
A compression scheme that extracts vectors spanning multiple resolution levels to exploit correlation across scales, rather than processing levels independently [S1, unofficial]. It calculates vector dimension $k$ as $k = 1 + 3(1\times1) + 3(2\times2) + 3(4\times4)$ [S1, unofficial]. It achieves much higher compression ratios than independent vectors but with lower image quality (SNR) [S1, unofficial]. It does not support true multiresolution browsing because reconstruction requires retrieving the full vector across scales; partial retrieval is not possible [S1, unofficial].

## Operating characteristics
*   **Quality vs. Compression:** Scheme 1 yields higher quality (SNR) at high compression ratios compared to cross-scale schemes (Scheme 2) [S1, unofficial]. However, it suffers a significant drop in compression ratio when higher detail levels (DL2, DL3) are included in reconstruction [S1, unofficial].
*   **Performance Metrics:** For $N_c=256, k=16$, Scheme 1 achieves a compression ratio of 35.7:1 with an SNR of 20.55 dB and MSE of 3209.6 [S1, unofficial]. For $N_c=256, k=4$, it achieves 9.9:1 with an SNR of 27.10 dB and MSE of 710.7 [S1, unofficial]. For $N_c=512, k=16$, it achieves 30.2:1 with an SNR of 22.88 dB and MSE of 1877.9 [S1, unofficial]. For $N_c=512, k=4$, it achieves 8.5:1 with an SNR of 29.02 dB and MSE of 456.6 [S1, unofficial].
*   **Strengths:** High reconstruction quality (SNR) for a given compression ratio, particularly for the lowest resolution layer [S1, unofficial].
*   **Limitations:** Poor compression efficiency when full multiresolution detail is required, as the compression ratio drops significantly when adding DL2 and DL3 [S1, unofficial].
*   **When to use:** Applications prioritizing visual fidelity of the coarse structure over extreme compression of fine details [G].
*   **When not to use:** Applications requiring high compression ratios for full-volume data with all detail levels [G].

## Background
Originated in research on multiresolution compression schemes for medical image and volume data [S1, unofficial]. The method was analyzed alongside cross-scale and hybrid methods to evaluate the impact of vector selection procedures in multiresolution data compression [S1, unofficial]. Data used for training and testing included computed tomographies from the Visible Human project [S1, unofficial].

## Sources
[S1] DTIC ADA411461: Multiresolution Compression Schemes for Medical Image and Volume Data, https://archive.org/details/DTIC_ADA411461, fetched 2026-10-26 (unofficial)
