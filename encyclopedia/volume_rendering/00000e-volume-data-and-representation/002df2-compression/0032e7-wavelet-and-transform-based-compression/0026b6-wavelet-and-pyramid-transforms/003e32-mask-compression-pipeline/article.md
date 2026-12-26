# Mask Compression Pipeline

Also called: Learnable Mask Compression, Mask Encoding Pipeline

## Overview
The Mask Compression Pipeline is a multi-stage lossless compression method applied to binarized learnable masks to reduce storage size while preserving the sparsity pattern learned during training [S1]. It solves the problem of efficiently storing sparse binary masks in neural field representations like TensoRF and TriPlane [S1]. Unlike general volume data compression, it operates specifically on the binary mask structure, using 8-bit casting, Run-Length Encoding (RLE), and Huffman coding to achieve significant size reduction without impacting reconstruction quality [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A binarized learnable mask $M$ (or set of masks) representing the sparsity pattern of wavelet or grid coefficients [S1, S2].
*   **Output:** A compressed bitstream of the mask [S1].

**Data Structures:**
*   **Mask ($M$):** A 2D or 3D array of binary values [S1, S2]. In DaReNeRF, masks are defined per coefficient type: $M^{AB}_i \in \mathbb{R}^{m/2^l, n/2^l}$ for real/imaginary wavelet coefficients and approximation coefficients [S2].
*   **RLE Stream:** A sequence of pairs $(value, count)$ [S1].
*   **Huffman Tree:** A static or dynamic tree mapping frequent RLE values to shorter bit sequences [S1].

**Steps:**

1.  **Mask Binarization and Training Integration:**
    During training, learnable masks are applied to coefficients to induce sparsity [S2]. The masked coefficients $\tilde{W}$ are computed using a straight-through estimator to allow gradient flow:
    $$ \tilde{W} = \text{sg}(H(M) - \text{sigmoid}(M)) \odot W $$
    where $H$ is the Heaviside step function, $\text{sg}$ denotes the stop-gradient operator, and $\odot$ is element-wise multiplication [S2]. A sparsity loss $L_m = \sum M$ is added to the total loss, weighted by $\lambda_m$ [S2]. After training, the mask $M$ is binarized (thresholded) [S1, S2].

2.  **Level-wise Separation:**
    The mask is separated by Discrete Wavelet Transform (DWT) level [S1]. High-pass coefficients (LH, HL, HH) exhibit higher sparsity than low-pass coefficients (LL) [S1]. At the final DWT level, the upper-left part (LL) and the remaining precincts (LH, HL, HH) are treated separately due to differing zero counts [S1]. Each sub-band mask is compressed separately [S1].

3.  **Scanning Order:**
    A scanning order (zigzag, Morton, spiral, or no scan) is applied to the mask data before compression [S1]. The scanning order does not noticeably affect the output size [S1].

4.  **8-bit Casting:**
    The binarized mask values are packed into 8-bit groups before compression [S1]. This assumes most elements are zeros and shortens the RLE code length (e.g., 1000 zeros become $(0, 125)$ instead of three $(0, 255)$ and one $(0, 235)$) [S1].

5.  **Run-Length Encoding (RLE):**
    The linearized stream is encoded using RLE, which encodes repeating numbers as a pair of the number and its count [S1].

6.  **Huffman Encoding:**
    The RLE output stream is compressed using Huffman coding, mapping high-probability values to shorter bit sequences [S1]. Adaptive arithmetic coding was evaluated but discarded due to higher computational cost and no meaningful size improvement [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
from collections import Counter

def compress_mask_pipeline(mask, levels=None):
    """
    Compress a binarized learnable mask using level-wise separation,
    scanning, 8-bit casting, RLE, and Huffman encoding.
    Args:
        mask: 2D or 3D binary array (0s and 1s).
        levels: Optional list of DWT levels to process separately.
    Returns:
        compressed_bytes: Concatenated compressed bitstream.
    """
    if levels is not None:
        compressed_parts = []
        for level in levels:
            # Standard DWT subband extraction [G]
            sub_mask = extract_subband(mask, level)
            # For the final level, separate LL from LH/HL/HH precincts
            if level == levels[-1]:
                ll_part = sub_mask[:sub_mask.shape[0]//2, :sub_mask.shape[1]//2]
                precincts = sub_mask[sub_mask.shape[0]//2:, :]
                compressed_parts.append(compress_single_mask(ll_part))
                compressed_parts.append(compress_single_mask(precincts))
            else:
                compressed_parts.append(compress_single_mask(sub_mask))
        return b''.join(compressed_parts)
    else:
        return compress_single_mask(mask)

def compress_single_mask(mask):
    # Step 1: Scanning Order (Linearization)
    linear_stream = flatten_array(mask)
    # Step 2: 8-bit Casting
    packed = pack_bits_to_bytes(linear_stream)
    # Step 3: Run-Length Encoding
    rle_stream = run_length_encode(packed)
    # Step 4: Huffman Encoding
    huffman_tree = build_huffman_tree(rle_stream)
    compressed_bits = encode_with_huffman(rle_stream, huffman_tree)
    return compressed_bits

def extract_subband(mask, level):
    # Standard DWT subband extraction [G]
    return mask

def flatten_array(arr):
    # Apply scanning order (zigzag, Morton, spiral, or row-major) [G]
    return list(arr.flatten())

def pack_bits_to_bytes(bit_stream):
    # Pad to multiple of 8 bits
    flat = list(bit_stream)
    pad_len = (8 - len(flat) % 8) % 8
    flat.extend([0] * pad_len)
    # Pack 8 bits into one byte
    return [sum(b << (7 - i) for i, b in enumerate(flat[i:i+8])) for i in range(0, len(flat), 8)]

def run_length_encode(stream):
    if not stream:
        return []
    rle = []
    current_val, count = stream[0], 1
    for val in stream[1:]:
        if val == current_val:
            count += 1
        else:
            rle.append((current_val, count))
            current_val, count = val, 1
    rle.append((current_val, count))
    return rle

def build_huffman_tree(rle_stream):
    # Standard Huffman tree construction from frequencies [G]
    freq = Counter(rle_stream)
    heap = [[weight, [symbol, ""]] for symbol, weight in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = '0' + pair[1]
        for pair in hi[1:]:
            pair[1] = '1' + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    codes = {}
    for symbol, code in heapq.heappop(heap)[1:]:
        codes[symbol] = code
    return codes

def encode_with_huffman(rle_stream, huffman_tree):
    bits = ""
    for val in rle_stream:
        bits += huffman_tree.get(val, "0")
    # Convert bit string to bytes
    pad = (8 - len(bits) % 8) % 8
    bits += "0" * pad
    return bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))
```

**Parameters:**
*   $\lambda_m$: Mask regularization/learning parameter controlling sparsity [S1]. Tested values: $1e-10$, $5e-11$, $2.5e-11$ [S1]. Lower values yield higher sparsity and smaller compressed sizes [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The mask must be binarized before compression [S1, S2]. Floating-point mask values from training must be thresholded [S1, S2].
*   **Boundaries:** 8-bit casting requires handling mask dimensions that are not multiples of 8 (padding with zeros) [S1].
*   **Sparsity Dependency:** Compression ratio heavily depends on the sparsity of the mask, which in turn depends on $\lambda_m$ and the DWT level [S1]. High-pass coefficients are more sparse than low-pass [S1].

## Subtopics

### Sparse Representation and Model Compression
A variant used in DaReNeRF where learned masks are applied to direction-aware wavelet coefficients (six real, six imaginary) and approximation coefficients [S2]. It uses the same RLE and Huffman pipeline but integrates mask learning via a straight-through estimator and sparsity loss during training [S2]. It is chosen when direction-aware representation is needed for dynamic scenes [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Compression Time:** Low [G]. RLE and Huffman are linear time complexity $O(N)$ where $N$ is the number of mask elements [G]. 8-bit casting is also linear [G].
*   **Memory:** The compressed mask size is significantly reduced [S1]. On the NeRF synthetic dataset, the pipeline reduces mask size to an average of 0.28 MB, which is 7.39x smaller than the original mask [S1].

**Measured Performance:**
*   **RLE:** Reduces mask size by a factor of 1.75 on average [S1].
*   **Huffman:** Raises compression ratio to 4.62 [S1].
*   **8-bit Casting:** Increases ratio to 6.24 [S1].
*   **Level-wise Encoding:** Results in an average size of 0.28 MB (7.39x smaller than original) [S1].
*   **Scanning Order:** No noticeable effect on output size (e.g., 0.83 MB for no scan, zigzag, spiral vs 0.85 MB for Morton) [S1].

**Strengths and Limitations:**
*   **Strengths:** Simple, fast, and effective for highly sparse binary masks [S1]. No significant quality loss (PSNR preserved) [S1].
*   **Limitations:** Only applicable to binary masks [S1]. Does not compress the actual coefficient values, only the sparsity pattern [S1].

**When to Use:**
*   Use when storing sparse binary masks for neural fields (TensoRF, TriPlane, DaReNeRF) [S1, S2].
*   Do not use for compressing the actual wavelet coefficients or volume data values [S1].

## Background
The Mask Compression Pipeline was introduced in "Masked Wavelet Representation for Compact Neural Radiance Fields" (CVPR 2023) [S1]. It was developed to address the large storage requirements of neural field representations by compressing the learned sparsity masks [S1]. The method was later adapted in "DaReNeRF: Direction-aware Representation for Dynamic Scenes" (CVPR 2024) for dynamic scenes [S2].

## Sources
[S1] Masked Wavelet Representation for Compact Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.01981, fetched 2026-10-26
[S2] DaReNeRF: Direction-aware Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52733.2024.00481, fetched 2026-10-27
