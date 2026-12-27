# Block-based intra-band prediction

Also called: Intra-band prediction, Slice-based prediction

## Overview
Block-based intra-band prediction is a lossless compression technique applied to wavelet coefficients to exploit remaining anatomical symmetry correlations that persist after multi-level decomposition [S1]. It sets itself apart from standard wavelet compression by introducing a spatial search for geometrically transformed copies of previously encoded blocks within the same sub-band, rather than relying solely on temporal or inter-band dependencies [S1]. While effective for CT images with strong edges, it is not a generic tool and fails to provide benefits for MRI or Ultrasound data [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of wavelet coefficients for a specific sub-band, processed in raster-scan order [S1].
*   **Output:** A bitstream containing the prediction parameters (index of candidate block, transformation type) and the encoded data (either the prediction residual or the original block), depending on which yields lower rate [S1].

**Data Structures**
*   **Prediction Blocks:** Squared blocks of coefficients with sizes $16\times16$, $8\times8$, or $4\times4$ [S1].
*   **Candidate Set $C$:** A set of previously encoded blocks $\{b_0, b_1, ..., b_{i-1}\}$ in raster-scan order [S1].
*   **Transform Operator $T_k$:** An operator applying one of 8 geometric permutations (combinations of 90° rotations and mirroring) to a block $b$, where $k \in [0, 7]$ [S1].

**Algorithm Steps**
1.  **Initialization:** For the current block $b_i$ in the sub-band, initialize the candidate set $C$ with previously encoded blocks [S1].
2.  **Search:** Find the best prediction candidate $b_p \in C$ and transformation $T_t$ that minimizes the $L_1$ norm between the transformed candidate and the current block [S1]:
    $$ L_1(T_t(b_p) - b_i) = \min_{k, b \in C} (L_1(T_k(b) - b_i)) $$
3.  **Encoding Comparison:** Encode both the prediction residual $T_t(b_p) - b_i$ and the original block $b_i$ losslessly with EBCOT, then compare the resulting bit-rates [S1].
4.  **Decision:** Apply prediction only if the resulting energy of the predicted block is lower than that of the original block, which corresponds to the lower bit-rate outcome [S1].
5.  **Parameter Encoding:** If prediction is used, encode the prediction parameters $(b, t)$ (identifying the candidate block index and transformation type) into the bitstream using Exponential Golomb codes ($k=0$) and arithmetic coding [S1].
6.  **Data Encoding:** Encode the chosen data (residual or original block) using EBCOT [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def block_based_intra_band_prediction(sub_band_coefficients, block_size=16):
    """
    Applies block-based intra-band prediction to a sub-band of wavelet coefficients.
    sub_band_coefficients: 2D array of coefficients.
    block_size: int, must be 16, 8, or 4.
    Returns: list of encoded tuples (type, data, params)
    """
    flat_coeffs = [val for row in sub_band_coefficients for val in row]
    num_blocks = len(flat_coeffs) // (block_size * block_size)
    candidate_blocks = []
    encoded_output = []
    
    for i in range(num_blocks):
        current_block = get_block(flat_coeffs, i, block_size)
        
        best_candidate_idx = -1
        best_transform_k = -1
        best_l1_norm = float('inf')
        
        for j, prev_block in enumerate(candidate_blocks):
            for k in range(8):
                transformed_block = apply_geometric_transform(prev_block, k)
                l1 = compute_l1_norm(transformed_block, current_block)
                
                if l1 < best_l1_norm:
                    best_l1_norm = l1
                    best_candidate_idx = j
                    best_transform_k = k
        
        best_candidate_block = candidate_blocks[best_candidate_idx]
        best_transformed_block = apply_geometric_transform(best_candidate_block, best_transform_k)
        
        residual = [a - b for a, b in zip(best_transformed_block, current_block)]
        
        # EBCOT rate estimation is implementation-specific; sources do not specify the proxy function [G].
        rate_residual = len(residual)
        rate_original = len(current_block)
        
        if rate_residual < rate_original:
            encoded_output.append(('prediction', residual, (best_candidate_idx, best_transform_k)))
        else:
            encoded_output.append(('original', current_block, (None, None)))
        
        candidate_blocks.append(current_block)
        
    return encoded_output

def get_block(flat_array, block_idx, size):
    start = block_idx * size * size
    return [flat_array[start + r * size + c] for r in range(size) for c in range(size)]

def apply_geometric_transform(block, k):
    if k == 0:
        return block
    elif k == 1:
        return rotate_90(block)
    elif k == 2:
        return rotate_180(block)
    elif k == 3:
        return rotate_270(block)
    elif k == 4:
        return mirror_horizontal(block)
    elif k == 5:
        return mirror_vertical(block)
    elif k == 6:
        return transpose(block)
    elif k == 7:
        return anti_transpose(block)

def rotate_90(block):
    return [list(row) for row in zip(*block[::-1])]

def rotate_180(block):
    return [row[::-1] for row in block[::-1]]

def rotate_270(block):
    return [list(row) for row in zip(*block)]

def mirror_horizontal(block):
    return [row[::-1] for row in block]

def mirror_vertical(block):
    return block[::-1]

def transpose(block):
    return [list(row) for row in zip(*block)]

def anti_transpose(block):
    return [list(row) for row in zip(*block[::-1])][::-1]

def compute_l1_norm(block_a, block_b):
    return sum(abs(a - b) for a, b in zip(block_a, block_b))
```

**Edge Cases and Pitfalls**
*   **Image Type Dependency:** The algorithm fails on MRI and Ultrasound (US) images, showing 0% bit-rate reduction in tested datasets [S1]. It is suitable primarily for CT images [S1].
*   **Smooth Regions:** Images with smooth regions have low energy in high-frequency sub-bands and benefit less from prediction [S1].
*   **Parameter Encoding Overhead:** The efficiency depends on the encoding of parameters $(b, t)$ [S1]. Poorly tuned parameter encoding can negate gains [S1].
*   **Sub-band Size:** Larger sub-bands contain more prediction blocks, meaning more prediction block candidates are available than with smaller sub-bands [S1].

## Operating characteristics
*   **Time Complexity:** High, as the encoder must search through all previously encoded blocks in $C$ and apply 8 transformations for each candidate [S1].
*   **Memory Complexity:** Requires storing all previously encoded blocks in the candidate set $C$ for the current sub-band [S1].
*   **Performance:** On CT images, it achieves bit-rate reductions of 0.18% to 4.43% (average 0.61% for 2D J2K, 0.87% for 3D JP3D) [S1].
*   **Strengths:** Effective for medical images with strong anatomical symmetries and high-frequency edge content [S1].
*   **Limitations:** Not generic; ineffective for MRI/US; high computational cost during encoding; parameter encoding overhead [S1].

## Background
The method was investigated in the context of volumetric medical image compression, specifically extending JPEG 2000 (JP3D) to exploit intra-band redundancies [S1]. It builds on earlier work by [42] which demonstrated up to 15% bit-rate reduction in 2D slices compared to JPEG 2000 [S1]. The study was part of the development of the JP3D+DA codec, a JPEG 2000 Part 1 and Part 10 compliant codec extended with additional coding techniques [S1].

## Sources
[S1] Wavelet based volumetric medical image compression, https://doi.org/10.1016/j.image.2014.12.007, fetched 2026-10-26
