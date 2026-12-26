# Multi-Scale Entropy for View Quality

Also called: Multi resolution entropy, Wavelet entropy

## Overview
Multi-Scale Entropy for View Quality is a reference-free metric that quantifies the visual information content of a rendered volume image by analyzing the Shannon entropy of wavelet coefficients across multiple resolution levels [S1]. It distinguishes itself from standard histogram-based entropy by capturing spatial correlations and structural details, making it more sensitive to the quality of volume rendering viewpoints [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A rendered volume image $X$ encoded in RGB format with 8 bits per color channel [S1].
*   **Output:** A scalar value $H_W(X)$ representing the multi-scale entropy [S1].

**Data Structures**
*   The image is represented as a 2D array of pixel values [G].
*   Wavelet coefficients $w_{l,k}$ are stored for each color channel (Red, Green, Blue) and each decomposition level $l$ [S1].

**Parameters**
*   **Wavelet Transform:** Haar wavelet transform [S1].
*   **Decomposition Levels ($L$):** Four levels are typically sufficient [S1].
*   **Bit Depth:** 8 bits per color channel [S1].

**Steps**
1.  **Wavelet Decomposition:** Apply the Haar wavelet transform to the input image $X$ for each of the three RGB channels to produce a set of wavelet coefficients $w_{l,k}$ for each level $l \in \{1, \dots, L\}$ and coefficient index $k$ [S1].
2.  **Histogram Construction:** For each level $l$ and each color channel, compute the relative frequency $p(w_{l,k})$ of each coefficient value [S1].
3.  **Channel Entropy Calculation:** Calculate the entropy contribution for each coefficient using the function $h_{RGB}(w_{l,k}) = -p(w_{l,k}) \log_2 p(w_{l,k})$, where $0 \log_2 0 = 0$ [S1].
4.  **Aggregation:** Sum the entropy contributions across all coefficients $k$ at each level $l$, and then sum these level-wise totals across all levels $l=1$ to $L$ [S1].

**Formula**
The total multi-scale entropy $H_W(X)$ is defined as [S1]:

$$
H_W(X) = - \sum_{l=1}^{L} \sum_{k=0}^{N_l} h_{RGB}(w_{l,k})
$$

Where:
*   $L$ is the number of wavelet decomposition levels [S1].
*   $N_l$ is the number of wavelet coefficients at level $l$ [S1].
*   $w_{l,k}$ represents the wavelet coefficients [S1].
*   $h_{RGB}(w_{l,k})$ is the entropy term for a specific coefficient, calculated as $-p(w_{l,k}) \log_2 p(w_{l,k})$ [S1].
*   $p(w_{l,k})$ is the relative frequency of the coefficient value in the histogram for the specific RGB channel at level $l$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multi_scale_entropy(image, levels=4):
    """
    Calculate Multi-Scale Entropy for a rendered volume image.
    
    Args:
        image: 2D list of lists with shape (H, W, 3) containing uint8 values (RGB).
        levels: Integer, number of Haar wavelet decomposition levels.
        
    Returns:
        float: The multi-scale entropy value H_W(X).
    """
    total_entropy = 0.0
    H, W = len(image), len(image[0])
    for channel in range(3):
        channel_data = [[image[r][c] for c in range(W)] for r in range(H)]
        coeffs = apply_haar_transform(channel_data, levels)
        for l in range(levels):
            level_coeffs = coeffs[l]
            counts = {}
            for val in level_coeffs:
                counts[val] = counts.get(val, 0) + 1
            total_count = len(level_coeffs)
            level_entropy = 0.0
            for val, count in counts.items():
                prob = count / total_count
                if prob > 0:
                    level_entropy -= prob * math.log2(prob)
            total_entropy += level_entropy
    return total_entropy

def apply_haar_transform(image_2d, levels):
    """
    Performs iterative 2D Haar wavelet decomposition.
    Returns a list of arrays containing detail coefficients (LH, HL, HH) for each level.
    """
    coeffs = []
    current = [row[:] for row in image_2d]
    for _ in range(levels):
        h, w = len(current), len(current[0])
        if h % 2 != 0:
            current.append(current[-1][:])
        if w % 2 != 0:
            for row in current:
                row.append(row[-1])
        h, w = len(current), len(current[0])
        row_avg = [[(current[r][c] + current[r][c+1]) / 2.0 for c in range(0, w, 2)] for r in range(h)]
        row_diff = [[(current[r][c] - current[r][c+1]) / 2.0 for c in range(0, w, 2)] for r in range(h)]
        ll = [[(row_avg[r][c] + row_avg[r+1][c]) / 2.0 for c in range(w//2)] for r in range(0, h, 2)]
        lh = [[(row_avg[r][c] - row_avg[r+1][c]) / 2.0 for c in range(w//2)] for r in range(0, h, 2)]
        hl = [[(row_diff[r][c] + row_diff[r+1][c]) / 2.0 for c in range(w//2)] for r in range(0, h, 2)]
        hh = [[(row_diff[r][c] - row_diff[r+1][c]) / 2.0 for c in range(w//2)] for r in range(0, h, 2)]
        details = [val for band in [lh, hl, hh] for row in band for val in row]
        coeffs.append(details)
        current = ll
    return coeffs
```

**Edge Cases and Pitfalls**
*   **Zero Probability:** The term $0 \log_2 0$ is defined as 0 to handle coefficients with zero frequency in the histogram [S1].
*   **Precision:** The method assumes 8-bit encoding [S1].
*   **Boundary Conditions:** The Haar transform requires even image dimensions; padding is applied if necessary [G].

## Subtopics

### [Adaptive Best View Selection](17096-adaptive-best-view-selection.md)
An algorithm that uses Multi-Scale Entropy to efficiently identify the viewpoint maximizing rendered volume image quality, avoiding exhaustive brute-force search. It serves as a high-level search strategy leveraging entropy metrics, distinct from the spherical subdivision mechanics of [Adaptive Best View Search](17455-adaptive-best-view-search.md) and the feature-interval formulation of [Viewpoint Entropy for Volumes](19451-viewpoint-entropy-for-volumes.md).

### Viewpoint Entropy Evaluation Function
A metric evaluating viewpoint quality by calculating the information-theoretic entropy of the resulting 2D projective image, where higher entropy indicates more abundant visual information and better quality [S2]. It is one of two common approaches for establishing viewpoint entropy functions, the other being feature-based definitions [S2].

## Operating characteristics
*   **Time Complexity:** The method requires wavelet decomposition and histogram calculation for each color channel and level [G]. For a dense set of viewpoints, the analysis takes roughly half a minute per view, making brute-force search impractical for fast previsualization [S1].
*   **Memory Complexity:** Depends on the image size and number of decomposition levels [G]. The Haar transform can be implemented in-place or with minimal auxiliary storage [G].
*   **Strengths:** Captures structural information and pixel correlation, which standard histogram-based entropy ignores [S1]. It correlates well with human perception of illumination and detail in volume rendering [S1].
*   **Limitations:** Computationally expensive for exhaustive search [S1]. Insensitive to absolute intensity values, focusing only on distribution and structure [G].
*   **When to Use:** When evaluating the quality of specific viewpoints for volume models where structural detail is important [S1].
*   **When Not to Use:** When real-time feedback is required for every viewpoint candidate without optimization, as exhaustive analysis takes roughly half a minute per view [S1].

## Background
The concept of multi-scale entropy was introduced by Starck et al. to overcome the insensitivity of standard histogram-based entropy to pixel correlation [S1]. It was applied to volume rendering in the paper "Representative Views and Paths for Volume Models" to measure the amount of visual information in rendered images [S1]. The method is based on the Shannon entropy formula adapted for wavelet coefficients [S1].

## Sources
[S1] Representative Views and Paths for Volume Models, https://doi.org/10.1007/978-3-540-85412-8_10, fetched 2026-10-26
[S2] Viewpoint Selection Using Hybrid Simplex Search and Particle Swarm Optimization for Volume Rendering, https://doi.org/10.5815/ijigsp.2012.09.03, fetched 2026-10-26
