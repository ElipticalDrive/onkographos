# Histogram Matching

Also called: Color Alignment

## Overview
Histogram Matching (also known as Color Alignment) is a statistical color transfer technique that maps the color distribution of a source image to that of a target reference image by aligning their cumulative distribution functions (CDFs) [S1]. It solves the problem of color discrepancies arising from different sensors, ensuring visual consistency across multi-view or multi-sensor data [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Source image $I_w$ (e.g., ultra-wide image) and reference image $I_m$ (e.g., main image) [S1]. Both are typically RGB images with discrete intensity levels [S1].
*   **Output:** Transformed source image with color statistics aligned to $I_m$ [S1].

**Data Structures:**
*   **Histogram:** A frequency array $h$ where $h(v_i) = n_i / N$ is the normalized frequency of color $v_i$, with $n_i$ being the count of pixels with that color and $N$ the total number of pixels [S1].
*   **CDF:** A cumulative array $S$ where $S(v_i) = \sum_{j=0}^{i} h(v_j)$ represents the cumulative distribution function [S1].

**Steps:**
1.  **Compute Histograms:** For each color channel, calculate the normalized histogram $h$ for the source and reference images [S1].
2.  **Compute CDFs:** Calculate the cumulative distribution function $S_w$ for the source image and $S_m$ for the reference image [S1].
3.  **Build Mapping Table:** For each intensity level $i \in [0, 255]$, find the corresponding level $k$ in the reference image such that $S_w(v_i) = S_m(v_k)$ [S1]. If an exact match does not exist, $k$ is chosen as the index minimizing $|S_w(v_i) - S_m(v_k)|$ [G].
4.  **Apply Transformation:** Replace each pixel value $v_i$ in the source image with the mapped value $v_k$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def histogram_matching(source_img, reference_img):
    """
    Aligns the color distribution of source_img to reference_img
    using cumulative distribution function matching.
    """
    # Assume images are 2D lists of shape (H, W, C) with integer values 0-255
    H = len(source_img)
    W = len(source_img[0])
    C = len(source_img[0][0])
    source_out = [[0] * W for _ in range(H)]
    
    for c in range(C):
        # 1. Compute histograms
        src_hist = [0] * 256
        ref_hist = [0] * 256
        for r in range(H):
            for col in range(W):
                src_hist[source_img[r][col][c]] += 1
                ref_hist[reference_img[r][col][c]] += 1
        
        N = H * W
        src_prob = [h / N for h in src_hist]
        ref_prob = [h / N for h in ref_hist]
        
        # 2. Compute CDFs
        src_cdf = [0] * 256
        ref_cdf = [0] * 256
        src_cdf[0] = src_prob[0]
        ref_cdf[0] = ref_prob[0]
        for i in range(1, 256):
            src_cdf[i] = src_cdf[i-1] + src_prob[i]
            ref_cdf[i] = ref_cdf[i-1] + ref_prob[i]
        
        # 3. Build mapping
        mapping = [0] * 256
        for i in range(256):
            # Find k minimizing |src_cdf[i] - ref_cdf[k]|
            best_k = 0
            min_diff = abs(src_cdf[i] - ref_cdf[0])
            for k in range(1, 256):
                diff = abs(src_cdf[i] - ref_cdf[k])
                if diff < min_diff:
                    min_diff = diff
                    best_k = k
            mapping[i] = best_k
            
        # 4. Apply transformation
        for r in range(H):
            for col in range(W):
                source_out[r][col][c] = mapping[source_img[r][col][c]]
                
    return source_out
```

**Parameters and Edge Cases:**
*   **Color Space:** The method is applied per-channel in RGB [S1].
*   **Discrete Levels:** With 8-bit images, the CDF is a step function. Exact equality $S_w(v_i) = S_m(v_k)$ may not hold for all $i$, requiring nearest-neighbor selection [S1].
*   **Structural Mismatch:** The method aligns statistical distributions and does not account for spatial structure or content differences between images [S1].

## Subtopics

### Optimal Transport Color Matching
A variant that computes an optimal transport map between color histograms rather than a simple CDF match [S2, unofficial]. It is weighted by person segmentation masks to prioritize color accuracy for subjects (people) in the image, addressing issues where standard feature matching (like SIFT) selects colors from edges/high-contrast regions that may not correspond semantically across views [S2, unofficial]. It uses libraries like Python Optimal Transport (POT) to compute the mapping [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Histogram Matching is a classical image processing technique widely used in photography and computer vision for color correction and image fusion [S1]. In the context of neural rendering and multi-camera systems, it is used to align the color statistics of ultra-wide and main cameras to mitigate discrepancies caused by different sensor features before fusion or training [S1].

## Sources
[S1] Dual-Camera All-in-Focus Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3537178, fetched 2026-10-30
[S2] Slow Motion "Bullet Time" with NeRFs, https://labs.laan.com/blogs/slow-motion-bullet-time-with-nerf-neural-radiance-fields, fetched 2026-10-29 (unofficial)
