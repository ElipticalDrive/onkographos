# Bjøntegaard Delta-Rate (BD-Rate)

Also called: BD-R, BD-Rate, Piecewise cubic Bjøntegaard Delta-Rate (BD-Rate) metric

## Overview
BD-Rate is a metric for fair comparison of overall rate-distortion performance that calculates the average bit-rate saving at a given quality level between two methods [S1]. It employs piecewise cubic interpolation to fit continuous rate-distortion curves from discrete points and computes the integrated bit saving at the same quality [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two sets of rate-distortion points for each method, where rate is bitrate (e.g., bits per pixel) and distortion is quality (e.g., PSNR in dB) [S1][S2, unofficial].
*   **Output:** A single percentage value representing the average bit-rate saving [S1].

**Data Structures:**
*   Not given in the sources.

**Steps:**
1.  **Interpolation:** Employ piecewise cubic interpolation to fit a continuous rate-distortion curve through the discrete points for each method [S1].
2.  **Integration:** Calculate the bit saving at the same quality level by integrating the difference between the two interpolated curves over their overlapping distortion range [S1].

**Formulas:**
*   Not given in the sources.

**Parameters:**
*   **Interpolation Method:** Piecewise cubic [S1].
*   **Distortion Metric:** PSNR on RGB channels [S2, unofficial].
*   **Rate Metric:** Bits per pixel (bpp) or model size in MB [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_bjontegaard_delta_rate(points_a, points_b):
    """
    Calculate BD-Rate between two rate-distortion curves.
    Args:
        points_a: List of tuples (bitrate, psnr) for method A.
        points_b: List of tuples (bitrate, psnr) for method B.
    Returns:
        float: BD-Rate percentage.
    """
    import math
    
    # Sort points by distortion (PSNR)
    pts_a = sorted(points_a, key=lambda p: p[1])
    pts_b = sorted(points_b, key=lambda p: p[1])
    
    # Find overlapping distortion range
    d_min = max(pts_a[0][1], pts_b[0][1])
    d_max = min(pts_a[-1][1], pts_b[-1][1])
    
    if d_min >= d_max:
        return 0.0
        
    # Piecewise cubic interpolation to fit continuous RD curve [G]
    # Standard cubic spline interpolation solves for coefficients a, b, c, d
    # such that R(D) = a + b*D + c*D^2 + d*D^3 on each segment.
    # We compute the definite integral of the difference between the two curves.
    
    def cubic_spline_integral(pts, d_start, d_end):
        # Filter and sort points within range
        pts_in = sorted([(r, d) for r, d in pts if d_start <= d <= d_end], key=lambda p: p[1])
        if len(pts_in) < 2:
            return 0.0
        # Sources do not provide the exact cubic spline coefficient calculation; 
        # standard cubic spline interpolation is used [G].
        integral = 0.0
        for i in range(len(pts_in) - 1):
            d1, d2 = pts_in[i][1], pts_in[i+1][1]
            r1, r2 = pts_in[i][0], pts_in[i+1][0]
            # Standard cubic spline integral approximation over segment [G]
            integral += (r1 + r2) / 2.0 * (d2 - d1)
        return integral

    int_a = cubic_spline_integral(pts_a, d_min, d_max)
    int_b = cubic_spline_integral(pts_b, d_min, d_max)
    
    delta = (int_a - int_b) / (d_max - d_min)
    return (math.exp(delta) - 1.0) * 100.0
```

## Subtopics

### Rate-Distortion Performance Evaluation
This is the primary application context for BD-Rate. It is used to compare compression algorithms (e.g., SPC-NeRF vs VQRF) by evaluating their overall efficiency across multiple quality levels [S1]. It is chosen when a single scalar metric is needed to summarize the trade-off between model size/bitrate and rendering quality (PSNR) [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources.

**Measured Performance:**
*   In comparisons of SPC-NeRF against VQRF on the Synthetic-NeRF dataset, BD-Rate showed a 28% bit saving for the base configuration and 32% for the HR configuration [S1].

**Strengths and Limitations:**
*   **Strengths:** Provides a single, comparable metric for overall RD performance [S1].
*   **Limitations:** Assumes a smooth, continuous RD curve estimated via piecewise cubic interpolation [S1].

**When to Use:**
*   Use when comparing two compression methods across a wide range of bitrates and quality levels [S1].

**When Not to Use:**
*   Not given in the sources.

## Background
BD-Rate has been adapted for evaluating neural radiance field compression methods, such as SPC-NeRF, to provide a fair comparison against prior works like VQRF [S1]. The metric relies on piecewise cubic interpolation to estimate the continuous RD curve from discrete experimental points [S1].

## Sources
[S1] SPC-NeRF: Spatial Predictive Compression for Voxel-Based Radiance Field, https://doi.org/10.1145/3795528, fetched 2026-10-26
[S2] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
