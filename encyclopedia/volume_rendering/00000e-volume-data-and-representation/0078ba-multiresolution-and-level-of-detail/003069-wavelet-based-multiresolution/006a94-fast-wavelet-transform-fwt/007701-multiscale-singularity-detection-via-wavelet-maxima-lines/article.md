# Multiscale Singularity Detection via Wavelet Maxima Lines

Also called: Lipschitz exponent estimation from wavelet maxima, Singularity detection using scale-space curves

## Overview
This method detects singular points in a signal and determines their local regularity (Lipschitz exponent) by analyzing the asymptotic decay of wavelet coefficients along local maxima lines across scales [S1]. It distinguishes itself from global frequency analysis by tracking the geometric evolution of wavelet transform magnitudes in scale-space to precisely localize singularities and quantify their smoothness [S1].

## How it works
**Inputs:** A discrete signal $f$; a set of scales $S = \{s_1, s_2, \dots, s_N\}$ [S1].
**Outputs:** A set of detected singularity locations and their estimated Lipschitz exponents $\alpha$ [S1].

**Data Structures:**
1. **Wavelet Coefficients:** An array $Wf(s, x)$ storing the wavelet transform magnitude at each scale $s$ and position $x$ [S1].
2. **Maxima Lines:** Sequences of coordinates $(s, x)$ linking local maxima across adjacent scales [S1].

**Steps:**

1. **Compute Wavelet Transform:** Compute the wavelet transform of the signal at multiple scales to obtain coefficients $Wf(s, x)$ [S1]. (Implementation relies on standard fast wavelet transform algorithms [G].)

2. **Identify Local Maxima:** For each scale $s$, identify local maxima of the magnitude $|Wf(s, x)|$ [S1]. A point $x$ is a local maximum if $|Wf(s, x)| \geq |Wf(s, x')|$ for all spatial neighbors $x'$ [G].

3. **Construct Maxima Lines:** Connect local maxima across scales to form scale-space curves (maxima lines) [S1]. A maximum at position $x_i$ on scale $s_i$ is connected to a maximum at position $x_{i+1}$ on the next coarser scale $s_{i+1}$ [S1]. The lines are constructed by proceeding from a finer scale to the next coarser one, pointing towards the singular points on the finest scale [S1].

4. **Estimate Lipschitz Exponent:** For each maxima line pointing to a candidate singularity $x_0$, estimate the Lipschitz exponent $\alpha$ by measuring the decay rate of the wavelet coefficients along the line [S1].
   
   The relationship between the wavelet transform magnitude and the Lipschitz regularity $\alpha$ at a singularity $x_0$ is given by:
   $$|Wf(s, x)| \leq A \cdot (s^\alpha + |x - x_0|^\alpha)$$
   where $Wf(s, x)$ is the wavelet transform at scale $s$ and position $x$, $A$ is a constant, and $\alpha$ is the Lipschitz regularity [S1].
   
   For isolated singularities, the exponent $\alpha$ is determined from the asymptotic decay along the maxima line pointing to $x_0$ using:
   $$|Wf(s, x)| \leq K \cdot s^\alpha$$
   where $K$ is a constant and $s$ is the scale [S1].
   
   The exponent $\alpha$ is estimated by measuring the asymptotic decay rate of the coefficients along the maxima line [S1]. This is typically computed by fitting a line to the log-log plot of magnitudes versus scale, where the slope corresponds to $\alpha$ [G].

**Edge Cases and Pitfalls:**
- **Proximity to Singularity:** For points $x$ within a neighborhood of the singularity $x_0$ such that $|x - x_0| \leq s$, the decay follows $O(s^\alpha)$ [S1]. For points further away, the decay is controlled by the distance to $x_0$, requiring careful selection of points along the maxima line for accurate $\alpha$ estimation [S1].
- **Noise and Spurious Maxima:** High-frequency noise generates spurious maxima lines that do not converge to singularities; a magnitude threshold or continuity constraint across scales is typically applied to filter them [G].
- **Non-Isolated Singularities:** The decay model $|Wf(s, x)| \leq K \cdot s^\alpha$ is derived for isolated singularities [S1]. Complex or clustered singular structures may produce overlapping maxima lines, requiring advanced tracking or multi-dimensional extensions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def discrete_wavelet_transform(signal, scale):
    """Compute 1D wavelet coefficients via convolution and downsampling [G]."""
    # Standard wavelet filter (e.g., Haar) for demonstration
    kernel = [1, -1]
    # Convolve
    conv = [0] * len(signal)
    for i in range(len(signal)):
        val = 0.0
        for j, k in enumerate(kernel):
            idx = i + j - len(kernel) // 2
            if 0 <= idx < len(signal):
                val += signal[idx] * k
        conv[i] = val
    # Downsample by scale factor
    coeffs = [conv[i] for i in range(0, len(conv), scale)]
    return coeffs

def multiscale_singularity_detection(signal, scales):
    # 1. Compute wavelet transform at multiple scales
    Wf = {s: discrete_wavelet_transform(signal, s) for s in scales}
    
    # 2. Identify local maxima of |Wf(s, x)| on every scale
    maxima_per_scale = {}
    for s in scales:
        maxima_per_scale[s] = []
        arr = Wf[s]
        for i in range(1, len(arr) - 1):
            if abs(arr[i]) >= abs(arr[i-1]) and abs(arr[i]) >= abs(arr[i+1]):
                maxima_per_scale[s].append(i)
    
    # 3. Construct maxima lines by connecting maxima across scales
    maxima_lines = []
    for i in range(len(scales) - 1):
        fine_s = scales[i]
        coarse_s = scales[i + 1]
        fine_maxima = maxima_per_scale.get(fine_s, [])
        coarse_maxima = maxima_per_scale.get(coarse_s, [])
        for x_fine in fine_maxima:
            if not coarse_maxima:
                continue
            # Connect to nearest maximum on coarser scale [G]
            x_coarse = min(coarse_maxima, key=lambda x: abs(x - x_fine))
            maxima_lines.append([(fine_s, x_fine), (coarse_s, x_coarse)])
            
    # 4. Estimate Lipschitz exponent alpha along each maxima line
    alphas = []
    for line in maxima_lines:
        if len(line) < 2:
            continue
        scales_line = [s for s, x in line]
        magnitudes = [abs(Wf[s][x]) for s, x in line]
        
        # Measure asymptotic decay rate
        # For isolated singularities: |Wf(s, x)| <= K * s^alpha
        log_s = [math.log(s) for s in scales_line]
        log_mag = [math.log(m) for m in magnitudes]
        
        # Linear regression slope gives alpha
        n = len(log_s)
        sum_x = sum(log_s)
        sum_y = sum(log_mag)
        sum_xy = sum(x * y for x, y in zip(log_s, log_mag))
        sum_x2 = sum(x * x for x in log_s)
        denominator = n * sum_x2 - sum_x * sum_x
        if denominator == 0:
            alphas.append(0.0)
        else:
            slope = (n * sum_xy - sum_x * sum_y) / denominator
            alphas.append(slope)
            
    return alphas
```

## Subtopics

### [Time-Feature Extraction](23631-time-feature-extraction.md)
Time-Feature Extraction is a method for analyzing time-resolved volume data by identifying regions with strong temporal variation through the measurement of local Lipschitz regularity. It distinguishes itself from standard temporal compression by operating on the multiresolution wavelet coefficients of individual volumes, treating the time-evolution of specific spatial-frequency components as 1D signals to detect singularities. This allows for adaptive reconstruction where high-variation regions are preserved with high accuracy while static regions are compressed more aggressively.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides precise localization of singularities and quantifies local regularity [S1].
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The method is based on the work of Mallat and Hwang, who established that the local maxima lines of the wavelet transform can detect singularities and estimate Lipschitz exponents [S1]. Jaffarth proved a general theorem stating that singularities can be detected from multiscale representations [S1]. The method was proposed for integration into multiresolution approaches for the visualization of time-resolved volume data [S1].

## Sources
[S1] Compression domain rendering of time-resolved volume data, https://ieeexplore.ieee.org/document/480809/, fetched 2026-10-29
