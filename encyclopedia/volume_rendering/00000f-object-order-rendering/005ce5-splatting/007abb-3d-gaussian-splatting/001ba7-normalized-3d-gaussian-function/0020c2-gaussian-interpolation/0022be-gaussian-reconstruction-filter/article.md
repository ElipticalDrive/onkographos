# Gaussian Reconstruction Filter

Also called: Gaussian fit to Blackman-Harris 3.3

## Overview
The Gaussian Reconstruction Filter is a spatial weighting function applied to jittered sub-froxel samples to improve edge quality and stability compared to a box filter, based on distance from the froxel center [S1, unofficial]. It is also used in A-buffer methods to compute data weights based on the Euclidean distance from a node to a data point [S2, unofficial].

## How it works
**Inputs:**
*   Distance $x$ from the froxel center [S1, unofficial] or Euclidean distance $d$ from the grid node [S2, unofficial].
*   Filter radius $r$, radius multiplier $m$, and standard deviation multiplier $n$ (for the A-buffer variant) [S2, unofficial].

**Outputs:**
*   Normalized weight $W(x)$ or $w$ for each sample [S1, unofficial][S2, unofficial].

**Data Structures:**
*   Not specified. The filter operates on scalar distances [G].

**Steps:**
1. Compute the distance $x$ or $d$ from the sample to the filter center [S1, unofficial][S2, unofficial].
2. Apply the appropriate formula based on the target variant [S1, unofficial][S2, unofficial].
3. Accumulate the weighted sample contribution [G].

**Formulas:**

*Variant 1: Gaussian fit to Blackman-Harris 3.3 [S1, unofficial]*
$$W(x) = e^{-2.29x^2}$$
Where $W(x)$ is the sample weight and $x$ is the distance from the center of the froxel [S1, unofficial].

*Variant 2: Gaussian Weighting Filter [S2, unofficial]*
First, calculate the variance term:
$$2\sigma^2 = 2 \left(\frac{r \cdot m}{n}\right)^2$$
Then, compute the weight:
$$w = e^{-\frac{d^2}{2\sigma^2}}$$
Where $w$ is the weight, $d$ is the Euclidean distance from the node to the data point, $r$ is the filter radius, $m$ is the radius multiplier, and $n$ is the standard deviation multiplier [S2, unofficial]. The weight is normalized to the filter radius to guarantee values between 0 and 1, preventing arithmetic overflow or underflow [S2, unofficial].

**Parameters:**
*   **Blackman-Harris variant:** The coefficient $2.29$ is fixed [S1, unofficial].
*   **Gaussian Weighting variant:** $n$ is user-specified [S2, unofficial]. $r$ and $m$ define the spatial extent and variance scaling [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Normalization:** The [S2, unofficial] variant explicitly normalizes weights to $[0, 1]$ to prevent overflow/underflow [S2, unofficial].
*   **Degenerate Input:** If $n=0$, the variance calculation is undefined; $n$ must be positive [S2, unofficial].
*   **Distance Metric:** $d$ must be strictly Euclidean [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_reconstruction_filter(distance, variant, r=1.0, m=1.0, n=1.0):
    # Sources do not provide pseudocode; implementation derived from formulas [S1, unofficial][S2, unofficial].
    if variant == "blackman_harris":
        return math.exp(-2.29 * distance**2)
    elif variant == "gaussian_weighting":
        variance_term = 2 * ((r * m) / n)**2
        weight = math.exp(-(distance**2) / variance_term)
        return max(0.0, min(1.0, weight))
```

## Subtopics

### Gaussian Weighting Filter
A filtering function for the A-buffer method that computes weights based on the squared distance error or Gaussian distribution [S2, unofficial]. It offers two formula options: a parabolic falloff $w = \left(\frac{r - d}{r}\right)^2$ or a Gaussian falloff $w = e^{-\frac{d^2}{2\sigma^2}}$ with $2\sigma^2 = 2 \left(\frac{r \cdot m}{n}\right)^2$ [S2, unofficial]. Choose this variant when explicit control over the Gaussian spread relative to a defined filter radius is required, or when implementing A-buffer density weighting [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
The Blackman-Harris fit provides better edge quality and stability under motion compared to a spatiotemporal box filter [S1, unofficial]. The Gaussian Weighting Filter avoids arithmetic overflow/underflow through normalization [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Improved edge quality over box filters [S1, unofficial]; stable under motion [S1, unofficial]; prevents overflow/underflow [S2, unofficial].
*   **Limitations:** Requires distance calculation [S1, unofficial][S2, unofficial]. The [S2, unofficial] variant requires user tuning of $n$ and $m$ [S2, unofficial].

**When to Use:**
*   Use the Blackman-Harris variant for froxel-based TAA to replace box filters [S1, unofficial].
*   Use the Gaussian Weighting variant for A-buffer methods where parabolic or Gaussian falloff is desired [S2, unofficial].

## Background
The Gaussian fit to Blackman-Harris 3.3 was introduced by Karis in the context of temporal anti-aliasing for real-time froxel-based volumetric rendering to address the poor edge quality and instability of box filters [S1, unofficial]. The Gaussian Weighting Filter was developed for sampling scattered data onto rectangular grids for volume visualization, offering an alternative to density weighting based on squared distance error [S2, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time rendering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
