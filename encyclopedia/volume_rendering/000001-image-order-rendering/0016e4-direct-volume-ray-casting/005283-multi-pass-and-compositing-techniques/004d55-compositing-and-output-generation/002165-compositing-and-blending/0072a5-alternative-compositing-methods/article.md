# Alternative Compositing Methods
Also called: MinIP, SSD-like thresholding, Statistical Compositing

## Overview
Alternative compositing methods provide non-integral, statistical projections of volumetric data, serving as specialized visualization tools for specific anatomical or material features [S1]. Unlike standard optical compositing which simulates light transport via integration, these methods extract scalar statistics (minimum, maximum, threshold, or average) from the sample sequence along each ray [S1]. They are chosen when the goal is feature isolation (e.g., bone in MIP, air in MinIP) or binary segmentation (SSD) rather than photorealistic appearance [G].

## Shared principles
All methods in this family operate on a sequence of samples $(v_i)$ encountered along a ray, where $v_i$ is the scalar value (e.g., density, intensity) of the sample [G]. Unlike the standard model, these methods do not accumulate color and opacity using the volume rendering integral [G]. Instead, they maintain a single accumulator state $A$ initialized to a neutral value depending on the statistic, and update it iteratively for each sample [G]. The core mechanism replaces the front-to-back compositing loop with a reduction operation [G]. The specific update rule depends on the chosen statistic [S1]:

1. **Minimum Intensity Projection (MinIP):** Finds the minimum value along the ray [S1].
   $$A \leftarrow \min(A, v_i)$$
   Initialization: $A = \infty$ [G].

2. **Maximum Intensity Projection (MIP):** Finds the maximum value along the ray [S1].
   $$A \leftarrow \max(A, v_i)$$
   Initialization: $A = -\infty$ [G].

3. **Surface Shaded Display (SSD) / Thresholding:** Determines if any sample exceeds a threshold, effectively creating a binary mask [S1].
   $$A \leftarrow \max(A, \mathbb{I}(v_i > \tau))$$
   where $\mathbb{I}$ is the indicator function and $\tau$ is the threshold [G].
   Initialization: $A = 0$ [G]. The final output is often binary (0 or 1) or mapped to a specific color if $A > 0$ [G].

4. **Average Intensity Projection:** Computes the mean value along the ray [S1].
   $$A \leftarrow \frac{1}{N} \sum_{i=1}^{N} v_i$$
   where $N$ is the number of samples along the ray [G].
   Initialization: $A = 0$, with a counter $C=0$ updated as $C \leftarrow C+1$, and final result $A = A_{sum} / C$ [G].

These methods do not use transmittance $T$ or opacity $\alpha$ in the accumulation step [G]. They are computationally simpler than volume rendering as they avoid the multiplicative operations of the optical model and early ray termination based on opacity [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def statistical_compositing(samples, method, threshold=0.0):
    """
    Computes statistical compositing along a ray.
    samples: list of scalar values sorted front-to-back.
    method: str, one of 'min', 'max', 'threshold', 'average'.
    threshold: float, used for SSD-like thresholding.
    """
    if method == 'min':
        acc = float('inf')
        for v in samples:
            acc = min(acc, v)
    elif method == 'max':
        acc = float('-inf')
        for v in samples:
            acc = max(acc, v)
    elif method == 'threshold':
        acc = 0
        for v in samples:
            if v > threshold:
                acc = 1
                break
    elif method == 'average':
        acc = 0.0
        count = 0
        for v in samples:
            acc += v
            count += 1
        if count > 0:
            acc /= count
    return acc
```

## Subtopics

### MinIP
Extracts the minimum value along the ray [S1]. It is chosen when low-density structures need isolation, such as airways in contrast-enhanced scans where background tissue is denser [G]. See [MinIP](minip.md).

### MIP
Extracts the maximum value along the ray [S1]. It is chosen when high-density structures need isolation, such as bones or contrast-filled vessels [G]. See [MIP](mip.md).

### SSD-like Thresholding
Uses a threshold to determine surface presence [S1]. It is chosen when a clean, binary surface approximation without shading complexity is required for segmentation tasks [G]. See [SSD-like Thresholding](ssd-thresholding.md).

### Average Intensity Projection
Computes the mean value along the ray [S1]. It is chosen when an image similar to a conventional X-ray projection but with volumetric averaging is needed to reduce noise and provide a global density overview [G]. See [Average Intensity Projection](average-intensity-projection.md).

## Background
Originating from the flexibility of volume rendering techniques, these methods were identified as alternatives to the standard volume rendering equation for specific diagnostic and visualization tasks [S1]. They are widely used in X-ray Computed Tomography (CT) visualization to analyze three-dimensional mass data [S1]. The diversity of these statistical projections is cited as a primary advantage of volume rendering over other 3D visualization methods [S1].

## Sources
[S1] Method of Volume Rendering for Visualization Three-Dimensional Data in X-Ray Computed Tomography, https://doi.org/10.14529/ctcr160401, fetched 2026-10-26
