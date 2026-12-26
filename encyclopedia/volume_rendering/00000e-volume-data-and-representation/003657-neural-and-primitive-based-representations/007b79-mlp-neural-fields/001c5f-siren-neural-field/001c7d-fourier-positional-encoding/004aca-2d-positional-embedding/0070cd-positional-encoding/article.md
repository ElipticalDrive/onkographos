# Positional Encoding

Also called: Fourier Features, Sinusoidal Embedding, Sinusoidal Positional Encoding

## Overview
Positional Encoding is an input encoding method for spatial coordinates in neural fields, adopted from NeRF [S1]. It maps low-dimensional coordinates into a high-dimensional space using sine and cosine functions with exponentially increasing frequencies, enabling MLPs to better fit data containing high-frequency variations [S2].

## How it works
**Inputs:** Spatial coordinates $\mathbf{x} \in \mathbb{R}^D$ (typically $D=3$ for volume rendering) [G].
**Outputs:** Encoded vector $\gamma(\mathbf{x}) \in \mathbb{R}^{2DL}$ concatenated with the original coordinates $\mathbf{x}$ [S1].

**Data Structures:**
The output is a 1D vector of length $2DL + D$. For each dimension $d$ of $\mathbf{x}$ and each frequency band $l$, two values are computed [G].

**Parameters:**
- $L$: Number of frequency bands. Default value is 6 [S1].
- $\omega$: Scaling factor. Default value is 1.5 for single-category, category-agnostic ShapeNet experiments and DTU experiments [S1]. Value is 2.0 for multi-object experiments [S1].
- Base: The exponent base is fixed at 2 [S1].

**Formula:**
The positional encoding $\gamma(\mathbf{x})$ is defined as:
$$
\gamma(\mathbf{x}) = \begin{pmatrix} \sin(2^0 \omega \mathbf{x}) \\ \cos(2^0 \omega \mathbf{x}) \\ \sin(2^1 \omega \mathbf{x}) \\ \cos(2^1 \omega \mathbf{x}) \\ \vdots \\ \sin(2^{L-1} \omega \mathbf{x}) \\ \cos(2^{L-1} \omega \mathbf{x}) \end{pmatrix}
$$
where the operations are applied element-wise to each component of $\mathbf{x}$ [S1].

**Steps:**
1. Initialize an empty output vector $\mathbf{v}$ [G].
2. For each dimension $d$ from $0$ to $D-1$:
   a. For each frequency band $l$ from $0$ to $L-1$:
      i. Compute frequency $f = 2^l \cdot \omega$ [G].
      ii. Append $\sin(f \cdot \mathbf{x}_d)$ to $\mathbf{v}$ [G].
      iii. Append $\cos(f \cdot \mathbf{x}_d)$ to $\mathbf{v}$ [G].
3. Concatenate the original coordinates $\mathbf{x}$ to the end of $\mathbf{v}$ [S1].
4. Return $\mathbf{v}$ [G].

**Pitfalls:**
- Positional encoding is NOT applied to view directions in this formulation [S1].
- The scaling factor $\omega$ is set "rather arbitrarily" and varies by dataset [S1].
- Small displacements in unencoded spatial coordinates can cause severe artifacts in synthesized images, particularly in high-frequency textured areas [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, L=6, omega=1.5):
    """
    Computes the positional encoding for spatial coordinates x.
    
    Args:
        x: List or array of spatial coordinates (e.g., [x, y, z]).
        L: Number of frequency bands (default 6).
        omega: Scaling factor (default 1.5).
        
    Returns:
        Concatenated vector of original coordinates and encoded frequencies.
    """
    encoded = []
    # Iterate over each dimension of the input coordinate
    for coord in x:
        # Iterate over each frequency band
        for l in range(L):
            # Calculate frequency: 2^l * omega
            freq = (2 ** l) * omega
            # Append sine and cosine components
            encoded.append(math.sin(freq * coord))
            encoded.append(math.cos(freq * coord))
    
    # Concatenate original coordinates along the encoding
    # Note: The source specifies concatenating input coordinates along the encoding [S1]
    result = encoded + list(x)
    return result
```

## Operating characteristics
- **Time Complexity:** $O(D \cdot L)$, where $D$ is input dimension and $L$ is number of bands [G].
- **Memory Complexity:** $O(D \cdot L)$ for the output vector [G].
- **Strengths:** Enables MLPs to capture high-frequency details by lifting inputs to a space where high frequencies are linearly separable [S2].
- **Limitations:** The choice of $\omega$ is somewhat arbitrary and dataset-dependent [S1]. View directions are not encoded, which may limit directional modeling if not handled separately [S1].
- **When to use:** When training neural fields (SDF, DDF, NeRF) that require high-frequency spatial detail reconstruction [S1, S2].

## Background
Positional Encoding was adopted from NeRF [S1]. It is used as an input encoding method for SDF and DDF models in subsequent works like FIRe [S3]. The motivation stems from observations that standard MLPs struggle with high-frequency functions, where small coordinate displacements cause severe synthesis artifacts, particularly in textured areas [S2].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S3] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
