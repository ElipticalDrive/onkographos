# Coordinate-Time Encoding

Also called: One-Blob Encoding

## Overview
Coordinate-Time Encoding is a continuous positional encoding scheme that maps scalar coordinates (spatial or temporal) into a higher-dimensional space using a rasterized Gaussian kernel [S1, unofficial][S2]. It serves as a bounded-domain alternative to frequency-based encodings, offering higher accuracy for bounded inputs at the cost of being single-scale [S1, unofficial]. In dynamic volume rendering, it is applied to spatiotemporal coordinates $(x, y, z, \tau)$ to enhance temporal representation and handle dynamic conditions, often replacing standard positional encoding of viewing directions [S2].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar coordinate value $s \in \mathbb{R}$ (representing $x, y, z,$ or time $\tau$) [S2].
*   **Parameters:**
    *   $k$: Dimensionality of the encoded space (number of basis functions) [S2].
    *   $\xi^2$: Variance of the Gaussian kernel [S2].
*   **Output:** A vector $\mathbf{b}(s) \in \mathbb{R}^k$ [S2].

**Data Structures**
The encoding is computed per scalar component [S2]. For a 4D spatiotemporal point $\mathbf{p} = (x, y, z, \tau)$, the final input to the MLP is the concatenation of the encoded vectors for each component: $\mathbf{b}_{\text{total}} = [\mathbf{b}(x); \mathbf{b}(y); \mathbf{b}(z); \mathbf{b}(\tau)]$ [S2]. Exact memory layouts or bit-packing schemes are not given in the sources [G].

**Numbered Steps**
1. For each scalar coordinate $s$ in the input vector:
2. Initialize an empty vector $\mathbf{b} \in \mathbb{R}^k$ [G].
3. For $i$ from $1$ to $k$:
   a. Calculate the center of the $i$-th basis function: $c_i = \frac{i - 0.5}{k}$ [S2].
   b. Evaluate the Gaussian kernel with mean $s$ and variance $\xi^2$ at $c_i$: $b_i = g_{s, \xi^2}(c_i)$ [S2].
   c. Store $b_i$ in $\mathbf{b}$ [G].
4. Return $\mathbf{b}$ [G].

**Formulas**
The encoding function maps $s \in \mathbb{R}$ into a higher dimensional space $\mathbb{R}^k$ [S2]. The $i$-th component is defined as:
$$b_i = g_{s, \xi^2}\left(\frac{i - 0.5}{k}\right), \quad i = 1, 2, \dots, k \quad [S2]$$
where $g_{s, \xi^2}(x)$ is a Gaussian kernel with mean $s$ and variance $\xi^2$ [S2].

**Parameters**
*   $k$: Dimensionality of the encoded space [S2].
*   $\xi^2$: Variance of the Gaussian kernel [S2].
*   Typical values: Not given in the sources [G].

**Edge Cases and Pitfalls**
*   **Bounded Domain:** The encoding is designed for bounded domains [S1, unofficial].
*   **Single-Scale Limitation:** Unlike multi-scale frequency encodings, this method uses a fixed variance $\xi^2$ [S1, unofficial].
*   **Precision:** Standard floating-point precision applies; no special handling is noted in the sources [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def coordinate_time_encoding(s: float, k: int, xi_sq: float) -> list:
    """
    Computes the one-blob encoding for a scalar coordinate s.
    
    Args:
        s: The scalar coordinate value (x, y, z, or time).
        k: The dimensionality of the encoded space.
        xi_sq: The variance of the Gaussian kernel.
        
    Returns:
        A list of k float values representing the encoded vector.
    """
    encoded_vector = []
    # Precompute constant part of Gaussian normalization
    norm_factor = 1.0 / math.sqrt(2.0 * math.pi * xi_sq)
    
    for i in range(1, k + 1):
        # Calculate center of the i-th basis function
        center = (i - 0.5) / k
        
        # Calculate Gaussian value: g_{s, xi^2}(center)
        exponent = -((center - s) ** 2) / (2.0 * xi_sq)
        value = norm_factor * math.exp(exponent)
        
        encoded_vector.append(value)
        
    return encoded_vector

def encode_spatiotemporal_point(x: float, y: float, z: float, tau: float, k: int, xi_sq: float) -> list:
    """
    Encodes a 4D spatiotemporal point using Coordinate-Time Encoding.
    """
    b_x = coordinate_time_encoding(x, k, xi_sq)
    b_y = coordinate_time_encoding(y, k, xi_sq)
    b_z = coordinate_time_encoding(z, k, xi_sq)
    b_tau = coordinate_time_encoding(tau, k, xi_sq)
    
    # Concatenate all encoded vectors
    return b_x + b_y + b_z + b_tau
```

## Operating characteristics
*   **Accuracy:** Can achieve more accurate results than frequency encodings in bounded domains [S1, unofficial].
*   **Complexity:** Time complexity is $O(k)$ per scalar coordinate. Memory complexity is $O(k)$ per coordinate [G].
*   **Limitations:** It is single-scale, meaning it lacks the multi-resolution capabilities of frequency encodings [S1, unofficial].
*   **Use Case:** Suitable for bounded spatiotemporal data where high accuracy in a fixed range is prioritized over multi-scale frequency representation [S1, unofficial][S2].

## Background
The concept was introduced by Müller et al. [2019, 2020] as a continuous variant of one-hot encoding, achieved by rasterizing a kernel [S1, unofficial]. It is also referred to as "one-blob encoding" [S1, unofficial]. It has been applied in dynamic volume rendering contexts, such as in vivo sequence reconstruction, to concatenate with interpolated features and enhance temporal information [S2].

## Sources
[S1] Nvidia – learning representations of positions in a 3D scene [pdf], https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf, fetched 2026-10-26 (unofficial)
[S2] Efficient Deformable Tissue Reconstruction via Orthogonal Neural Plane, https://doi.org/10.1109/tmi.2024.3388559, fetched 2026-10-26
