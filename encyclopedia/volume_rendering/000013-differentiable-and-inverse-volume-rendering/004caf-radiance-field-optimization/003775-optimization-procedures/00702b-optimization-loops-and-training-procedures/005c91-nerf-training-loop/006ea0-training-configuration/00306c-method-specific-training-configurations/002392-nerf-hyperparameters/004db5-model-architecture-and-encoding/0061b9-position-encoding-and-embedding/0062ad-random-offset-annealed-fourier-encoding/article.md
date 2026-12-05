# Random Offset Annealed Fourier Encoding

Also called: ROAFE

## Overview
Random Offset Annealed Fourier Encoding (ROAFE) is a positional encoding scheme that maps 3D coordinates to a higher-dimensional vector using Fourier basis functions modified by random Gaussian offsets and an annealing schedule [S1]. It solves the optimization landscape issues of standard NeRF encoding, specifically axis-alignment and striping artifacts, by breaking the alignment of frequency bands and gradually introducing high-frequency information [S1]. It is distinguished from standard NeRF encoding by the addition of random offsets $R_k$ and the annealing weight $w_k(\alpha)$, and from BARF/Nerfies by the explicit inclusion of these random offsets to rotate frequency bands [S1].

## How it works
**Inputs and Outputs:**
*   Input: A 3D coordinate vector $\mathbf{x} \in \mathbb{R}^3$.
*   Output: An encoded vector $\gamma(\mathbf{x}) \in \mathbb{R}^{3+6(L-1)}$ [S1].

**Data Structures:**
*   $L$: Number of frequency bands. Default value is 10 [S1].
*   $R \in \mathbb{R}^{L \times 3}$: Random Gaussian offsets matrix, sampled from $\mathcal{N}(0, 0.1)$ [S1].
*   $\alpha \in [0, L]$: Annealing parameter, annealed over 50,000 steps [S1].

**Formulas:**
The encoding function is defined as [S1]:
$$ \gamma(\mathbf{x}) = (\mathbf{x}, \Gamma_1, \dots, \Gamma_{L-1}) $$
where each frequency component $\Gamma_k(\mathbf{x}; \alpha)$ for $k \in \{1, \dots, L-1\}$ is [S1]:
$$ \Gamma_k(\mathbf{x}; \alpha) = w_k(\alpha) \left[ \sin(2^k \mathbf{x} + 2^k \mathbf{R}_k), \cos(2^k \mathbf{x} + 2^k \mathbf{R}_k) \right] $$
The annealing weight $w_k(\alpha)$ is a truncated Hann window [S1]:
$$ w_k(\alpha) = \frac{1 - \cos(\pi \cdot \text{clamp}(\alpha - k, 0, 1))}{2} $$
where $\text{clamp}(v, a, b)$ restricts $v$ to the interval $[a, b]$ [S1].

**Parameters:**
*   $L=10$: Number of frequency bands [S1].
*   $\mathbf{R} \sim \mathcal{N}(0, 0.1)$: Random offsets [S1].
*   Annealing duration: 50,000 steps [S1].
*   Direction encoding: 4 non-annealed and non-offset Fourier frequencies are used for direction vectors [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def random_offset_annealed_fourier_encoding(x, L=10, alpha=0.0, R=None):
    """
    Computes the Random Offset Annealed Fourier Encoding for a 3D coordinate.
    
    Args:
        x: numpy array of shape (3,), the 3D coordinate.
        L: int, number of frequency bands (default 10).
        alpha: float, annealing parameter in [0, L].
        R: numpy array of shape (L, 3), random offsets. If None, sampled from N(0, 0.1).
        
    Returns:
        numpy array of shape (3 + 6*(L-1),), the encoded vector.
    """
    if R is None:
        R = np.random.normal(0, 0.1, size=(L, 3))
    
    encoded_components = [x]
    
    for k in range(1, L):
        clamp_val = alpha - k
        if clamp_val < 0:
            clamp_val = 0
        elif clamp_val > 1:
            clamp_val = 1
            
        w_k = (1 - np.cos(np.pi * clamp_val)) / 2
        freq_scale = 2 ** k
        offset_term = freq_scale * R[k - 1]
        arg = freq_scale * x + offset_term
        
        encoded_components.append(w_k * np.sin(arg))
        encoded_components.append(w_k * np.cos(arg))
        
    return np.concatenate(encoded_components)
```

**Edge Cases and Pitfalls:**
*   Precision: The use of `clamp` ensures the weight is well-defined at boundaries [S1].
*   Boundary: The annealing parameter $\alpha$ is clamped relative to $k$ to ensure $w_k \in [0, 1]$ [S1].
*   Degenerate input: If $\alpha$ is small, high-frequency bands are suppressed, which is intended for early training [S1].

## Subtopics

### Frequency-Modulated Position Encoding
Uses frequency modulation to handle different scales. Choose when specific frequency control is needed beyond simple annealing. [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md)

### Neural Light Fields with Ray-Space Embedding
Embeds ray-space coordinates directly. Choose for light field rendering tasks. [Neural Light Fields with Ray-Space Embedding](17616-neural-light-fields-with-ray-space-embedding.md)

### Ray-Space Embedding Network with Local Affine Transformation
Uses local affine transformations for ray-space embedding. Choose for adaptive ray-space encoding. [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md)

### Skeleton-Relative Encoding
Encodes positions relative to a skeleton. Choose for articulated or skeletal structures. [Skeleton-Relative Encoding](18148-skeleton-relative-encoding.md)

### Position Encoding
The base Fourier encoding without offsets or annealing. Choose for standard NeRF baselines. [Position Encoding](18204-position-encoding.md)

## Operating characteristics
*   **Time Complexity**: Linear in the number of frequency bands $L$ and the dimension of the input (3) [S1].
*   **Memory Complexity**: $O(L)$ to store the random offsets $R$ and the current annealing state $\alpha$ [S1].
*   **Measured Performance**: Used in SAMURAI with $L=10$ and annealed over 50,000 steps [S1].
*   **Strengths**: Reduces striping artifacts by breaking axis-alignment; improves optimization landscape by annealing high frequencies [S1].
*   **Limitations**: Requires sampling and storing random offsets; annealing schedule must be tuned (e.g., 50,000 steps) [S1].
*   **When to use**: When standard NeRF encoding suffers from axis-aligned artifacts or optimization instability [S1].
*   **When not to use**: When computational resources are extremely limited and $L$ must be very small, or when direction encoding requires a different strategy (e.g., 4 non-annealed frequencies) [S1].

## Background
Random Offset Annealed Fourier Encoding was introduced in the SAMURAI paper (2022) by [S1]. It builds upon the Fourier encoding from NeRF [7], the annealing technique from BARF [5] and Nerfies [8], and the benefits of random frequencies demonstrated by Tancik et al. [11] [S1]. It was developed to address the axis-alignment issue in Fourier encoding while combining it with the sliding cosine window annealing [S1].

## Sources
[S1] SAMURAI: Shape and Material from Unconstrained Real-World Arbitrary Image Collections, https://doi.org/10.52202/068431-1914, fetched 2026-10-29
