# Frequency-Modulated Position Encoding

Also called: FM-NeRF Encoding, Frequency-Modulated Point Cloud Rendering with Easy Editing

## Overview
Frequency-Modulated Position Encoding (FM-PE) transforms input spatial coordinates and view directions into high-dimensional representations for point-based radiance field optimization [S1]. It provides fine-grained basis function support for frequency modulation by narrowing the encoding interval compared to standard NeRF positional encoding [S1]. The method uses a geometric progression with base $\sqrt{2}$ (exponents $0, 0.5, \dots, L-1$) for the lower frequencies [S1].

## How it works
**Inputs:**
*   Input coordinate or view direction vector $\mathbf{p} \in \mathbb{R}^D$ (where $D=3$ for position or direction) [S1].
*   Number of frequency bands $L$ [S1].

**Outputs:**
*   Encoded vector $\gamma(\mathbf{p}) \in \mathbb{R}^{2 \cdot D \cdot L}$ [S1].

**Data Structures:**
The encoding is a concatenation of sine and cosine basis functions [S1]. For a scalar component $p$ of the input vector, the encoded output consists of $2L$ values [S1]. For a $D$-dimensional vector, the total output dimension is $2 \cdot D \cdot L$ [S1].

**Parameters:**
*   $L$: Number of frequency bands. Typical values are $L=10$ for spatial coordinates and $L=2$ for view directions [S1].
*   Base frequency progression: The exponents are $0, 0.5, 1.0, \dots, L-1$ [S1].

**Formulas:**
The position encoding function $\gamma(\mathbf{p})$ is defined as [S1]:

$$
\gamma(\mathbf{p}) = \left( \sin(2^0 \pi \mathbf{p}), \cos(2^0 \pi \mathbf{p}), \sin(2^{0.5} \pi \mathbf{p}), \cos(2^{0.5} \pi \mathbf{p}), \dots, \sin(2^{L-1} \pi \mathbf{p}), \cos(2^{L-1} \pi \mathbf{p}) \right)
$$

Where:
*   $\mathbf{p}$ is the input coordinate or view direction vector [S1].
*   The operations $\sin$, $\cos$, and exponentiation are applied element-wise to each component of $\mathbf{p}$ [S1].
*   The sequence of exponents for the base 2 is $0, 0.5, 1.0, \dots, L-1$ [S1].

**Pseudocode:**
The following Python-like pseudocode implements the encoding for a single vector $\mathbf{p}$ with $L$ bands. It assumes $\mathbf{p}$ is a 1D array of size $D$.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def frequency_modulated_position_encoding(p, L):
    """
    Computes the Frequency-Modulated Position Encoding for input vector p.
    
    Args:
        p: numpy array of shape (D,), input coordinates or directions.
        L: int, number of frequency bands.
        
    Returns:
        numpy array of shape (2 * D * L,), the encoded representation.
    """
    D = p.shape[0]
    encoded_components = []
    
    # Generate exponents: 0, 0.5, 1.0, ..., L-1
    exponents = np.arange(L) * 0.5
    freqs = 2 ** exponents
    
    for k in range(L):
        freq = freqs[k]
        scaled_p = freq * np.pi * p
        
        sin_vals = np.sin(scaled_p)
        cos_vals = np.cos(scaled_p)
        
        encoded_components.append(sin_vals)
        encoded_components.append(cos_vals)
        
    return np.concatenate(encoded_components)
```

**Edge Cases and Pitfalls:**
*   **Bleeding:** If the associated rasterization radius is too small, points from occluded surfaces and background can be seen through the front surface (bleeding problem) [S1].
*   **Edge Expansion:** If the rasterization radius is too large, it leads to inaccurate depth estimation and object edges expand [S1].

## Subtopics

### Neural Light Fields with Ray-Space Embedding
Encodes light fields using explicit ray-space coordinates [G]. It sets itself apart by modeling the full ray-space structure rather than just point positions [G]. Choose it when rendering dense light fields with explicit ray-space structure [G]. [Link](17616-neural-light-fields-with-ray-space-embedding.md)

### Ray-Space Embedding Network with Local Affine Transformation
Encodes light fields using ray-space coordinates enhanced with local affine transformations [G]. It sets itself apart by adapting the embedding locally to handle geometric distortions [G]. Choose it when local geometric distortions need to be modeled [G]. [Link](18128-ray-space-embedding-network-with-local-affine-transformation.md)

### Skeleton-Relative Encoding
Encodes positions relative to a predefined skeleton or bone structure [G]. It sets itself apart by tying the coordinate transformation to articulated body parts rather than absolute space [G]. Choose it for articulated or skeletal objects [G]. [Link](18148-skeleton-relative-encoding.md)

### Position Encoding
Standard NeRF positional encoding with integer powers of 2 [G]. It sets itself apart by using a fixed, non-modulated frequency grid [G]. Choose it as the baseline for frequency modulation or when standard multi-scale encoding suffices [G]. [Link](18204-position-encoding.md)

### Random Offset Annealed Fourier Encoding
Encodes positions using Fourier features with random offsets and annealing schedules [G]. It sets itself apart by introducing stochasticity and gradual frequency scaling to improve optimization dynamics [G]. Choose it when deterministic frequency grids are insufficient or for specific regularization needs [G]. [Link](18686-random-offset-annealed-fourier-encoding.md)

## Operating characteristics
**Time and Memory Complexity:**
*   The encoding computation scales linearly as $O(D \cdot L)$ per point [G].
*   Training time is reported as ~12.8 seconds per epoch on NeRF-Synthetic [S1].
*   Realistic rendering is achieved in ~10 minutes, with near-convergence in ~10 hours [S1].

**Measured Performance:**
*   Achieves higher PSNR/SSIM on NeRF-Synthetic and Tanks and Temples datasets compared to NeRF, CCNeRF, NPBG, NPBG++, and Huang et al. [S1].
*   Comparable or better results on ScanNet and DTU datasets [S1].
*   Evaluated at training resolutions of 800×800 (NeRF-Synthetic), 640×640 (Tanks and Temples), 800×800 (ScanNet), and 720×720 (DTU), with test resolutions of 800×800, 1920×1056, 1200×1600, and 960×1200 respectively [S1].

**Strengths and Limitations:**
*   **Strengths:** Provides fine-grained basis function support for frequency modulation, improving detail reconstruction in sparse point clouds [S1]. Supports easy editing via point cloud masks [S1].
*   **Limitations:** Performance is sensitive to the rasterization radius; too small causes bleeding, too large causes edge expansion [S1]. Requires careful preprocessing with 4-20 alternating denoising and completion loops [S1].

**When to Use:**
*   Use when rendering sparse point clouds with high-frequency details and when standard NeRF encoding is insufficient for capturing fine geometry [G].
*   Use when editing point clouds is required, as the method supports easy editing via masks [S1].

**When Not to Use:**
*   Avoid if the point cloud is extremely dense and uniform, where simpler encodings might suffice [G].
*   Avoid if computational resources are extremely limited, as the multi-loop denoising/completion preprocessing adds overhead [S1].

## Background
Frequency-Modulated Position Encoding was introduced in the paper "Frequency-Modulated Point Cloud Rendering with Easy Editing" [S1]. It builds on the position encoding form of NeRF [21] but modifies the frequency progression to narrow the encoding interval [S1]. The method is designed for point-based rendering, specifically addressing the sparsity of point clouds by combining frequency-modulated encoding with a rasterization strategy that expands points to disks [S1]. It has been evaluated on datasets including NeRF-Synthetic, Tanks and Temples, ScanNet, and DTU [S1].

## Sources
[S1] Frequency-Modulated Point Cloud Rendering with Easy Editing, https://doi.org/10.1109/cvpr52729.2023.00020, fetched 2026-10-29
