# Random Offset Annealed Fourier Encoding

Also called: ROAFE

## Overview
Random Offset Annealed Fourier Encoding (ROAFE) is a positional encoding scheme that maps 3D coordinates to a higher-dimensional vector using Fourier basis functions modified by random Gaussian offsets and an annealing schedule [S1]. It solves the optimization landscape issues of standard NeRF encoding, specifically axis-alignment artifacts and striping, by breaking symmetry in the frequency bands [S1]. It is distinguished from standard annealed encodings like BARF by the addition of random offsets to the frequency phases, which prevents all frequencies from remaining axis-aligned during training [S1].

## How it works
**Inputs and Outputs:**
- Input: A 3D coordinate vector $x \in \mathbb{R}^3$ [S1].
- Output: An encoded vector $\gamma(x)$ constructed from the original coordinate and $L-1$ frequency bands [S1].

**Data Structures:**
- $R$: A matrix of random Gaussian offsets with shape $L \times 3$ [S1].
- $L$: Integer, number of frequency bands [S1].
- $\alpha$: Scalar annealing parameter, ranging from $0$ to $L$ [S1].
- $k$: Integer index for the frequency band, $k \in \{1, \dots, L-1\}$ [S1].

**Formulas:**
The encoding function is defined as [S1]:
$$ \gamma(x) = (x, \Gamma_1(x; \alpha), \dots, \Gamma_{L-1}(x; \alpha)) $$
where each frequency component $\Gamma_k(x; \alpha)$ is given by [S1]:
$$ \Gamma_k(x; \alpha) = w_k(\alpha) \left[ \sin(2^k x + 2^k R_k), \cos(2^k x + 2^k R_k) \right] $$
The annealing weight $w_k(\alpha)$ acts as a truncated Hann window [S1]:
$$ w_k(\alpha) = \frac{1 - \cos(\pi \cdot \text{clamp}(\alpha - k, 0, 1))}{2} $$
where $\text{clamp}(v, a, b)$ restricts $v$ to the interval $[a, b]$ [S1].

**Parameters:**
- $L$: Number of frequency bands. Default: 10 [S1].
- $R$: Random offsets sampled from $\mathcal{N}(0, 0.1)$ [S1].
- $\alpha$: Annealing parameter. Typically annealed over 50,000 training steps [S1].
- Direction encoding: Uses 4 non-annealed and non-offset Fourier frequencies for the view direction input [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def random_offset_annealed_fourier_encoding(x, L, alpha, R):
    """
    Computes the Random Offset Annealed Fourier Encoding for a 3D coordinate.
    
    Args:
        x: numpy array of shape (3,), the 3D coordinate.
        L: int, number of frequency bands.
        alpha: float, current annealing parameter (0 <= alpha <= L).
        R: numpy array of shape (L, 3), pre-sampled random offsets from N(0, 0.1).
        
    Returns:
        numpy array of shape (3 + 6*(L-1),), the encoded vector.
    """
    # Initialize output list with the original coordinate
    encoded_components = [x]
    
    # Iterate through frequency bands k=1 to L-1
    for k in range(1, L):
        # Calculate the annealing weight w_k(alpha)
        clamp_val = max(0.0, min(1.0, alpha - k))
        w_k = (1.0 - math.cos(math.pi * clamp_val)) / 2.0
        
        # Get the random offset for this frequency band
        R_k = R[k]
        
        # Calculate the phase shift: 2^k * R_k
        phase_shift = (2 ** k) * R_k
        
        # Calculate the base frequency term: 2^k * x
        freq_term = (2 ** k) * x
        
        # Calculate the argument for sin/cos: 2^k * x + 2^k * R_k
        arg = freq_term + phase_shift
        
        # Compute sin and cos components
        sin_components = np.sin(arg)
        cos_components = np.cos(arg)
        
        # Apply the annealing weight
        weighted_sin = w_k * sin_components
        weighted_cos = w_k * cos_components
        
        # Concatenate sin and cos parts for this band
        band_output = np.concatenate([weighted_sin, weighted_cos])
        
        # Add to the list of components
        encoded_components.append(band_output)
        
    # Concatenate all components to form the final encoding vector
    return np.concatenate(encoded_components)
```

**Edge Cases and Pitfalls:**
- When $\alpha < k$, the clamp function returns 0, making $w_k(\alpha) = 0$, which effectively disables higher frequencies early in training [S1].
- When $\alpha > k+1$, the clamp function returns 1, making $w_k(\alpha) = 1$, so the frequency band is fully active [S1].
- The random offsets $R$ are fixed at initialization and do not change during training [G].
- The source notation $\sin(2^k x)$ is used in the formula derivation, though earlier garbled text suggested $\sin(2k x)$; the consistent formula (Eq. 5) uses $2^k$ [S1].

## Subtopics

### [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md)
Uses frequency modulation rather than random offsets to break axis alignment [G]. Choose when computational efficiency of fixed frequencies is preferred over the optimization benefits of random rotation [G].

### [Neural Light Fields with Ray-Space Embedding](17616-neural-light-fields-with-ray-space-embedding.md)
Embeds ray-space directly [G]. Choose when modeling light fields rather than volumetric radiance fields [G].

### [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md)
Uses local affine transformations for embedding [G]. Choose when local geometric variations require adaptive encoding [G].

### [Skeleton-Relative Encoding](18148-skeleton-relative-encoding.md)
Encodes coordinates relative to a skeleton [G]. Choose for articulated or skeletal structures [G].

### [Position Encoding](18204-position-encoding.md)
General category of encoding methods [G]. Use as a reference for standard Fourier encoding without annealing or offsets [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** Improves optimization landscape by reducing striping artifacts and breaking axis-alignment compared to standard NeRF encoding [S1].
- **Strengths:** Reduces high-frequency artifacts; annealing allows coarse-to-fine optimization [S1].
- **Limitations:** Requires pre-sampling and storing random offsets; annealing schedule must be tuned (e.g., 50,000 steps) [S1].
- **When to use:** When training NeRF-like models and experiencing striping artifacts or slow convergence due to axis-aligned frequencies [S1].
- **When not to use:** Not given in the sources [S1].

## Background
Random Offset Annealed Fourier Encoding was introduced in the SAMURAI paper [S1]. It builds upon the Fourier encoding used in NeRF [S1] and the annealing techniques from BARF [S1] and Nerfies [S1]. The method was proposed to address the limitation that annealed Fourier frequencies remain axis-aligned, which can hinder optimization [S1]. By adding random Gaussian offsets, the method effectively rotates each frequency band, improving the optimization landscape [S1]. It is used in the SAMURAI framework for shape and material reconstruction from unconstrained image collections [S1].

## Sources
[S1] SAMURAI: Shape and Material from Unconstrained Real-World Arbitrary Image Collections, https://doi.org/10.52202/068431-1914, fetched 2026-10-29
