# Standard Fourier Positional Encoding

Also called: Fourier Features, Implicit MLP for Feature Initialization, Mildenhall et al. Positional Encoding, Sinusoidal Positional Encoding

## Overview
Standard Fourier Positional Encoding maps low-dimensional input coordinates into a high-dimensional feature space using fixed sinusoidal basis functions [G]. It solves the problem of spectral bias in MLPs, where networks struggle to learn high-frequency functions, by explicitly providing high-frequency components to the network [G]. It differs from [Fourier Feature Networks](2765-fourier-feature-networks.md) by using fixed, non-learned frequencies rather than random or optimized ones [G].

## How it works
**Inputs and Outputs:**
- Input: Coordinate vector $\mathbf{x} \in \mathbb{R}^D$ (e.g., 3D spatial coordinates).
- Output: Feature vector $\mathbf{z} \in \mathbb{R}^{2LD}$.
- Parameters: Fixed frequency array $\Gamma = \{\gamma_0, \dots, \gamma_{L-1}\}$ of size $L$.

**Data Structures:**
- $\mathbf{x}$: Array of shape $(D,)$.
- $\Gamma$: Array of shape $(L,)$.
- $\mathbf{z}$: Array of shape $(2LD,)$.

**Steps:**
1. For each dimension $d \in \{0, \dots, D-1\}$ and frequency index $l \in \{0, \dots, L-1\}$, compute the argument $a_{l,d} = \gamma_l \cdot x_d$ [G].
2. Compute the sine component: $u_{l,d} = \sin(a_{l,d})$ [G].
3. Compute the cosine component: $v_{l,d} = \cos(a_{l,d})$ [G].
4. Concatenate all $u_{l,d}$ and $v_{l,d}$ values into $\mathbf{z}$ [G]. The standard ordering is interleaved: $[u_{0,0}, v_{0,0}, u_{0,1}, v_{0,1}, \dots, u_{L-1,D-1}, v_{L-1,D-1}]$ [G].

**Formulas:**
$$ \mathbf{z} = \left[ \sin(\gamma_0 x_0), \cos(\gamma_0 x_0), \dots, \sin(\gamma_{L-1} x_{D-1}), \cos(\gamma_{L-1} x_{D-1}) \right] $$

**Parameters:**
- $L$: Number of frequency bands. Typical value: 10 [S1].
- $\gamma_l$: Frequency values. Not given in the sources.

**Edge Cases:**
- Precision: High frequencies may cause vanishing gradients if $\gamma_l$ is too large [G].
- Boundaries: No specific boundary handling; the function is periodic.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def standard_fourier_encoding(x, gammas):
    """
    Compute standard Fourier encoding for input x using fixed frequencies gammas.
    Args:
        x: numpy array of shape (D,) or (N, D), input coordinates.
        gammas: numpy array of shape (L,), fixed frequency values.
    Returns:
        z: numpy array of shape (2*L*D,) or (N, 2*L*D), encoded features.
    """
    if x.ndim == 1:
        x = x.reshape(1, -1)
    N, D = x.shape
    L = len(gammas)
    args = x[:, np.newaxis, :] * gammas[np.newaxis, :, np.newaxis]
    sin_vals = np.sin(args)
    cos_vals = np.cos(args)
    features = np.stack([sin_vals, cos_vals], axis=-1)
    return features.reshape(N, -1)
```

## Subtopics

### [Sinusoidal Composition on Radial Basis](21291-sinusoidal-composition-on-radial-basis.md)
Applies sinusoids to radial basis values rather than input coordinates, creating elliptical periodic patterns. Choose when radial symmetry is required.

## Operating characteristics
- Time Complexity: $O(N \cdot D \cdot L)$ for $N$ points [G].
- Memory Complexity: $O(N \cdot D \cdot L)$ for storing features [G].
- Strengths: Simple, differentiable, effective at mitigating spectral bias [G].
- Limitations: Fixed frequencies may not adapt to scene complexity; requires careful selection of $\gamma_l$ [G].
- Use when: Using MLPs for implicit representations with fixed frequency bases [G]. Avoid when adaptive frequencies are needed [G].

## Background
Originated in the context of neural implicit representations [G]. Used in [NeRFLight](https://doi.org/10.1109/cvpr52729.2023.01195) [S1] for initializing MLPs with corner coordinates, using 10 frequencies. The architecture processes these features through one input layer, eight hidden layers of 512 neurons with ReLU activation, and an output layer of 32 neurons without activation [S1].

## Sources
[S1] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://doi.org/10.1109/cvpr52729.2023.01195, fetched 2026-10-26
