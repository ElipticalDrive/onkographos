# Fourier Feature Networks

Also called: FFN, Four Feature Networks, Fourier Features, Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains

## Overview
Fourier Feature Networks (FFN) address the problem of neural networks struggling to model complex, high-frequency signals from low-frequency inputs by introducing Fourier features as a preprocessing step [S1, unofficial]. This technique remedies the spectral bias of neural networks with ReLU activations, which are inherently biased towards learning low-frequency features first [S2, unofficial]. By encoding low-frequency inputs into a higher-dimensional space using fixed-frequency trigonometric functions, FFNs allow the network to predict high-frequency details (such as 3D radiance fields for neural avatars) more effectively than standard MLPs [S1, unofficial]. Unlike its parent [Standard and Baseline Fourier Encoding](21924-standard-and-baseline-fourier-encoding.md), which often uses deterministic or grid-based frequencies, FFNs typically employ randomly sampled frequencies to provide a rich, non-structured basis for the MLP to fit the target function [G].

## How it works
**Inputs and Outputs:**
- Input: A coordinate vector $\mathbf{x} \in \mathbb{R}^D$ (e.g., 3D position, view direction, or time) [S1, unofficial].
- Parameters: A set of $L$ scalar frequency values $\Gamma = \{\gamma_0, \gamma_1, \dots, \gamma_{L-1}\}$ [G].
- Output: A feature vector $\mathbf{z} \in \mathbb{R}^{2LD}$, which is passed into a standard MLP [G].

**Data Structures:**
- $\Gamma$: An array of shape $(L,)$ containing the frequency scalars [G].
- $\mathbf{x}$: The input coordinate vector [G].

**Steps:**
1. **Frequency Sampling:** Sample $L$ frequencies $\gamma_l$ from a distribution. The sources do not specify the exact distribution or variance control [S1, S2, unofficial].
2. **Scaling:** For each frequency $\gamma_l$ and each dimension $d$ of the input $\mathbf{x}$, compute the scaled value $s_{l,d} = \gamma_l \cdot x_d$ [G].
3. **Trigonometric Mapping:** Compute the sine and cosine of the scaled values:
   $$ u_{l,d} = \sin(\gamma_l \cdot x_d) $$
   $$ v_{l,d} = \cos(\gamma_l \cdot x_d) $$
   [G]
4. **Concatenation:** Concatenate all $u_{l,d}$ and $v_{l,d}$ values into a single feature vector $\mathbf{z}$ [G].
5. **Network Forward Pass:** Pass $\mathbf{z}$ through a standard Multi-Layer Perceptron (MLP) with ReLU activations to predict the target value (e.g., color, opacity, or density) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fourier_feature_encode(x, frequencies):
    """
    Encodes input coordinates using Fourier features.
    
    Args:
        x: list or array of shape (D,), input coordinates.
        frequencies: list or array of shape (L,), scalar frequency values gamma_l.
        
    Returns:
        z: list of floats, shape (2*L*D,), concatenated sine and cosine features.
    """
    z = []
    for gamma in frequencies:
        for coord in x:
            scaled = gamma * coord
            z.append(math.sin(scaled))
            z.append(math.cos(scaled))
    return z
```

**Parameters:**
- $L$ (Number of frequencies): Not given in the sources. [G]
- $\sigma$ (Standard deviation of frequency distribution): Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision issues may arise if $\gamma_l \cdot x_d$ becomes very large, causing oscillations to become numerically unstable or lose precision in the sine/cosine evaluation [G].
- **Boundary Conditions:** The method assumes the input domain is bounded or normalized [G]. If inputs are unbounded, the high-frequency components may not generalize well outside the training distribution [G].
- **Degenerate Input:** If all input coordinates are zero, the output features will be constant ($\sin(0)=0, \cos(0)=1$), providing no gradient information for the network to learn spatial variations [G].

## Subtopics

### [Spatially Collaged Coordinate Networks](19188-spatially-collaged-coordinate-networks.md)
Spatially Collaged Coordinate Networks (SCONE) is an Implicit Neural Representation (INR) architecture that overcomes the limitation of global Fourier basis functions by using learnable spatial masks to dispatch distinct Fourier bases into respective regions. Unlike parent methods like Fourier Feature Networks which apply global bases universally, SCONE iteratively generates spatial masks from previous-stage latent features to collaging Fourier features with different frequencies, resulting in a linear combination of collaged Random Fourier Features (RFFs). This approach decouples geometry-dependent masks from Fourier features, allowing one RFF to be used at multiple regions with irregular shapes, thereby avoiding the artifacts (e.g., ringing, noise, poor saturation) common in SIREN, MFN, and WIRE.

## Operating characteristics
- **Time Complexity:** The encoding step is $O(L \cdot D)$, where $L$ is the number of frequencies and $D$ is the input dimensionality [G]. The MLP forward pass is independent of the encoding method but operates on a higher-dimensional input ($2LD$ vs $D$) [G].
- **Memory Complexity:** The memory required for the encoded features is $O(L \cdot D)$ [G]. The MLP parameters scale with the input dimension, so using FFNs increases the parameter count of the first layer compared to a standard MLP [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Effectively mitigates spectral bias, allowing standard MLPs to fit high-frequency functions [S2, unofficial]. Simple to implement and integrate into existing neural network architectures [G].
- **Limitations:** Requires careful tuning of the frequency distribution [G]. May suffer from aliasing if the sampling rate is insufficient for the highest frequencies in the target signal [G].
- **When to use:** When modeling radiance fields, implicit surfaces, or any high-frequency signal where standard MLPs fail to converge to high-frequency details [S1, unofficial].
- **When not to use:** When computational resources are extremely limited and the target signal is low-frequency, or when spatial locality is critical and global basis functions are inappropriate (consider SCONE instead) [S1, unofficial].

## Background
Fourier Feature Networks were introduced by Tancik et al. in 2020 as a remedy to the spectral bias of neural networks with ReLU activations [S2, unofficial]. The work builds on theoretical foundations such as the Neural Tangent Kernel (NTK) [Jacot et al. 2018], which analyzes neural network behavior in the infinite width limit [S2, unofficial]. The technique has been widely adopted in neural rendering, including in the development of neural avatars and view-dependent radiance fields [S1, unofficial]. It is often cited alongside related works like FastNeRF for high-fidelity neural rendering [S1, unofficial].

## Sources
[S1] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
