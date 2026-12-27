# Tiny MLP for Density and Color Estimation
Also called: Rip-NeRF MLP
## Overview
A small Multi-Layer Perceptron (MLP) that nonlinearly maps the Ripmap-Encoding feature vector and the view direction to the density and color of a sampled sphere [S1]. It sets itself apart from its parent [InstantNGP Network Architecture](5049-instantngp-network-architecture.md) by using a fixed, narrow width (128) and a specific two-stage architecture that separates density estimation from view-dependent color prediction, optimized for fused half-precision operations via tiny-cuda-nn [S1].
## How it works
**Inputs and Outputs:**
- Input: Feature vector $f$ (dimension 160) and view direction $d$ (3D unit vector) [S1].
- Outputs: Density $\tau$ (scalar) and color $c$ (3D vector) [S1].

**Data Structures:**
- Feature vector $f$: 160-dimensional float vector [S1].
- Geometric feature $f_{geo}$: 15-dimensional float vector [S1].
- Spherical Harmonics coefficients: 15-dimensional vector encoding $d$ [S1].

**Steps:**
1. **Density and Geometric Feature Extraction:** The first two MLP layers process the input feature vector $f$ to produce the density $\tau$ and a 15-dimensional geometric feature $f_{geo}$ [S1].
2. **View Direction Encoding:** The view direction $d$ is encoded using spherical harmonics to produce a 15-dimensional vector [S1].
3. **Color Estimation:** The encoded view direction is concatenated with $f_{geo}$ and passed through the final three MLP layers to estimate the view-dependent color $c$ [S1].

**Formulas and Parameters:**
- MLP Width: 128 [S1].
- Activation Function: ReLU for hidden layers [S1].
- Density Output Activation: Truncated exponential function for the output layer of $\tau$ [S1].
- Feature Dimension: 160 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tiny_mlp_density_color(f, d, params):
    """
    f: Tensor of shape (160,)
    d: Tensor of shape (3,)
    params: dict containing weight matrices W and bias vectors b for all layers
    Returns: tau (scalar), c (Tensor of shape (3,))
    """
    # Layer 1: 160 -> 128, ReLU
    h1 = relu(linear(f, params['W1'], params['b1']))
    # Layer 2: 128 -> 128, ReLU
    h2 = relu(linear(h1, params['W2'], params['b2']))
    
    # Output tau: 128 -> 1, truncated exponential
    tau = truncated_exp(linear(h2, params['W_tau'], params['b_tau']))
    
    # Output f_geo: 128 -> 15
    f_geo = linear(h2, params['W_geo'], params['b_geo'])
    
    # Encode view direction d using spherical harmonics (degree 2 -> 15 coeffs) [G]
    d_sh = compute_sh_degree2(d)
    
    # Combine f_geo and d_sh
    combined = concat(f_geo, d_sh)
    
    # Final three layers for color c
    # Layer 3: 30 -> 128, ReLU
    h3 = relu(linear(combined, params['W3'], params['b3']))
    # Layer 4: 128 -> 128, ReLU
    h4 = relu(linear(h3, params['W4'], params['b4']))
    # Layer 5: 128 -> 3, linear
    c = linear(h4, params['W5'], params['b5'])
    
    return tau, c

def linear(x, W, b):
    # Standard linear transformation: Wx + b
    return x @ W + b

def relu(x):
    return [max(v, 0.0) for v in x]

def truncated_exp(x):
    # Clamped exponential to prevent overflow, following standard practice [G]
    return [max(0.0, min(100.0, math.exp(v))) for v in x]

def compute_sh_degree2(d):
    # Computes 15 spherical harmonic coefficients for degree 2 [G]
    # Standard implementation omitted for brevity
    return [0.0] * 15

def concat(a, b):
    return a + b
```

**Edge Cases and Pitfalls:**
- Precision: The MLP is optimized for half-precision operations [S1].
- Implementation: Uses tiny-cuda-nn for fused operations [S1].
- Bounding: Density is zero for points outside the bounding sphere (handled by the sampler, not the MLP itself) [S1].

## Subtopics

### [Cross-Branch Interactions](11904-cross-branch-interactions.md)
Cross-Branch Interactions is a method that models the mutual dependencies between density and color predictions in neural radiance fields by applying multi-head attention modules at the input and output levels of the MLP. It sets itself apart from sibling methods by explicitly capturing interactions between colors and densities, as well as among neighboring 3D points, thereby mitigating overfitting to high-frequency details through density-based, position-aware relationships. Unlike architectural modifications such as Residual Connections or Element-wise Cross-branch Interactions, this approach avoids structural changes to the underlying MLP, preserving the performance of the InstantNGP architecture.

### Unified Head
A unified prediction head $H$ that processes expert outputs to predict density $\sigma$ and color $c$ for all samples, using a small MLP and an appearance embedding [S2].
1. Expert output $\hat{E}(x)$ is augmented by concatenating a trainable appearance embedding $AE$ [S2].
2. The augmented feature is passed to a small MLP [S2].
3. The MLP predicts density $\sigma$ and color $c$ [S2].

## Operating characteristics
- **Performance:** Optimized for fused and half-precision operations using tiny-cuda-nn [S1].
- **Strengths:** Efficient MLP design aligned with Tri-MipRF [S1].
- **When to use:** When using Rip-NeRF with Ripmap Encoding [S1].

## Background
Originated in Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids [S1]. It aligns with Tri-MipRF [S1] for consistency. The density output activation follows [Müller et al. 2022] (Instant-NGP) [S1].

## Sources
[S1] Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids, https://arxiv.org/abs/2405.02386v1, fetched 2026-10-26
[S2] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
