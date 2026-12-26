# Sinusoidal Temporal Encoding

Also called: Sinusoidal timestamp expansion, TimeMLP input encoding

## Overview
Sinusoidal Temporal Encoding is a method to represent a scalar input timestamp $t$ with high precision by expanding it into a high-dimensional vector $\gamma(t)$ using sinusoidal functions, which is then processed by a shallow neural module (TimeMLP) to yield a high-level temporal feature $f_{time}$ [S1]. It sets itself apart from naive concatenation or simple linear projections by providing a rich, multi-frequency basis for temporal dynamics, allowing the subsequent network to capture complex time-varying phenomena [S1].

## How it works
**Inputs and Outputs:**
*   Input: A scalar timestamp $t$ [S1].
*   Output: A high-level temporal feature vector $f_{time}$ [S1].

**Data Structures:**
*   $\gamma(t)$: A vector of size $1 + 2L$, where $L$ is the number of frequency bands [S1]. The first element is $t$, followed by $L$ pairs of sine and cosine values [S1].
*   $f_{time}$: A vector output by the TimeMLP [S1]. Its exact dimension depends on the TimeMLP architecture, which is not explicitly defined in the source [S1].

**Parameters:**
*   $L$: The total number of frequency bands used in the sinusoidal encoding [S1]. Typical values are not specified in the sources [S1].

**Steps:**
1.  **Sinusoidal Expansion:** Expand the scalar timestamp $t$ into a high-dimensional vector $\gamma(t)$ using the formula:
    $$ \gamma(t) = [t, \sin(2\pi f_1 t), \cos(2\pi f_1 t), \dots, \sin(2\pi f_L t), \cos(2\pi f_L t)] $$
    where $f_l = 2^{l-1}$ represents the frequency of the $l$-th band [S1].
2.  **TimeMLP Processing:** Pass $\gamma(t)$ through a shallow neural module (TimeMLP) to produce the temporal feature $f_{time}$ [S1]. The specific architecture of the TimeMLP (number of layers, activation functions) is not detailed in the source [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sinusoidal_temporal_encoding(t, L):
    """
    Expands a scalar timestamp t into a high-dimensional vector gamma(t).
    
    Args:
        t (float): The scalar timestamp.
        L (int): The total number of frequency bands.
        
    Returns:
        list: The encoded vector gamma(t).
    """
    gamma = [t]
    for l in range(1, L + 1):
        f_l = 2 ** (l - 1)
        sin_val = math.sin(2 * math.pi * f_l * t)
        cos_val = math.cos(2 * math.pi * f_l * t)
        gamma.append(sin_val)
        gamma.append(cos_val)
    return gamma

def time_mlp(gamma):
    """
    Processes the encoded vector gamma(t) through a shallow neural module.
    Note: The specific architecture of the TimeMLP is not defined in the source.
    A step the sources do not give is a comment saying so.
    """
    # The source does not specify the TimeMLP architecture.
    # A standard shallow MLP forward pass would replace this stub.
    return gamma  # Placeholder return to maintain valid Python structure.
```

**Edge Cases and Pitfalls:**
*   **Precision:** The source does not specify precision issues related to the sinusoidal expansion [S1].
*   **Boundaries:** The source does not specify boundary conditions for $t$ [S1].
*   **Degenerate Input:** The source does not specify behavior for degenerate inputs (e.g., $t=0$) [S1].

## Subtopics

### Feature-wise Linear Modulation (FiLM) for Spatiotemporal Fusion
A mechanism to integrate temporal features with spatial features retrieved from a grid, ensuring temporal dynamics condition the underlying spatial structure explicitly via affine modulation rather than naive concatenation [S1]. It is chosen when explicit conditioning of spatial structure by temporal dynamics is required, as opposed to simple concatenation [S1].

**Definition:**
Integrates temporal feature $f_{time}$ with spatial feature $f_{voxel}$ using FiLM [S1].

**Steps:**
1.  Project voxel feature $f_{voxel}$ into latent space: $h_{spatial} = W_s f_{voxel} + b_s$ [S1].
2.  A compact FiLM generator network takes $f_{time}$ as input and regresses channel-wise scale $\gamma(f_{time})$ and shift $\beta(f_{time})$ vectors [S1].
3.  Compute unified spatiotemporal feature: $f_{ST} = \gamma(f_{time}) \odot h_{spatial} + \beta(f_{time})$, where $\odot$ denotes element-wise multiplication [S1].

**Formula:**
$$ f_{ST} = \gamma(f_{time}) \odot h_{spatial} + \beta(f_{time}) $$
$$ h_{spatial} = W_s f_{voxel} + b_s $$
where $\gamma$ and $\beta$ are the scale and shift vectors regressed by the FiLM generator [S1].

**Pitfalls:**
*   **Training Stability:** Initialize $\gamma$ near unity and $\beta$ near zero to begin training as a quasi-static model, progressively learning to selectively amplify or suppress spatial channels [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Provides high-precision representation of timestamps; enables explicit conditioning of spatial structure by temporal dynamics via FiLM [S1].
*   **Limitations:** Requires careful initialization for training stability in FiLM [S1].
*   **When to use:** When synthesizing spatiotemporal context in dynamic scenes, particularly in Gaussian Splatting frameworks [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
Originated in the context of dynamic 3D Gaussian Splatting, specifically in the CC-4DGS method [S1]. It is used to handle temporal dynamics in 4D Gaussian primitives by providing a robust temporal feature representation that can be fused with spatial features [S1].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
