# Sinusoidal Temporal Encoding

Also called: Sinusoidal timestamp expansion, TimeMLP input encoding

## Overview
Sinusoidal Temporal Encoding is a method to represent a scalar input timestamp $t$ with high precision by expanding it into a high-dimensional vector $\gamma(t)$ using sinusoidal functions, which is then processed by a shallow neural module (TimeMLP) to yield a high-level temporal feature $f_{time}$ [S1]. It sets itself apart from sibling methods by focusing specifically on the temporal dimension's integration via a dedicated TimeMLP rather than general spatial positional encoding [S1].

## How it works
**Inputs and Outputs:**
*   Input: A scalar timestamp $t$ [S1].
*   Output: A high-level temporal feature vector $f_{time}$ [S1].

**Data Structures:**
*   The encoded vector $\gamma(t)$ has a dimension of $1 + 2L$, where $L$ is the number of frequency bands [S1].
*   The vector consists of the original timestamp followed by interleaved sine and cosine components for each frequency band [S1].

**Parameters:**
*   $L$: The total number of frequency bands used in the sinusoidal encoding [S1].

**Steps:**
1.  **Frequency Generation:** Compute the frequency $f_l$ for each band $l \in \{1, \dots, L\}$ using $f_l = 2^{l-1}$ [S1].
2.  **Sinusoidal Expansion:** Construct the encoded vector $\gamma(t)$ by concatenating the timestamp $t$ with the sinusoidal components for each band:
    $$\gamma(t) = \left[ t, \sin(2\pi f_1 t), \cos(2\pi f_1 t), \dots, \sin(2\pi f_L t), \cos(2\pi f_L t) \right]$$
    This corresponds to the compact notation:
    $$\gamma(t) = \left[ t, \sin(2\pi f_l t), \cos(2\pi f_l t) \right]_{l=1}^{L}$$
    [S1]
3.  **TimeMLP Processing:** Pass the vector $\gamma(t)$ through a shallow neural module (TimeMLP) to produce the final temporal feature $f_{time}$ [S1]. The specific architecture of the TimeMLP is not detailed in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sinusoidal_temporal_encoding(t: float, L: int) -> list:
    """
    Expands a scalar timestamp t into a high-dimensional vector using sinusoidal functions.
    
    Args:
        t: Scalar timestamp.
        L: Total number of frequency bands.
        
    Returns:
        A list representing the encoded vector gamma(t).
    """
    encoded = [t]
    for l in range(1, L + 1):
        f_l = 2 ** (l - 1)
        sin_val = math.sin(2 * math.pi * f_l * t)
        cos_val = math.cos(2 * math.pi * f_l * t)
        encoded.append(sin_val)
        encoded.append(cos_val)
    return encoded
# TimeMLP processing is not specified in the sources [S1].
```

**Edge Cases and Pitfalls:**
*   Not given in the sources.

## Subtopics

### Feature-wise Linear Modulation (FiLM) for Spatiotemporal Fusion
A mechanism to integrate temporal features with spatial features retrieved from a grid, ensuring temporal dynamics condition the underlying spatial structure explicitly via affine modulation rather than naive concatenation [S1]. It is chosen when explicit conditioning of spatial structure by time is required, as opposed to simple concatenation [S1].

**Definition:**
The FiLM mechanism projects voxel features into a latent space and modulates them using scale and shift vectors generated from the temporal feature $f_{time}$ [S1].

**Steps:**
1.  **Spatial Projection:** Project the voxel feature $f_{voxel}$ into a latent space via a linear transformation to obtain the spatial hidden state $h_{spatial}$:
    $$h_{spatial} = W_s f_{voxel} + b_s$$
    [S1]
2.  **FiLM Generator:** A compact FiLM generator network takes the temporal feature $f_{time}$ as input and regresses channel-wise scale $\tilde{\gamma}(f_{time})$ and shift $\tilde{\beta}(f_{time})$ vectors [S1].
3.  **Affine Modulation:** Compute the unified spatiotemporal feature $f_{ST}$:
    $$f_{ST} = \tilde{\gamma}(f_{time}) \odot h_{spatial} + \tilde{\beta}(f_{time})$$
    where $\odot$ denotes element-wise multiplication [S1].

**Pitfalls:**
*   **Training Stability:** The network must be initialized with $\tilde{\gamma}$ near unity and $\tilde{\beta}$ near zero to begin training as a quasi-static model, progressively learning to selectively amplify or suppress spatial channels [S1].

## Operating characteristics
Not given in the sources.

## Background
Sinusoidal Temporal Encoding, in the context of the Voxel Reuse module and TimeMLP, originates from the CC-4DGS method (Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting) [S1]. It is used to effectively synthesize spatiotemporal context by integrating temporal features with spatial features retrieved from a grid, driving the Deformation Field Estimation Network to predict the time-dependent evolution of Gaussian primitives [S1].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
