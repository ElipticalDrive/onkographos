# Position Encoding

Also called: Frequency Position Encoding, Positional Encoding (PE), Sine/Cosine Encoding

## Overview
Position Encoding (PE) transforms low-frequency coordinate representations into high-frequency information using sine and cosine functions, increasing dimensionality to help deep networks approximate high-frequency functions and prevent the loss of high-frequency spatial information [S1]. It addresses the issue where deep networks tend to focus on learning low-frequency functions in space while losing high-frequency details [S1]. Unlike its siblings, it uses deterministic, fixed-frequency sine/cosine bases rather than learned or random Fourier features [S1].

## How it works
**Inputs and Outputs:** The method takes a scalar value $p$ (representing a single coordinate component of position $x$ or viewing direction $d$) and an integer encoding level $L$ as input [G]. It outputs a vector $\gamma(p) \in \mathbb{R}^{2L}$ [G].

**Data Structures:** The encoding vector $\gamma(p)$ is a fixed-size array of $2L$ floating-point numbers [G]. The values are computed sequentially for each frequency level $l \in \{0, \dots, L-1\}$ [G].

**Parameters:** The number of frequency bands (encoding levels) is denoted by $L$ [G]. For position coordinates $x$, $L=10$ [S1]. For viewing direction $d$, $L=4$ [S1]. The base frequency multiplier is $\pi$ [S1].

**Steps:**
1. Initialize an empty output vector $v$ of size $2L$ [G].
2. For each frequency level $l$ from $0$ to $L-1$:
   a. Compute the angular frequency $\omega_l = 2^l \pi$ [G].
   b. Compute the sine component: $s = \sin(\omega_l \cdot p)$ [G].
   c. Compute the cosine component: $c = \cos(\omega_l \cdot p)$ [G].
   d. Append $s$ to $v$ at index $2l$ [G].
   e. Append $c$ to $v$ at index $2l+1$ [G].
3. Return $v$ [G].

**Formula:** The encoding function $\gamma: \mathbb{R} \to \mathbb{R}^{2L}$ is defined as [S1]:
$$
\gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p))
$$
The full feature mapping for the network input $F_\Theta$ is redefined as [S1]:
$$
F_\Theta = F'_\Theta \circ \gamma
$$
where $F'_\Theta$ is a regular Multi-Layer Perceptron (MLP) and $\gamma(\cdot)$ is applied separately to the three coordinate values in $x$ and the camera viewing direction $d$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def position_encoding(p: float, L: int) -> list:
    """
    Computes the sine/cosine position encoding for a scalar input p.
    
    Args:
        p: Scalar input value (coordinate or direction component).
        L: Number of frequency levels.
        
    Returns:
        List of 2*L floats representing the encoded vector.
    """
    encoded = []
    for l in range(L):
        # Compute frequency: 2^l * pi
        freq = (2 ** l) * math.pi
        
        # Compute sine and cosine components
        sin_val = math.sin(freq * p)
        cos_val = math.cos(freq * p)
        
        # Append to result vector
        encoded.append(sin_val)
        encoded.append(cos_val)
        
    return encoded

def encode_position(x: list, L_x: int) -> list:
    """
    Encodes a 3D position vector x.
    
    Args:
        x: List of 3 floats [x, y, z].
        L_x: Encoding levels for position (typically 10).
        
    Returns:
        Concatenated encoded vector for all 3 coordinates.
    """
    result = []
    for coord in x:
        result.extend(position_encoding(coord, L_x))
    return result

def encode_direction(d: list, L_d: int) -> list:
    """
    Encodes a viewing direction vector d.
    
    Args:
        d: List of 3 floats [dx, dy, dz].
        L_d: Encoding levels for direction (typically 4).
        
    Returns:
        Concatenated encoded vector for all 3 direction components.
    """
    result = []
    for coord in d:
        result.extend(position_encoding(coord, L_d))
    return result
```

**Edge Cases and Pitfalls:**
- **Precision:** Standard floating-point precision is assumed. No specific bit-packing is mentioned [S1].
- **Boundaries:** The method applies to any real-valued input $p$. No explicit boundary checks are defined in the source [S1].
- **Degenerate Input:** If $p$ is NaN or Inf, standard IEEE 754 behavior applies [G].

## Subtopics

### [Positional Encoding Unit (PEU)](21626-positional-encoding-unit-peu.md)
The Positional Encoding Unit (PEU) is a specialized hardware accelerator for computing feature mapping functions (positional encodings) in neural radiance fields by performing inner product operations with vector sizes $R=3$ and $R=6$. It differs from software implementations by offloading matrix multiplication and trigonometric evaluation to dedicated logic, supporting isotropic and anisotropic random Fourier features. It builds on [Position Encoding](18204-position-encoding.md) by providing a fixed-function pipeline for the specific frequency transformations required in NeRF training and rendering [G].

## Operating characteristics
- **Time Complexity:** $O(L)$ per coordinate component, where $L$ is the number of encoding levels [G]. For a 3D position, this is $O(3L)$ [G].
- **Memory Complexity:** $O(L)$ to store the encoded vector [G].
- **Measured Performance:** Not given in the sources [S1].
- **Strengths:** Improves accuracy and performance of the model by increasing dimensionality, allowing the MLP to approximate high-frequency functions more effectively [S1].
- **Limitations:** Deep networks tend to focus on learning low-frequency functions in space while losing high-frequency information if not for this encoding [S1].
- **When to use:** When training NeRF models to capture high-frequency details in 3D scenes [S1].

## Background
Originating from the NeRF paper, Position Encoding was introduced to address the spectral bias of neural networks, which causes them to learn low-frequency functions more easily than high-frequency ones [S1]. NeRF employs PE as a specialized mapping technique [S1].

## Sources
[S1] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
