# Position Encoding

Also called: Frequency Position Encoding, Sine/Cosine Encoding

## Overview
Position Encoding (PE) transforms low-frequency coordinate representations into high-frequency information using sine and cosine functions, increasing dimensionality to help deep networks approximate high-frequency functions and prevent the loss of high-frequency spatial information [S1]. It sets itself apart from siblings like [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md) by using a deterministic, hierarchical geometric progression of frequencies rather than random sampling, ensuring the network receives information at multiple scales simultaneously [G].

## How it works
**Inputs and Outputs:**
- Input: A scalar coordinate value $p \in \mathbb{R}$ (representing a component of position $\mathbf{x}$ or viewing direction $\mathbf{d}$) and an integer number of frequency bands $L$ [S1].
- Output: A vector $\gamma(p) \in \mathbb{R}^{2L}$ [S1].

**Data Structures:**
- The encoding is a fixed-size vector of length $2L$ [S1].
- The method is applied separately to the three coordinate values in $\mathbf{x}$ and the camera viewing direction $\mathbf{d}$ [S1].

**Parameters:**
- $L$: Number of frequency bands.
  - For position $\mathbf{x}$: $L=10$ [S1].
  - For viewing direction $\mathbf{d}$: $L=4$ [S1].

**Formulas:**
The encoding function $\gamma: \mathbb{R} \to \mathbb{R}^{2L}$ is defined as:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$
The full mapping applied to the MLP input $F_\Theta$ is redefined as $F_\Theta = F'_\Theta \circ \gamma$, where $F'_\Theta$ is the regular MLP [S1].

**Steps:**
1. For each scalar component $p$ of the input vector:
2. Initialize an empty list `encoded_component` [G].
3. For $l$ from $0$ to $L-1$:
4. Calculate frequency $\omega_l = 2^l \pi$ [S1].
5. Append $\sin(\omega_l \cdot p)$ to `encoded_component` [S1].
6. Append $\cos(\omega_l \cdot p)$ to `encoded_component` [S1].
7. Concatenate results across components to form the final encoded vector [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def position_encoding(p: float, L: int) -> list:
    encoded = []
    for l in range(L):
        freq = (2 ** l) * math.pi
        encoded.append(math.sin(freq * p))
        encoded.append(math.cos(freq * p))
    return encoded

def encode_vector(v: list, L: int) -> list:
    result = []
    for component in v:
        result.extend(position_encoding(component, L))
    return result
```

**Edge Cases and Pitfalls:**
- Precision: High frequencies ($2^{L-1}$) can lead to numerical instability if $p$ is large, though NeRF coordinates are typically normalized [G].
- Boundary: The method assumes inputs are within a reasonable range; unbounded inputs may cause aliasing or overflow in trigonometric evaluations depending on implementation precision [G].

## Subtopics

### [Positional Encoding Unit (PEU)](21626-positional-encoding-unit-peu.md)
A specialized hardware accelerator for computing feature mapping functions by offloading matrix multiplication and trigonometric evaluation to dedicated logic, supporting isotropic and anisotropic random Fourier features. Choose this when hardware acceleration is available and latency is critical.

## Operating characteristics
- Time Complexity: $O(L)$ per coordinate component. The computation is lightweight and parallelizable [G].
- Memory Complexity: $O(D \cdot L)$ for storing the encoded vector [G].
- Strengths: Deterministic, hierarchical frequency coverage allows MLPs to approximate high-frequency functions effectively [S1].
- Limitations: Not given in the sources.
- When to use: Standard NeRF training where deterministic multi-scale frequency representation is required [S1].

## Background
Originated in the context of Neural Radiance Fields (NeRF) to address the issue that deep networks tend to focus on learning low-frequency functions in space while losing high-frequency information [S1]. It was introduced as a specialized mapping technique to transform low-frequency coordinate representations into high-frequency information before input to the MLP [S1].

## Sources
[S1] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
