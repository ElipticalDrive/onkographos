# Fourier Feature Encoding

Also called: Fourier Feature Mapping, Fourier Feature Positional Encoding, Fourier Features, Fourier Features (Tancik et al, 2020), NeRF Positional Encoding, Neural Radiance Fields (NeRF) Positional Encoding, Positional Encoding (NeRF), Sinusoidal Positional Encoding

## Overview
Fourier Feature Encoding is a preprocessing technique applied to scene coordinates and viewing directions to map low-dimensional inputs into a high-dimensional space using sinusoidal basis functions, thereby enabling Multi-Layer Perceptrons (MLPs) to learn high-frequency details that they otherwise struggle to approximate [S1][S2, unofficial][S3][S4, unofficial]. It addresses the spectral bias of neural networks, which are inherently biased toward learning low-frequency functions, by explicitly providing high-frequency features [S4, unofficial]. In the context of Neural Radiance Fields, it is applied to both 3D spatial locations and 2D viewing directions to significantly improve fine detail reconstruction in rendered views [S1][S4, unofficial].

## How it works
The method reformulates the neural network function $F_{\Theta}$ as a composition $F_{\Theta} = F^{\prime}_{\Theta} \circ \gamma$, where $\gamma$ is the Fourier feature encoding function and $F^{\prime}_{\Theta}$ is the parameterized MLP [S4, unofficial]. The input vector $\mathbf{v}$ (representing either a spatial coordinate $\mathbf{x}$ or a viewing direction $\mathbf{d}$) is encoded before being passed to the network [S4, unofficial].

### Inputs and Outputs
*   **Input:** A vector $\mathbf{v} \in \mathbb{R}^d$, where $d$ is the dimensionality of the input (typically $d=3$ for spatial coordinates and $d=3$ for viewing directions) [S1][S4, unofficial]. The components of $\mathbf{v}$ are typically normalized to the range $[-1, 1]$ [S1][S4, unofficial].
*   **Output:** A vector $\gamma(\mathbf{v}) \in \mathbb{R}^{2L}$, where $L$ is the number of encoding levels (or frequencies) [S3][S4, unofficial].

### Data Structures
The encoding is a fixed-size vector of length $2L$ [S3][S4, unofficial]. No learnable parameters are stored within the encoding function itself in the standard NeRF formulation; the parameters are contained entirely within $F^{\prime}_{\Theta}$ [S2, S4, unofficial].

### Formula
The standard positional encoding $\gamma(\mathbf{v})$ is defined as [S1, S3][S4, unofficial]:

$$
\gamma(\mathbf{v}) = \left( \sin(2^0 \pi \mathbf{v}), \cos(2^0 \pi \mathbf{v}), \sin(2^1 \pi \mathbf{v}), \cos(2^1 \pi \mathbf{v}), \ldots, \sin(2^{L-1} \pi \mathbf{v}), \cos(2^{L-1} \pi \mathbf{v}) \right)
$$

This can be viewed as applying a matrix $M$ to $\mathbf{v}$ such that the output is $[\cos(M\mathbf{v}), \sin(M\mathbf{v})]^T$, where $M$ consists of diagonal blocks $2^k I$ for $k=0, \ldots, L-1$ [S2, unofficial].

An alternative formulation using random Gaussian features, proposed by Tancik et al. (2020), uses a mapping function $\lambda(\mathbf{p})$ [S5, unofficial]:

$$
\lambda(\mathbf{p}) = (\cos(2\pi B\mathbf{p}), \sin(2\pi B\mathbf{p}))
$$

where $B \in \mathbb{R}^{m \times d}$ is a matrix with entries sampled from a normal distribution $\mathcal{N}(0, \sigma^2)$, and $\sigma$ is a hyperparameter specific to the problem [S5, unofficial]. Here, $m$ corresponds to the number of random features per dimension, and the output dimension is $2m$ [S5, unofficial].

### Parameters
*   **$L$ (or $N$):** The number of levels of positional encoding (frequencies). In the original NeRF paper, $N=10$ was used for spatial coordinates $\mathbf{x}$ and $N=4$ for viewing directions $\mathbf{d}$ [S1, S3]. Modern implementations may vary this value [S5, unofficial].
*   **$\sigma$:** The standard deviation for the random Gaussian sampling in the Tancik et al. formulation. It is a hyperparameter specific to each problem [S5, unofficial].
*   **$B$:** The random matrix in the Tancik et al. formulation, sampled from $\mathcal{N}(0, \sigma^2)$ [S5, unofficial].

### Pseudocode
The following Python-like pseudocode implements the standard NeRF positional encoding [S1, S3][S4, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fourier_feature_encoding(v, num_levels):
    """
    Encodes input vector v using standard NeRF positional encoding.
    
    Args:
        v: Input vector (list or array of floats), typically normalized to [-1, 1].
        num_levels: Integer L, the number of frequency levels.
        
    Returns:
        Encoded vector as a list of floats.
    """
    encoded = []
    for level in range(num_levels):
        # Calculate frequency multiplier: 2^level
        freq = 2 ** level
        # Apply to each component of v
        for component in v:
            # Compute sin and cos terms
            sin_val = math.sin(freq * math.pi * component)
            cos_val = math.cos(freq * math.pi * component)
            encoded.append(sin_val)
            encoded.append(cos_val)
    return encoded

def fourier_feature_encoding_random(v, num_features_per_dim, sigma):
    """
    Encodes input vector v using random Gaussian Fourier features (Tancik et al.).
    
    Args:
        v: Input vector (list or array of floats).
        num_features_per_dim: Integer m, number of random features per input dimension.
        sigma: Float, standard deviation for sampling B.
        
    Returns:
        Encoded vector as a list of floats.
    """
    import random
    
    # Initialize random matrix B
    # B is m x d, where d is len(v)
    d = len(v)
    B = []
    for _ in range(num_features_per_dim):
        row = [random.gauss(0, sigma) for _ in range(d)]
        B.append(row)
        
    encoded = []
    for row in B:
        # Compute B @ v
        dot_product = sum(b * v_i for b, v_i in zip(row, v))
        # Compute 2 * pi * dot_product
        angle = 2 * math.pi * dot_product
        # Compute sin and cos
        encoded.append(math.cos(angle))
        encoded.append(math.sin(angle))
        
    return encoded
```

### Edge Cases and Pitfalls
*   **Input Normalization:** The standard formula assumes inputs are normalized to $[-1, 1]$ [S1][S4, unofficial].
*   **High-Frequency Degradation:** Using the random Gaussian feature mapping $\lambda$ with a default embedding size (e.g., 256) can lead to drastic degradation of quality if the network architecture is not sufficiently wide or if the hyperparameters are not tuned correctly [S5, unofficial].
*   **Parameter Cost:** The cost of mapping to a higher-dimensional input increases with the number of levels $L$ or features $m$ [S5, unofficial]. In lightweight or under-parameterized architectures, this cost can be too high, leading to struggles in learning from the augmented input signal [S5, unofficial].
*   **Fixed vs. Learned:** The standard NeRF encoding is fixed [S2, unofficial]. Alternate forms, such as trainable parametric or hierarchical variants, exist and may offer better results depending on the application [S1][S2, unofficial].

### Subtopics
*   **Random Fourier Features (Tancik et al., 2020):** Uses random Gaussian weights instead of fixed powers of 2. It offers flexibility in frequency distribution but requires careful tuning of $\sigma$ and can degrade performance in lightweight models [S5, unofficial].
*   **Trainable Positional Encoding:** The encoding frequencies or weights are learned during optimization rather than being fixed [S2, unofficial].
*   **Hierarchical Positional Encoding:** Uses multiple levels of encoding with different frequency ranges [S1][S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The encoded vector size is $2L \cdot d$ [S3][S4, unofficial]. For $L=10$ and $d=3$, this is 60 floats per coordinate [S1][S3].
*   **Strengths:** Significantly improves the ability of MLPs to reconstruct high-frequency details and sharp edges in radiance fields [S1][S4, unofficial].
*   **Limitations:** Can be computationally expensive for lightweight models due to the increased input dimensionality [S5, unofficial]. The fixed nature of the standard encoding may not be optimal for all scenes [S1].
*   **When to use:** Standard for high-fidelity NeRF training to improve fine detail reconstruction [S1].
*   **When not to use:** In lightweight or real-time applications where parameter count and computational cost are strictly constrained [S5, unofficial].

## Background
Fourier Feature Encoding was introduced in the context of Neural Radiance Fields (NeRF) by Mildenhall et al. (2020) [S1][S2, unofficial]. It was inspired by the positional encoding used in natural language processing, specifically in Transformers [S2, unofficial]. The method addresses the spectral bias of MLPs, which tend to learn low-frequency functions first [S4, unofficial]. Tancik et al. (2020) later proposed an extension using random Gaussian features [S5, unofficial]. The technique has become a standard component in many NeRF variants and other neural implicit representation methods [S1][S2, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S4] Neural Radiance Fields - Lei Mao's Log Book, https://leimao.github.io/blog/Neural-Radiance-Fields-NeRF/, fetched 2026-10-27 (unofficial)
[S5] On the Effectiveness of Weight-Encoded Neural Implicit 3D Shapes, https://doi.org/10.48550/arxiv.2009.09808, fetched 2026-10-27 (unofficial)
