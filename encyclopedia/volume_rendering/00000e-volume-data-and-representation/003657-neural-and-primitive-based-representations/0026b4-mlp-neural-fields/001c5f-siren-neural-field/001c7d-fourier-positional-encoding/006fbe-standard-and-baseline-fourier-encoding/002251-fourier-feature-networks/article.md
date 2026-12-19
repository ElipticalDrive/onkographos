# Fourier Feature Networks

Also called: FFN, Four Feature Networks, Fourier Features, Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains

## Overview
Fourier Feature Networks (FFN) address the problem of neural networks struggling to model complex, high-frequency signals from low-frequency inputs by introducing Fourier features as a preprocessing step to encode low-frequency inputs, thereby introducing higher-frequency information [S1, unofficial]. This technique remedies the spectral bias of neural networks with ReLU activations, which are biased towards learning low-frequency features first [S2, unofficial]. Unlike standard MLPs that must learn these basis functions internally, FFNs replace the featurizer or kernel that the neural net would otherwise need to learn, allowing the network to predict signals (1D, 2D, or 3D radiance fields) more effectively [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A low-dimensional coordinate vector $\mathbf{x} \in \mathbb{R}^D$ (e.g., time, 2D pixel position, or 3D spatial position) [S1, unofficial].
- Output: A high-dimensional feature vector $\mathbf{z} \in \mathbb{R}^{2LD}$, where $L$ is the number of frequency bands [G].

**Data Structures:**
- $\mathbf{x}$: Input coordinate array of shape $(N, D)$ or $(D,)$ [G].
- $\Gamma = \{\gamma_0, \dots, \gamma_{L-1}\}$: A set of $L$ fixed scalar frequency values determined prior to training, not learned parameters [G].
- $\mathbf{W}_0, \mathbf{b}_0, \dots, \mathbf{W}_k, \mathbf{b}_k$: The weights and biases of the subsequent MLP layers [G].

**Method:**
The method consists of two stages: encoding and network evaluation [G].

1.  **Fourier Encoding:** Project the input $\mathbf{x}$ into a higher-dimensional space using fixed sinusoidal basis functions [G]. For each input dimension $d \in \{0, \dots, D-1\}$ and frequency index $l \in \{0, \dots, L-1\}$, compute the components:
    $$u_{l,d} = \sin(\gamma_l \cdot x_d)$$
    $$v_{l,d} = \cos(\gamma_l \cdot x_d)$$
    [G]. The encoded vector $\mathbf{z}$ is formed by concatenating all $u_{l,d}$ and $v_{l,d}$ components [G]. The scaling factors $\gamma_l$ are typically sampled from a Gaussian distribution or a uniform distribution, though exact sampling distributions are not specified in the provided sources [G].

2.  **MLP Evaluation:** Pass the encoded vector $\mathbf{z}$ through a standard Multi-Layer Perceptron (MLP) with non-linear activations (e.g., ReLU) [G]. The network predicts the target signal value $y$:
    $$y = \text{MLP}(\mathbf{z})$$
    [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fourier_feature_encoding(x, gammas):
    """
    Compute Fourier feature encoding for input x using fixed frequencies gammas.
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
    # Compute arguments for sine and cosine: x * gamma
    # Shape: (N, L, D)
    args = x[:, np.newaxis, :] * gammas[np.newaxis, :, np.newaxis]
    
    # Compute sine and cosine components
    sin_vals = np.sin(args)
    cos_vals = np.cos(args)
    
    # Stack and reshape to (N, 2*L*D)
    # Order: interleaved sin/cos per frequency per dimension, matching parent family
    features = np.stack([sin_vals, cos_vals], axis=-1) # Shape: (N, L, D, 2)
    z = features.reshape(N, -1)
    return z

def fourier_feature_network(x, gammas, mlp_weights):
    """
    Forward pass of a Fourier Feature Network.
    Args:
        x: numpy array of shape (N, D), input coordinates.
        gammas: numpy array of shape (L,), fixed frequency values.
        mlp_weights: List of tuples (W, b) for each layer of the MLP.
    Returns:
        y: numpy array of shape (N, 1), predicted values.
    """
    # Step 1: Encode
    z = fourier_feature_encoding(x, gammas)
    
    # Step 2: MLP Forward Pass
    current_input = z
    for i, (W, b) in enumerate(mlp_weights):
        # Linear transformation
        current_input = current_input @ W.T + b
        # Apply activation (e.g., ReLU), except possibly for the last layer
        if i < len(mlp_weights) - 1:
            current_input = np.maximum(0, current_input)
        else:
            pass
            
    return current_input
```

**Parameters:**
- $L$: Number of frequency bands. Not given in the sources.
- $\Gamma$: Distribution of frequencies. Not given in the sources.
- MLP Architecture: Depth and width. Not given in the sources.

**Edge Cases and Pitfalls:**
- Spectral Bias: Without Fourier features, ReLU networks struggle with high-frequency details [S2, unofficial].
- Precision: Standard floating-point arithmetic may cause aliasing or saturation if $\gamma_l \cdot x_d$ exceeds representable ranges for the target frequency band [G].

## Subtopics

### [Spatially Collaged Coordinate Networks](19188-spatially-collaged-coordinate-networks.md)
Spatially Collaged Coordinate Networks (SCONE) is an Implicit Neural Representation (INR) architecture that overcomes the limitation of global Fourier basis functions by using learnable spatial masks to dispatch distinct Fourier bases into respective regions. Unlike parent methods like Fourier Feature Networks which apply global bases universally, SCONE iteratively generates spatial masks from previous-stage latent features to collaging Fourier features with different frequencies, resulting in a linear combination of collaged Random Fourier Features (RFFs). This approach decouples geometry-dependent masks from Fourier features, allowing one RFF to be used at multiple regions with irregular shapes, thereby avoiding the artifacts (e.g., ringing, noise, poor saturation) common in SIREN, MFN, and WIRE.

## Operating characteristics
**Time and Memory Complexity:**
- Encoding: $O(N \cdot D \cdot L)$ for $N$ points, $D$ dimensions, and $L$ frequencies [G].
- MLP: Depends on the MLP architecture [G].
- Memory: $O(N \cdot D \cdot L)$ to store encoded features [G].

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Effectively models high-frequency signals; replaces the need for the network to learn basis functions; enables neural rendering of avatars and view-dependent effects [S1, unofficial].
- Limitations: Not given in the sources.

**When to Use:**
- Use when modeling complex, high-frequency signals (e.g., radiance fields, images) with standard MLPs [S1, unofficial].
- Use when spectral bias is a concern [S2, unofficial].

**When Not to Use:**
- Not given in the sources.

## Background
Fourier Feature Networks were introduced by Tancik et al. (2020) to remedy the spectral bias of neural networks with ReLU activations [S2, unofficial]. The technique is based on theoretical work using the Neural Tangent Kernel (NTK) [Jacot et al. 2018], which reasons about neural network parameter updates in the infinite width limit [S2, unofficial]. The method is used to predict 1-D signals from time, image pixel values from position, and color/opacity from 3D position and view direction to model radiance fields for neural avatars and view-dependent effects [S1, unofficial].

## Sources
[S1] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
