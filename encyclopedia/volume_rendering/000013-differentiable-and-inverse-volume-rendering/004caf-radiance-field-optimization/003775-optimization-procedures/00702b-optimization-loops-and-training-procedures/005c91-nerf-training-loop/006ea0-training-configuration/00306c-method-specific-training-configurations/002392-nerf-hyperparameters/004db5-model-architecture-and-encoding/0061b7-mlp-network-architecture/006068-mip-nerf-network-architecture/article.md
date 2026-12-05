# Mip-NeRF Network Architecture
Also called: Mip-NeRF RGB-D Network Architecture

## Overview
The Mip-NeRF Network Architecture is a compact, fully-connected multilayer perceptron (MLP) designed for neural radiance fields that prioritizes computational efficiency over the capacity of the original NeRF architecture [S1]. It solves the problem of high memory and compute costs associated with dense volumetric rendering by reducing the network width while maintaining structural similarity to the canonical dual-branch design [S1]. Unlike the standard NeRF architecture which uses separate density and color branches with distinct hidden layer sizes, this variant employs a unified hidden representation with a fixed width of 256 channels, followed by a single projection layer for RGB output [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Position $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
*   **Outputs:** RGB color $\mathbf{c} \in [0, 1]^3$ [S1]. Volume density $\sigma$ is predicted from the shared hidden representation following the parent architecture [18457], though specific layer dimensions for $\sigma$ in this variant are not detailed in the source notes [S1].

### Data Structures
*   **Positional Encoding:** Hierarchical encoding $\gamma(\cdot)$ mapping $\mathbb{R}^3 \to \mathbb{R}^{2(L+1) \times 3}$ [18457]. While the parent architecture specifies 63 features for $\mathbf{x}$ and 27 for $\mathbf{d}$, Source [S1] Figure 7 depicts an intermediate 96-dimensional representation for $\gamma(\mathbf{x})$, but the text explicitly specifies that the network uses 4 fully-connected layers with 256 channels [S1].
*   **Hidden State:** Vector of size 256 [S1].
*   **Concatenated Feature:** Vector of size $256 + 27 = 283$ [S1].

### Steps
1.  **Encode Position:** Compute $\mathbf{x}_{\text{enc}} = \gamma(\mathbf{x})$ [S1, 18457].
2.  **Shared Hidden Layers:** Pass $\mathbf{x}_{\text{enc}}$ through 4 fully-connected (FC) layers, each with 256 output channels and ReLU activation [S1].
    *   $h_0 = \text{ReLU}(\mathbf{x}_{\text{enc}} W_0 + \mathbf{b}_0)$
    *   $h_1 = \text{ReLU}(h_0 W_1 + \mathbf{b}_1)$
    *   $h_2 = \text{ReLU}(h_1 W_2 + \mathbf{b}_2)$
    *   $h_3 = \text{ReLU}(h_2 W_3 + \mathbf{b}_3)$ [S1].
3.  **Encode Direction:** Compute $\mathbf{d}_{\text{enc}} = \gamma(\mathbf{d})$ [S1, 18457].
4.  **Concatenate:** Append $\mathbf{d}_{\text{enc}}$ to the final hidden representation $h_3$ [S1].
    *   $\mathbf{v}_{\text{concat}} = \text{concat}(h_3, \mathbf{d}_{\text{enc}})$ [S1].
    *   Resulting dimension: $256 + 27 = 283$ [S1].
5.  **Project to RGB:** Pass $\mathbf{v}_{\text{concat}}$ through a final FC layer with 128 output channels [S1].
    *   $\mathbf{h}_{\text{out}} = \mathbf{v}_{\text{concat}} W_4 + \mathbf{b}_4$ [S1].
6.  **Activate:** Apply Sigmoid activation to $\mathbf{h}_{\text{out}}$ to produce RGB values [S1].
    *   $\mathbf{c} = \sigma_{\text{sigmoid}}(\mathbf{h}_{\text{out}})$ [S1].
    *   Output $\mathbf{c} \in [0, 1]^3$ [S1].

### Parameters
*   **Hidden Layer Size:** 256 channels for the 4 main hidden layers [S1].
*   **Output Layer Size:** 128 channels before the final activation [S1].
*   **Activation (Hidden):** ReLU [S1].
*   **Activation (Output):** Sigmoid [S1].
*   **Positional Encoding Frequencies:** $L_x=10$ for position, $L_d=4$ for direction [18457].

### Edge Cases and Pitfalls
*   **Precision:** The Sigmoid activation constrains output to $[0, 1]$; input normalization must align with this range to avoid saturation [S1].
*   **Density Prediction:** The source notes do not specify the density branch for this variant; implementations must infer it from the parent architecture [18457] or the source paper's Figure 7, which may differ from the canonical NeRF [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(p, max_freq):
    """Hierarchical positional encoding for scalar input p."""
    freq_bands = 2.0 ** np.arange(max_freq)
    return np.concatenate([np.sin(np.pi * freq_bands * p), np.cos(np.pi * freq_bands * p)])

def linear(x, W, b):
    """Fully connected layer: y = x @ W + b."""
    return x @ W + b

def relu(x):
    """Rectified Linear Unit activation."""
    return np.maximum(0, x)

def sigmoid(x):
    """Sigmoid activation."""
    return 1.0 / (1.0 + np.exp(-x))

def mip_nerf_rgb_d_forward(x, d, weights):
    """
    Forward pass for the Mip-NeRF RGB-D architecture.
    weights: dict containing W0, b0, W1, b1, W2, b2, W3, b3, W4, b4.
    """
    # 1. Encode inputs
    x_enc = positional_encoding(x, max_freq=10)  # 63 features per parent [18457]
    d_enc = positional_encoding(d, max_freq=4)   # 27 features per parent [18457]

    # 2. Shared Hidden Layers (4 layers, 256 channels, ReLU)
    h = relu(linear(x_enc, weights['W0'], weights['b0']))
    h = relu(linear(h, weights['W1'], weights['b1']))
    h = relu(linear(h, weights['W2'], weights['b2']))
    h = relu(linear(h, weights['W3'], weights['b3']))  # h is 256-dimensional [S1]

    # 3. Concatenate direction encoding
    v_concat = np.concatenate([h, d_enc], axis=-1)  # 283 dimensions [S1]

    # 4. Final Projection Layer (128 channels)
    h_out = linear(v_concat, weights['W4'], weights['b4'])

    # 5. Sigmoid Activation for RGB
    rgb = sigmoid(h_out)  # Output in [0, 1]^3 [S1]

    return rgb
```

## Subtopics

### Mip-NeRF 360 MLP Architecture
An extension of the Mip-NeRF architecture designed for unbounded scenes, using spherical harmonics for view encoding and a different positional encoding scheme. [Link](14098-mip-nerf-360-mlp-architecture.md)

### Lightning-NeRF Model Configuration
A configuration focused on speed and efficiency, often using hash grids or simplified MLPs for real-time rendering. [Link](18065-lightning-nerf-model-configuration.md)

## Operating characteristics
*   **Time and Memory Complexity:** The architecture is explicitly designed to be "smaller and more efficient" than the original NeRF, reducing memory footprint and compute costs [S1].
*   **Measured Performance:** Tested on noisy datasets and simulated depth images, maintaining reconstruction quality despite added Gaussian noise in inverse depth [S1].
*   **Scaling:** Efficiency gains scale with reduced hidden layer width and unified representation, lowering parameter count relative to the canonical dual-branch design [S1].
*   **Strengths and Limitations:** Strengths include computational efficiency and robustness to noisy depth measurements [S1]. Limitations include the lack of explicit density branch specifications in the source notes, requiring reliance on parent architecture defaults [S1, 18457].
*   **When to Use:** Suitable for depth-assisted neural rendering pipelines where computational efficiency and noise robustness are prioritized over the full capacity of the canonical NeRF [S1].

## Background
The Mip-NeRF Network Architecture was introduced in the context of "Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields" [S1]. It was developed to address the computational demands of neural radiance fields by providing a more efficient network structure compared to the original NeRF [S1]. The method leverages depth assistance and is designed to handle noisy depth measurements effectively [S1].

## Sources
[S1] Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields, https://zenodo.org/records/7945227, fetched 2026-10-26
