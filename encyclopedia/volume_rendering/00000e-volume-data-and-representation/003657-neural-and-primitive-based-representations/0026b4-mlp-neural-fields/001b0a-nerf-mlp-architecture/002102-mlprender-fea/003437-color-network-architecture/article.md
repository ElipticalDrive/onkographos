# Color Network Architecture

Also called: Canonical Color Network, NeRF MLP, NeRFLight Architecture

## Overview
The Color Network Architecture is a Multi-Layer Perceptron (MLP) module that predicts the radiance (RGB color) of a scene point given its spatial position, viewing direction, and learned feature representations [S2]. It solves the problem of view-dependent appearance modeling by mapping high-dimensional input vectors to color space, typically applying positional encoding to position and view direction while leaving raw position or other features unencoded depending on the specific variant [S2][S3, unofficial]. It differs from sibling methods by its specific structural choices, such as the omission of positional encoding for position in the base NeRF MLP [S3, unofficial] or the use of specific layer widths and activation functions like ReLU and Sigmoid [S2, S4].

## How it works
The method takes input features representing a query point in space and a viewing direction, processes them through a series of fully connected layers with non-linear activations, and outputs a color vector [S2].

**Inputs and Outputs:**
*   **Inputs:** A concatenated vector containing positional encoding of 3D position $\gamma(p)$ [S2][S3, unofficial], positional encoding of viewing direction $\gamma(v)$ [S2][S3, unofficial], and a learned feature vector $f$ [S1, S2][S3, unofficial]. Optional context vectors like per-image latent embeddings may also be included [S1, S6].
*   **Output:** A vector of size 3 representing RGB color values [S2, S4].

**Data Structures:**
*   The network is defined as a sequence of linear transformations followed by activations [S3, unofficial].
*   Layer weights $W_l$ are matrices of shape $(d_{in}, d_{out})$ and biases $b_l$ are vectors of shape $(d_{out},)$ [S3, unofficial].
*   Weights are initialized from a normal distribution scaled by 0.1, and biases are initialized to zero [S3, unofficial].

**Parameters:**
*   **Hidden Dimension ($d_{hidden}$):** Commonly 256 [S1][S3, unofficial] or 128 [S2].
*   **Number of Layers ($L$):** Typically 4 hidden layers [S1] or 3 hidden layers [S2].
*   **Input Dimensions:** Vary by variant; for example, [S2] uses position (33 dims), view direction (27 dims), and feature (12 dims), while [S3, unofficial] uses an input dimension of 63.
*   **Output Dimension:** 3 for RGB [S2, S4].

**Algorithm:**
1.  **Input Concatenation:** Concatenate the positional encodings of position and view direction with the feature vector $f$ to form the input vector $x$ [S2][S3, unofficial].
2.  **Hidden Layers:** Iterate through $L-1$ hidden layers. For each layer $i$, compute $h_i = \text{ReLU}(h_{i-1} W_i + b_i)$, where $h_0 = x$ [S2][S3, unofficial]. In the Canonical Color Network variant, the input is concatenated with the activations of the third layer before being fed into the fourth layer [S1].
3.  **Output Layer:** Compute the final color prediction $c = h_{L-1} W_L + b_L$ [S3, unofficial]. Apply a sigmoid activation to constrain outputs to valid RGB ranges [S2, S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def relu(x):
    return [max(0.0, val) for val in x]

def sigmoid(x):
    return [1.0 / (1.0 + __import__('math').exp(-val)) for val in x]

def color_network_forward(x, layers, apply_sigmoid=False):
    """
    Forward pass for the Color Network Architecture.
    
    Args:
        x: Input vector (concatenated position encoding, view direction encoding, features).
        layers: List of dictionaries, each containing 'W' (weight matrix) and 'b' (bias vector).
        apply_sigmoid: Whether to apply sigmoid activation to the final output [S2, S4].
        
    Returns:
        Output color vector.
    """
    h = x
    num_layers = len(layers)
    for i in range(num_layers - 1):
        W = layers[i]['W']
        b = layers[i]['b']
        h = [sum(h[j] * W[j][k] for j in range(len(h))) + b[k] for k in range(len(b))]
        h = relu(h)
    W_last = layers[-1]['W']
    b_last = layers[-1]['b']
    out = [sum(h[j] * W_last[j][k] for j in range(len(h))) + b_last[k] for k in range(len(b_last))]
    if apply_sigmoid:
        out = sigmoid(out)
    return out

def initialize_network(input_dim, hidden_dim, num_hidden_layers, output_dim):
    """
    Initialize the network parameters as described in [S3, unofficial].
    """
    layers = []
    W1 = [[random.gauss(0, 0.1) for _ in range(hidden_dim)] for _ in range(input_dim)]
    b1 = [0.0 for _ in range(hidden_dim)]
    layers.append({'W': W1, 'b': b1})
    for _ in range(num_hidden_layers - 1):
        W = [[random.gauss(0, 0.1) for _ in range(hidden_dim)] for _ in range(hidden_dim)]
        b = [0.0 for _ in range(hidden_dim)]
        layers.append({'W': W, 'b': b})
    W_out = [[random.gauss(0, 0.1) for _ in range(output_dim)] for _ in range(hidden_dim)]
    b_out = [0.0 for _ in range(output_dim)]
    layers.append({'W': W_out, 'b': b_out})
    return layers
```

**Edge Cases and Pitfalls:**
*   **Activation Choice:** Using ReLU on the final layer can produce negative colors, which are invalid for RGB; Sigmoid is used in [S2, S4] to constrain output to $[0, 1]$.
*   **Positional Encoding:** The base NeRF MLP [S3, unofficial] does not apply positional encoding to the raw position input in the same way as view direction, or may rely on the feature grid for spatial information, whereas variants like [S2] explicitly encode position.
*   **Feature Concatenation:** In [S1], the architecture modifies the standard flow by concatenating intermediate activations, which must be handled carefully to maintain dimension consistency.

## Subtopics

### [Neural Textures Architecture](9534-neural-textures-architecture.md)
Neural Textures Architecture extends traditional 2D RGB texture maps into high-dimensional Neural Feature Maps associated with an explicit 3D mesh model to achieve view synthesis. Unlike implicit neural fields that optimize volumetric properties directly in 3D space, this method maps features to a simple 3D proxy surface, sampling them via the standard graphics pipeline to produce features that are decoded into an image. This approach produces standard physically based textures compatible with traditional renderers, distinguishing it from purely implicit neural field representations.

### [Intrinsic Color Decomposition Network](9940-intrinsic-color-decomposition-network.md)
The Intrinsic Color Decomposition Network disentangles color-shape ambiguities by predicting separate albedo (view-invariant) and shading (view-dependent) components, which are summed to produce the final color. Unlike standard NeRF architectures that use a single view-dependent MLP for color, this method improves extrapolation performance in novel view synthesis by allowing the view-independent factor to provide reasonable predictions when facing large viewing direction shifts.

### [Decomposition Network](12532-decomposition-network.md)
The Decomposition Network is an MLP-based architecture that optimizes material parameters (diffuse color, roughness) alongside color reconstruction from multi-view images. It distinguishes itself from standard NeRF architectures by explicitly targeting physically-based rendering parameters and employing a specialized fading loss schedule to stabilize normal estimation and BRDF fitting during early training.

### [Squeeze-and-Excitation Module](14050-squeeze-and-excitation-module.md)
The Squeeze-and-Excitation (SE) Module is a channel attention mechanism that dynamically weights features for an MLP by suppressing redundant features and highlighting important information. In Mixer-NeRF, it is placed between the sampling layer and the inference layer to directly affect the prediction of density and color, aiding detail restoration and color accuracy in complex scenes. It builds on [Color Network Architecture](7200-color-network-architecture.md) by adding explicit inter-channel dependency modeling to the feature pipeline.

### [CrfModel](14213-crfmodel.md)
The CrfModel is a color network component that applies independent, learned transformations to each RGB channel of an input color vector. It processes the three color channels separately rather than jointly.

### EC-deep
EC-deep is an alternative model for comparison against RenderNet [S5, unofficial]. It processes lighting and pose parameters by feeding each through a fully-connected layer to map them to a 512-dimensional vector [S5, unofficial]. These two vectors are concatenated to form a latent vector, which is then fed through 2 fully-connected layers to map to a 1024-dimensional vector, and another FC layer to an $(8 \cdot 8 \cdot 512)$-dimensional vector [S5, unofficial]. The output is reshaped into a tensor of size $8 \times 8 \times 512$ before being fed to a decoder where each non-strided convolution in the base EC model is replaced with two 2D residual blocks [S5, unofficial].

### Per-Image Latent Embedding
An addition to the color network using per-image latent embeddings to model exposure variation across frames in datasets with wild capture conditions [S6]. This variant helps reduce floating objects and improves results by accounting for lighting and exposure differences between images [S6].

## Operating characteristics
The architecture is lightweight compared to large CNNs [S2, S4]. It can suffer from blurriness if trained with mean squared error loss [S5, unofficial].

## Background
The Color Network Architecture is based on MLP radiance field modeling [S3, unofficial], which introduced the use of MLPs for implicit scene representation. Subsequent works have adapted this architecture for specific needs, such as dynamic scenes [S2], articulated humans [S1], and efficient rendering [S4]. The specific variants listed in Subtopics represent extensions to handle complex lighting, material decomposition, and explicit geometry [S1, S2, S4].

## Sources
[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S2] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S3] mdmubarak/OctaNeRF, https://github.com/mdmubarak/OctaNeRF, fetched 2026-10-27 (unofficial)
[S4] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S5] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S6] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
