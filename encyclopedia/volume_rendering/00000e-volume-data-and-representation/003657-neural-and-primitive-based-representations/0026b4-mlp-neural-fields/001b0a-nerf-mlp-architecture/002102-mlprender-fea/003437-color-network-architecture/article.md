# Color Network Architecture

Also called: Canonical Color Network, NeRF MLP, NeRFLight Architecture

## Overview
The Color Network Architecture is a Multi-Layer Perceptron (MLP) module that predicts color from input features, view directions, and positions using positional encoding applied to features and view direction, but not position [MLPRender_Fea](2414-mlprender-fea.md). It solves view-dependent appearance modeling by mapping high-dimensional concatenated vectors to a color output space [S2]. It differs from sibling methods by its specific structural choices, such as layer widths, activation functions like ReLU and Sigmoid, and optional intermediate feature concatenations [S1, S2, S4].

## How it works
The method takes input features representing a query point in space and a viewing direction, processes them through a series of fully connected layers with non-linear activations, and outputs a color vector [S2].

**Inputs and Outputs:**
*   **Inputs:** A concatenated vector of position encoding, view direction encoding, and a learned feature vector, with dimensions varying by variant (e.g., 33, 27, and 12 in [S2] or 63 in [S3, unofficial]) [S2][S3, unofficial].
*   **Output:** A vector of 3 values representing color [S2]. [S4] also specifies an output layer of 3 neurons.

**Data Structures:**
*   The network is defined as a sequence of linear transformations followed by activations [S3, unofficial].
*   Layer weights $W_l$ are matrices of shape $(d_{in}, d_{out})$ and biases $b_l$ are vectors of shape $(d_{out},)$ [S3, unofficial].
*   Weights are initialized from a normal distribution scaled by 0.1, and biases are initialized to zero [S3, unofficial].

**Parameters:**
*   **Hidden Dimension ($d_{hidden}$):** Commonly 256 [S1][S3, unofficial] or 128 [S2].
*   **Number of Layers ($L$):** Typically 4 hidden layers [S1] or 3 hidden layers [S2]. [S3, unofficial] uses 10 layers.
*   **Output Dimension:** 3 for color [S2].

**Algorithm:**
1.  **Initialize parameters:** Generate $L+1$ random keys. Create the first layer with weights shape $(input\_dim, hidden\_dim)$ and bias shape $(hidden\_dim,)$ [S3, unofficial].
2.  **Initialize intermediate hidden layers:** For $i$ from 1 to $layers-2$, create layers with weights shape $(hidden\_dim, hidden\_dim)$ and bias shape $(hidden\_dim,)$ [S3, unofficial].
3.  **Initialize output layer:** Create the final layer with weights shape $(hidden\_dim, output\_dim)$ and bias shape $(output\_dim,)$ [S3, unofficial].
4.  **Forward pass:** Initialize $h = x$. Iterate through all layers except the last one. For each layer, compute $h = h \cdot W + b$, then apply ReLU activation: $h = \text{ReLU}(h)$ [S3, unofficial].
5.  **Output computation:** For the last layer, compute $out = h \cdot W_{last} + b_{last}$ without applying ReLU [S3, unofficial]. Variants like [S2, S4] apply a sigmoid activation to constrain outputs to $[0, 1]$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def relu(x):
    return [max(0.0, val) for val in x]

def sigmoid(x):
    return [1.0 / (1.0 + math.exp(-val)) for val in x]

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
*   **Positional Encoding:** The base formulation [S3, unofficial] uses a fixed input dimension of 63 (likely positional encoding output), while variants like [S2] explicitly use 33-dim position and 27-dim view direction encodings [S2][S3, unofficial].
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
Subsequent works have adapted this architecture for specific needs, such as dynamic scenes with deformation networks [S2], articulated humans in canonical space [S1], and efficient rendering with shared feature grids [S4].

## Sources
[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S2] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S3] mdmubarak/OctaNeRF, https://github.com/mdmubarak/OctaNeRF, fetched 2026-10-27 (unofficial)
[S4] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S5] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S6] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
