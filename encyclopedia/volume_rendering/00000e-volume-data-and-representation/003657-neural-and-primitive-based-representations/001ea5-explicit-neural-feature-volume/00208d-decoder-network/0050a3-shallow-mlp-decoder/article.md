# Shallow MLP Decoder

Also called: Color Decoder, Decoder Architectures, Density Decoder, Density and Color Decoders, Implicit MLP, Volume Density and Color Decoder

## Overview
The Shallow MLP Decoder is a neural network component that maps integrated feature vectors to volume density and color values for volume rendering [S1, S3, S4]. It consists of two small MLPs that map integrated features and viewing directions to volume density and color, respectively [S1]. It separates density and color prediction to facilitate the integration of directional information for view-dependent effects [S1, S3, S4].

## How it works

### Inputs and Outputs
*   **Input:** Integrated feature vector $F \in \mathbb{R}^{32}$ [S1, S3].
*   **Output:** Scalar volume density $\sigma \in \mathbb{R}$ and 3-channel color vector $c$ [S1, S3][S2, unofficial].

### Data Structures
The decoder consists of two distinct Multi-Layer Perceptrons (MLPs): a **Density Decoder** and a **Color Decoder**.

**Density Decoder Layout:**
*   **Input Layer:** 32 neurons.
*   **Hidden Layer:** 32 neurons.
*   **Output Layer:** 33 neurons.
*   **Activations:** ReLU for the hidden layer; no activation for the output layer [S1, S3, S4].

**Color Decoder Layout:**
*   **Input Layer:** 32 neurons.
*   **Output Layer:** 3 neurons.
*   **Activations:** ReLU for the hidden layer; sigmoid activation for the output layer [S1, S3, S4].

*Note: Some implementations (e.g., SCALAR-NeRF) use a single shared shallow MLP with a depth of 5 and width of 128, taking a concatenated hash feature embedding $F \in \mathbb{R}^{L \cdot F}$ (e.g., $16 \times 4 = 64$) and outputting $\sigma$ and $c$ directly [S2, unofficial].*

### Numbered Steps

1.  **Feature Input:** Receive the integrated feature vector $F \in \mathbb{R}^{32}$ [S1, S3].
2.  **Density Prediction:**
    a. Pass $F$ through the Density Decoder's input layer [S3].
    b. Pass the result through the hidden layer (32 neurons, ReLU) [S3].
    c. Pass the result through the output layer (33 neurons, no activation) to produce density $\sigma$ and intermediate representation $h$ [S1, S3, S4].
3.  **Directional Encoding:** Compute the positional encoding $\text{PE}(\mathbf{d})$ for the viewing direction $\mathbf{d}$ using 4 frequencies [S1, S3].
4.  **Concatenation:** Concatenate the intermediate representation $h$ with the directional positional encoding $\text{PE}(\mathbf{d})$ to form the input vector for the color decoder [S1, S3].
5.  **Color Prediction:**
    a. Pass the concatenated vector through the Color Decoder's input layer (32 neurons, ReLU) [S3].
    b. Pass the result through the output layer (3 neurons, sigmoid activation) to produce the final color $c$ [S1, S3].

### Formulas

The density decoder function $D(\cdot)$ and color decoder function $C(\cdot)$ are defined as:

$$
\sigma, h = D(F)
$$

$$
c = C(\text{concat}(h, \text{PE}(\mathbf{d})))
$$

Where:
*   $F \in \mathbb{R}^{32}$ is the integrated feature [S1, S3].
*   $\sigma \in \mathbb{R}$ is the volume density [S1, S3].
*   $h \in \mathbb{R}^{32}$ is the intermediate representation [S1, S3].
*   $\mathbf{d}$ is the viewing direction [S1, S3].
*   $\text{PE}(\cdot)$ is the positional encoding function with 4 frequencies [S1, S3].
*   $c$ is the 3-channel color output [S1, S3].

### Parameters

*   **Density Decoder Width:** 32 neurons per layer [S4].
*   **Density Decoder Depth:** 1 hidden layer [S1, S3, S4].
*   **Color Decoder Width:** 32 neurons (input) [S3, S4].
*   **Color Decoder Depth:** 0 hidden layers (direct input-to-output mapping) [S4].
*   **Directional Encoding Frequencies:** 4 [S1, S3].
*   **Activations:** ReLU (hidden layers), None (density output), Sigmoid (color output) [S1, S3, S4].

### Edge Cases and Pitfalls

*   **Precision:** The density output layer uses no activation, allowing $\sigma$ to take any real value; in standard volumetric rendering, $\sigma$ is typically clamped to non-negative values or exponentiated for transmittance calculations [G].
*   **Boundary Conditions:** The color decoder uses a sigmoid activation, restricting color values to $[0, 1]$ [S1, S3].
*   **Feature Dimension Mismatch:** The concatenated vector $[h, \text{PE}(\mathbf{d})]$ has dimension $32 + (2 \times 4 \times 3) = 56$, while the color decoder's input layer expects 32 dimensions; a linear projection layer is required to map the 56-dimensional vector to 32 dimensions before the color decoder's input layer [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def linear(W, b, x):
    return [sum(W[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(b))]

def relu(x):
    return [max(0.0, v) for v in x]

def sigmoid(x):
    return [1.0 / (1.0 + math.exp(-v)) for v in x]

def positional_encoding(d, freqs=4):
    pe = []
    for f in range(freqs):
        scale = 2**f * math.pi
        for dim in d:
            pe.append(math.sin(scale * dim))
            pe.append(math.cos(scale * dim))
    return pe

class ShallowMLPDecoder:
    def __init__(self):
        # Density Decoder: Linear(32, 32) -> ReLU -> Linear(33, 32) -> None
        self.density_w1 = [[0.0]*32 for _ in range(32)]
        self.density_b1 = [0.0]*32
        self.density_w2 = [[0.0]*32 for _ in range(33)]
        self.density_b2 = [0.0]*33
        
        # Linear projection from 56 to 32 dimensions [G]
        self.proj_w = [[0.0]*56 for _ in range(32)]
        self.proj_b = [0.0]*32
        
        # Color Decoder: Linear(32, 32) -> ReLU -> Linear(3, 32) -> Sigmoid
        self.color_w1 = [[0.0]*32 for _ in range(32)]
        self.color_b1 = [0.0]*32
        self.color_w2 = [[0.0]*32 for _ in range(3)]
        self.color_b2 = [0.0]*3

    def forward(self, F, d):
        # 1. Density Decoder
        x = relu(linear(self.density_w1, self.density_b1, F))
        out = linear(self.density_w2, self.density_b2, x)
        
        sigma = out[0]
        h = out[1:]
        
        # 2. Directional PE
        pe_d = positional_encoding(d, freqs=4)
        
        # 3. Concatenate & Project
        concat = h + pe_d
        proj = linear(self.proj_w, self.proj_b, concat)
        
        # 4. Color Decoder
        x_color = relu(linear(self.color_w1, self.color_b1, proj))
        color = sigmoid(linear(self.color_w2, self.color_b2, x_color))
        
        return sigma, color
```

## Subtopics

### Octree Node Decoder
Uses a decoder network conditioned on octree node occupancy to predict density and color, allowing for sparse representation. Choose when memory efficiency is critical and the scene has large empty regions. [Link](8396-octree-node-decoder.md)

## Operating characteristics
Query time is constant per point due to the fixed shallow depth [S1, S3, S4]. Memory usage is dominated by the feature grid rather than the decoder weights [S2, unofficial].

## Background
The architecture separates density and color prediction into two small MLPs to efficiently integrate directional information for view-dependent rendering [S1, S3, S4]. It is evaluated alongside a deeper implicit MLP (eight hidden layers of 512 neurons) as a baseline for comparison [S4].

## Sources

[S1] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://doi.org/10.1109/cvpr52729.2023.01195, fetched 2026-10-26
[S2] SCALAR-NeRF: SCAlable LARge-scale Neural Radiance Fields for Scene Reconstruction, https://arxiv.org/abs/2311.16657v1, fetched 2026-10-26 (unofficial)
[S3] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S4] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://openaccess.thecvf.com/content/CVPR2023/html/Rivas-Manzaneque_NeRFLight_Fast_and_Light_Neural_Radiance_Fields_Using_a_Shared_CVPR_2023_paper.html, fetched 2026-10-27
