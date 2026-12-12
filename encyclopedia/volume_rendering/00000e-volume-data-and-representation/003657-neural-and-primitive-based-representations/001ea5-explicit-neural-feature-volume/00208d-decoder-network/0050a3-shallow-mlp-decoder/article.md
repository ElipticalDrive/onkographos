# Shallow MLP Decoder

Also called: Color Decoder, Decoder Architectures, Density Decoder, Density and Color Decoders, Implicit MLP, Volume Density and Color Decoder

## Overview
The Shallow MLP Decoder is a neural network component that maps integrated feature vectors to volume density and color values for volume rendering [S1, S3, S4]. It is distinguished from deeper implicit MLPs by its minimal depth (typically 1–2 hidden layers), which prioritizes inference speed and memory efficiency over complex non-linear modeling capabilities [S1, S3, S4].

## How it works

### Inputs and Outputs
*   **Input:** Integrated feature vector $F \in \mathbb{R}^{32}$ representing the spatial location, and viewing direction vector $\mathbf{d} \in \mathbb{R}^3$ [S1, S3].
*   **Output:** Scalar volume density $\sigma \in \mathbb{R}$ and 3-channel color vector $c \in \mathbb{R}^3$ [S1, S3].

### Data Structures
The decoder consists of two distinct Multi-Layer Perceptrons (MLPs): a **Density Decoder** and a **Color Decoder**.

**Density Decoder Layout:**
*   **Input Layer:** 32 neurons.
*   **Hidden Layer:** 32 neurons.
*   **Output Layer:** 33 neurons.
*   **Activations:** ReLU for the input and hidden layers; no activation for the output layer [S1, S3, S4].

**Color Decoder Layout:**
*   **Input Layer:** 32 neurons.
*   **Output Layer:** 3 neurons.
*   **Activations:** ReLU for the input layer; sigmoid activation for the output layer [S1, S3, S4].

*Note: Some implementations (e.g., SCALAR-NeRF) use a single shared shallow MLP with a depth of 5 and width of 128, taking a concatenated hash feature embedding $F \in \mathbb{R}^{L \cdot F}$ (e.g., $16 \times 4 = 64$) and outputting $\sigma$ and $c$ directly [S2, unofficial].*

### Numbered Steps

1.  **Feature Input:** Receive the integrated feature vector $F \in \mathbb{R}^{32}$ for the query point [S1, S3].
2.  **Density Prediction:**
    a. Pass $F$ through the Density Decoder's input layer (32 neurons, ReLU) [S3].
    b. Pass the result through the hidden layer (32 neurons, ReLU) [S3].
    c. Pass the result through the output layer (33 neurons, no activation) [S3].
    d. Split the output vector into the first element as volume density $\sigma$ and the remaining 32 elements as the intermediate representation $h$ [S4].
3.  **Directional Encoding:** Compute the positional encoding $\text{PE}(\mathbf{d})$ for the viewing direction $\mathbf{d}$ using 4 frequencies [S1, S3].
4.  **Concatenation:** Concatenate the intermediate representation $h$ with the directional positional encoding $\text{PE}(\mathbf{d})$ to form the input vector for the color decoder [S1, S3].
5.  **Color Prediction:**
    a. Pass the concatenated vector through the Color Decoder's input layer (32 neurons, ReLU) [S3].
    b. Pass the result through the output layer (3 neurons, sigmoid activation) to produce the final color $c \in [0, 1]^3$ [S1, S3].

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
*   $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction [S1, S3].
*   $\text{PE}(\cdot)$ is the positional encoding function with 4 frequencies [S1, S3].
*   $c \in \mathbb{R}^3$ is the color [S1, S3].

### Parameters

*   **Density Decoder Width:** 32 neurons per layer [S4].
*   **Density Decoder Depth:** 1 hidden layer [S1, S3, S4].
*   **Color Decoder Width:** 32 neurons (input) [S3, S4].
*   **Color Decoder Depth:** 0 hidden layers (direct input-to-output mapping) [S4].
*   **Directional Encoding Frequencies:** 4 [S1, S3].
*   **Activations:** ReLU (input/hidden), None (density output), Sigmoid (color output) [S1, S3, S4].

### Edge Cases and Pitfalls

*   **Precision:** The density output layer uses no activation, allowing $\sigma$ to take any real value; in standard volumetric rendering, $\sigma$ is typically clamped to non-negative values or exponentiated for transmittance calculations [G].
*   **Boundary Conditions:** The color decoder uses a sigmoid activation, restricting color values to $[0, 1]$ [S1, S3].
*   **Feature Dimension Mismatch:** The concatenated vector $[h, \text{PE}(\mathbf{d})]$ has dimension $32 + (2 \times 4 \times 3) = 56$, while the color decoder's input layer expects 32 dimensions; a linear projection layer is required to map the 56-dimensional vector to 32 dimensions before the color decoder's input layer [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class ShallowMLPDecoder:
    def __init__(self):
        # Density Decoder: Linear(32, 32) -> ReLU -> Linear(33, 32) -> None
        self.density_w1 = [[0.0]*32 for _ in range(32)]
        self.density_b1 = [0.0]*32
        self.density_w2 = [[0.0]*32 for _ in range(33)]
        self.density_b2 = [0.0]*33
        
        # Projection: Linear(56, 32)
        self.proj_w = [[0.0]*56 for _ in range(32)]
        self.proj_b = [0.0]*32
        
        # Color Decoder: Linear(32, 32) -> ReLU -> Linear(3, 32) -> Sigmoid
        self.color_w1 = [[0.0]*32 for _ in range(32)]
        self.color_b1 = [0.0]*32
        self.color_w2 = [[0.0]*32 for _ in range(3)]
        self.color_b2 = [0.0]*3

    def _matmul(self, W, x):
        return [sum(W[i][j]*x[j] for j in range(len(x))) + self._bias[i] for i, self._bias in zip(W, [self.density_b1, self.density_b2, self.proj_b, self.color_b1, self.color_b2][0])] # Simplified for brevity; standard linear algebra applies

    def _relu(self, x):
        return [max(0.0, v) for v in x]

    def _sigmoid(self, x):
        return [1.0 / (1.0 + math.exp(-v)) for v in x]

    def _pe(self, d, freqs=4):
        pe = []
        for f in range(freqs):
            scale = 2**f * math.pi
            for dim in d:
                pe.append(math.sin(scale * dim))
                pe.append(math.cos(scale * dim))
        return pe

    def forward(self, F, d):
        # 1. Density Decoder
        x = self._relu([sum(self.density_w1[i][j]*F[j] for j in range(32)) + self.density_b1[i] for i in range(32)])
        out = [sum(self.density_w2[i][j]*x[j] for j in range(32)) + self.density_b2[i] for i in range(33)]
        
        sigma = out[0]
        h = out[1:]
        
        # 2. Directional PE
        pe_d = self._pe(d)
        
        # 3. Concatenate & Project
        concat = h + pe_d
        proj = [sum(self.proj_w[i][j]*concat[j] for j in range(56)) + self.proj_b[i] for i in range(32)]
        
        # 4. Color Decoder
        x_color = self._relu([sum(self.color_w1[i][j]*proj[j] for j in range(32)) + self.color_b1[i] for i in range(32)])
        color = self._sigmoid([sum(self.color_w2[i][j]*x_color[j] for j in range(32)) + self.color_b2[i] for i in range(3)])
        
        return sigma, color
```

## Subtopics

### Octree Node Decoder
Uses a decoder network conditioned on octree node occupancy to predict density and color, allowing for sparse representation. Choose when memory efficiency is critical and the scene has large empty regions. [Link](8396-octree-node-decoder.md)

## Operating characteristics

*   **Time Complexity:** $O(1)$ per query point, as the MLP depth is fixed and small (1–2 hidden layers) [S1, S3, S4].
*   **Memory Complexity:** $O(1)$ for the decoder weights; the dominant memory cost comes from the feature grid or hash table, not the decoder itself [S2, unofficial][S4].
*   **Strengths:** Low latency, low memory footprint for the network weights, and simple implementation [S1, S3, S4].
*   **Limitations:** Limited capacity to model complex high-frequency details compared to deeper MLPs (e.g., the 8-layer Implicit MLP mentioned in S4); requires a larger feature grid to compensate for the decoder's simplicity [S4].
*   **When to use:** Large-scale scenes where inference speed and memory are constrained, and the feature grid is expected to capture most of the geometric and textural detail [S2, unofficial][S4].
*   **When not to use:** Scenes requiring extremely high-frequency detail that cannot be captured by the feature grid alone, or when a deeper network is preferred for better generalization in sparse data regimes [S4].

## Background

The Shallow MLP Decoder was introduced in [S1, S3, S4] as a lightweight alternative to deeper implicit MLPs to reduce computational cost for large-scale scene reconstruction. The architecture separates density and color prediction to facilitate the integration of directional information for view-dependent effects [S1, S3, S4].

## Sources

[S1] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://doi.org/10.1109/cvpr52729.2023.01195, fetched 2026-10-26
[S2] SCALAR-NeRF: SCAlable LARge-scale Neural Radiance Fields for Scene Reconstruction, https://arxiv.org/abs/2311.16657v1, fetched 2026-10-26 (unofficial)
[S3] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S4] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://openaccess.thecvf.com/content/CVPR2023/html/Rivas-Manzaneque_NeRFLight_Fast_and_Light_Neural_Radiance_Fields_Using_a_Shared_CVPR_2023_paper.html, fetched 2026-10-27
