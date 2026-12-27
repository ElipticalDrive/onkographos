# NeRF Network Architecture
Also called: NeRF Architecture
## Overview
This article describes two neural network architectures for volume rendering: a ResNet-based variant for multi-view inputs [S1] and a hash-grid encoder variant for efficient single-view or general inference [S2]. Both map spatial coordinates and viewing directions to volume density and color using learned feature representations [G]. The ResNet variant aggregates features from an arbitrary number of source views via average pooling [S1]. The hash-grid variant uses a multi-resolution hash table and a residual MLP to predict outputs directly from hashed features [S2].
## How it works
### Inputs and Outputs
**ResNet Variant [S1]:**
*   **Inputs:** Spatial coordinates $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in \mathbb{R}^3$, and a set of source view features aggregated from $V$ input images [S1].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1].

**Hash-Grid Variant [S2]:**
*   **Inputs:** Spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in \mathbb{R}^3$ [S2].
*   **Outputs:** Volume density $\sigma \in \mathbb{R}$ and RGB color $\mathbf{c} \in \mathbb{R}^3$ [S2].

### Data Structures
**ResNet Feature Aggregation [S1]:**
*   **Source View Features:** For each source view, features are extracted using a CNN, upsampled to resolutions $H/2 \times W/2$, $H/4 \times W/4$, etc., and concatenated [S1].
*   **Aggregated Feature:** After processing through the first three ResNet blocks, features from all $V$ views are averaged to produce a single view-invariant feature vector [S1].

**Hash Grid [S2]:**
*   **Hash Table:** A hash map storing feature vectors [S2].
*   **Levels:** 16 levels of resolution [S2].
*   **Resolution:** Coarse resolution $R_{min} = 16$, finest resolution $R_{max} = 2048$ [S2].
*   **Feature Dimension:** 2 dimensions per entry [S2].
*   **Hash Function:** Standard open-addressing hash map with linear probing [G].

### Network Layout and Steps
**ResNet Variant [S1]:**
1.  **Positional Encoding:** Input coordinates $\mathbf{x}$ and direction $\mathbf{d}$ are encoded using hierarchical positional encoding with 6 exponentially increasing frequencies [S1].
2.  **Feature Extraction:** The encoded position is passed through a fully-connected ResNet [S1].
3.  **ResNet Blocks:** The network consists of 5 ResNet blocks with a width of 512 [S1]. Each linear layer is followed by a ReLU activation [S1].
4.  **View Aggregation:** After Block 3, features from all source views are aggregated using average pooling to enable arbitrary numbers of input views [S1].
5.  **Output Prediction:** The aggregated features pass through the remaining ResNet blocks (Block 4 and 5) to predict density and color [S1].

**Hash-Grid Variant [S2]:**
1.  **Hash Encoding:** The spatial coordinate $\mathbf{x}$ is hashed into the grid at multiple resolutions [S2]. Features from all active levels are concatenated [S2].
2.  **MLP Processing:** The concatenated hash features are passed to an MLP [S2].
3.  **MLP Structure:** The MLP consists of 4 fully-connected layers with residual connections [S2].
4.  **Activation:** SiLU (Sigmoid Linear Unit) activations are used between layers [S2].
5.  **Output Layer:** The final layer outputs 4 channels: 3 for RGB color and 1 for volume density [S2].
6.  **Density Activation:** A Sigmoid activation is applied to the density output before volumetric rendering [S2].
7.  **Background Module:** A separate module conditions on the ray direction $\mathbf{d}$ using 3 fully-connected layers to model the background scene [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return [max(0.0, v) for v in x]

def silu(x):
    return [v / (1.0 + math.exp(-v)) for v in x]

def sigmoid(x):
    return [1.0 / (1.0 + math.exp(-v)) for v in x]

def linear(x, W, b=None):
    return [sum(a * w for a, w in zip(x, W[i])) + (b[i] if b else 0.0) for i in range(len(W))]

class ResNetBlock:
    def __init__(self, dim):
        self.W1 = [[0.0] * dim for _ in range(dim)]
        self.W2 = [[0.0] * dim for _ in range(dim)]
        self.b1 = [0.0] * dim
        self.b2 = [0.0] * dim

    def forward(self, x):
        out = relu(linear(x, self.W1, self.b1))
        out = relu(linear(out, self.W2, self.b2))
        return [a + b for a, b in zip(out, x)]

class ResNetNeRF:
    def __init__(self, hidden_dim=512, num_blocks=5):
        self.blocks = [ResNetBlock(hidden_dim) for _ in range(num_blocks)]
        self.W_sigma = [[0.0] * 1 for _ in range(hidden_dim)]
        self.W_color = [[0.0] * 3 for _ in range(hidden_dim)]

    def forward(self, x, d, view_features):
        h = view_features
        for i in range(3):
            h = self.blocks[i].forward(h)
        h_agg = [[sum(col) / len(col) for col in zip(*h)]]
        for i in range(3, 5):
            h_agg = self.blocks[i].forward(h_agg)
        sigma = linear(h_agg, self.W_sigma)
        color = linear(h_agg, self.W_color)
        return sigma, color

class HashGridNeRF:
    def __init__(self, num_levels=16, min_res=16, max_res=2048, feature_dim=2, mlp_layers=4):
        self.num_levels = num_levels
        self.min_res = min_res
        self.max_res = max_res
        self.feature_dim = feature_dim
        self.tables = [[None] * (2**i) for i in range(num_levels)]
        self.mlp_W = [[[0.0] * 256 for _ in range(num_levels * feature_dim)] for _ in range(mlp_layers)]
        self.mlp_b = [[0.0] * 256 for _ in range(mlp_layers)]
        self.out_W = [[0.0] * 4 for _ in range(256)]
        self.bg_W = [[[0.0] * 256 for _ in range(3)] for _ in range(3)]
        self.bg_out_W = [[0.0] * 3 for _ in range(256)]

    def forward(self, x, d):
        features = []
        for l in range(self.num_levels):
            scale = self.min_res * (self.max_res / self.min_res) ** (l / (self.num_levels - 1))
            coords = [v * scale + 0.5 for v in x]
            indices = [int(math.floor(v)) % (2**l) for v in coords]
            # [G] Hash function maps 3D coords to table index; sources do not specify exact hashing scheme
            feats = self.tables[l][indices[0]]
            features.append(feats)
        h = [sum(f) for f in zip(*features)]
        for i in range(mlp_layers):
            h = silu(linear(h, self.mlp_W[i], self.mlp_b[i]))
            if i > 0:
                h = [a + b for a, b in zip(h, h_prev)]
            h_prev = h
        out = linear(h, self.out_W)
        color = out[:3]
        sigma = out[3:]
        sigma = sigmoid(sigma)
        bg_h = d
        for i in range(3):
            bg_h = relu(linear(bg_h, self.bg_W[i]))
        bg_color = linear(bg_h, self.bg_out_W)
        return sigma, color, bg_color
```

### Parameters
*   **ResNet Width:** 512 [S1].
*   **ResNet Blocks:** 5 [S1].
*   **Hash Levels:** 16 [S2].
*   **Hash Resolution:** Min 16, Max 2048 [S2].
*   **Hash Feature Dim:** 2 [S2].
*   **MLP Layers:** 4 [S2].
*   **MLP Activation:** SiLU [S2].
*   **Density Activation:** Sigmoid [S2].
*   **Learning Rate:** $10^{-4}$ [S1].
*   **Batch Size:** 4 instances, 128 rays [S1].

### Edge Cases and Pitfalls
*   **View Aggregation:** The ResNet variant requires consistent feature extraction across views; missing views or significant viewpoint changes may degrade performance if not handled by the pooling mechanism [S1].
*   **Hash Collisions:** Potential hash collisions are not given in the sources [S2].
*   **Background Modeling:** Training strategy for the background module (joint vs. separate) is not given in the sources [S2].
## Operating characteristics
*   **ResNet Variant [S1]:**
    *   **Time Complexity:** Not given in the sources [S1].
    *   **Memory Complexity:** Not given in the sources [S1].
    *   **Performance:** High quality on synthetic datasets with multiple views [S1].
    *   **Strengths:** Handles arbitrary number of views [S1].
    *   **Limitations:** Computationally expensive, not tuned extensively [S1].
*   **Hash-Grid Variant [S2]:**
    *   **Time Complexity:** Not given in the sources [S2].
    *   **Memory Complexity:** Not given in the sources [S2].
    *   **Performance:** Not given in the sources [S2].
    *   **Strengths:** Efficient, scalable to large scenes [S2].
    *   **Limitations:** Not given in the sources [S2].
## Background
*   **ResNet Variant:** Introduced in pixelNeRF [S1] to enable multi-view NeRF by aggregating features from multiple source images.
*   **Hash-Grid Variant:** Introduced in Instant-NGP [S2] (referenced as torchngp) to accelerate NeRF training and inference using hash-encoded feature grids.
## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
