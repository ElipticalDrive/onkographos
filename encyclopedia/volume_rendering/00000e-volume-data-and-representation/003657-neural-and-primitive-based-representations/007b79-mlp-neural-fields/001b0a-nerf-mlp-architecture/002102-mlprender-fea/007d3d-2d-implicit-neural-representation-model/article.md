# 2D Implicit Neural Representation Model

Also called: 2D MLP for Image Representation

## Overview
A multi-layer perceptron (MLP) that maps encoded 2D spatial coordinates directly to RGB pixel values, trained to reconstruct a single 2D image [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor of 2D coordinates for pixels, shape $[N, 2]$, where $N$ is the number of pixels [S1, unofficial].
- Output: A tensor of RGB color values, shape $[N, 3]$, constrained to $[0, 1]$ by the final activation [S1, unofficial].

**Data Structures:**
The model comprises three fully connected linear layers and two activation functions [S1, unofficial].
- `layer_in`: Linear layer mapping the encoded input dimension to `filter_size` [S1, unofficial].
- `layer`: Linear layer mapping `filter_size` to `filter_size` [S1, unofficial].
- `layer_out`: Linear layer mapping `filter_size` to 3 for RGB channels [S1, unofficial].
- `relu`: Rectified Linear Unit activation applied after `layer_in` and `layer` [S1, unofficial].
- `sigmoid`: Sigmoid activation applied after `layer_out` [S1, unofficial].

**Parameters:**
- `filter_size`: Number of neurons in the hidden layers. Default: 128 [S1, unofficial].
- `num_frequencies`: Number of frequencies used in the positional encoding. Default: 6 [S1, unofficial].

**Positional Encoding:**
The input coordinates are processed using a positional encoding function that concatenates the original input with sine and cosine transformations at geometrically increasing frequencies [S1, unofficial].
Let $x$ be the input coordinate tensor of shape $[N, 2]$ [S1, unofficial]. The encoding $E(x)$ is computed as:
$$ E(x) = \text{concat}\left(x, \sin(2^0 \pi x), \cos(2^0 \pi x), \dots, \sin(2^{L-1} \pi x), \cos(2^{L-1} \pi x)\right) $$
where $L = \text{num\_frequencies}$ and the original input $x$ is included when `incl_input=True` (default) [S1, unofficial].
The resulting encoded input dimension is $(1 + 2 \cdot \text{num\_frequencies}) \cdot 2$ [S1, unofficial].

**Algorithm Steps:**
1. Apply positional encoding to the input coordinates to produce $x_{enc}$ [S1, unofficial].
2. Pass $x_{enc}$ through `layer_in` [S1, unofficial].
3. Apply ReLU activation to the output of `layer_in` [S1, unofficial].
4. Pass the result through `layer` [S1, unofficial].
5. Apply ReLU activation to the output of `layer` [S1, unofficial].
6. Pass the result through `layer_out` [S1, unofficial].
7. Apply Sigmoid activation to the output of `layer_out` to constrain values to $[0, 1]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

def positional_encoding(x, num_frequencies=6, incl_input=True):
    results = []
    if incl_input:
        results.append(x)
    for pow in range(num_frequencies):
        results.append(torch.sin(2**pow * np.pi * x))
        results.append(torch.cos(2**pow * np.pi * x))
    return torch.cat(results, dim=-1)

class Model2D(nn.Module):
    def __init__(self, filter_size=128, num_frequencies=6):
        super().__init__()
        input_dim = (1 + 2 * num_frequencies) * 2
        self.layer_in = nn.Linear(input_dim, filter_size)
        self.layer = nn.Linear(filter_size, filter_size)
        self.layer_out = nn.Linear(filter_size, 3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.layer_in(x))
        x = self.relu(self.layer(x))
        x = self.sigmoid(self.layer_out(x))
        return x
```

**Edge Cases and Pitfalls:**
- Coordinate normalization: The exact normalization range for input coordinates is not specified in the provided source code snippet [S1, unofficial].
- Precision: The source code loads images as `float32`, but does not discuss numerical stability requirements for the encoding [S1, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Suitable for reconstructing single 2D images [S1, unofficial].
- **Strengths and Limitations:** Not given in the sources [S1, unofficial].
- **When to use / When not to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from an unofficial GitHub repository that provides a reference implementation for mapping 2D coordinates to pixel values using positional encoding [S1, unofficial].

## Sources
[S1] christopherwun/NeRF-positional-encoding, https://github.com/christopherwun/NeRF-positional-encoding, fetched 2026-10-31 (unofficial)
