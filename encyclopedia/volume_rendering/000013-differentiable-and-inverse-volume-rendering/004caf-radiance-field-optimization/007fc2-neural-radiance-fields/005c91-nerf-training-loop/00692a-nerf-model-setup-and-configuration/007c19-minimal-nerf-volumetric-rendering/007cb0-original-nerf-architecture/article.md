# Original NeRF Architecture

Also called: Customed_NeRF (4 Layers), Deep NeRF

## Overview
The Original NeRF Architecture is a deep neural network model used within the NeRF framework to represent a 3D scene as a continuous volumetric function mapping 5D coordinates (3D position and 2D viewing direction) to volume density and RGB color [S1, unofficial]. It solves the problem of implicit scene representation by learning a high-dimensional function that can be rendered via differentiable volume rendering [S1, unofficial]. It is distinguished from lighter variants like Tiny_NeRF by its deeper network structure (4 hidden layers vs. 2) and higher-dimensional positional encodings, which allows for modeling more complex scenes at the cost of significantly higher memory and computational requirements [S1, unofficial].

## How it works
The model processes spatial and directional information through a sequence of linear blocks with skip connections, using positional encoding to map low-dimensional coordinates into a higher-dimensional space [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   $x \in \mathbb{R}^3$: 3D spatial coordinates $(x, y, z)$ [S1, unofficial].
    *   $d \in \mathbb{R}^3$: 2D viewing direction vector (normalized) [S1, unofficial].
*   **Outputs**:
    *   $\sigma \in \mathbb{R}$: Volume density (opacity coefficient) [S1, unofficial].
    *   $c \in \mathbb{R}^3$: RGB color values [S1, unofficial].

### Parameters
*   `pos_encd_dim`: Dimensionality of the positional encoding basis. Default value is 10 [S1, unofficial].
*   `num_of_hidden_nodes`: Number of neurons in the hidden layers. Default value is 128 [S1, unofficial].
*   `dir_dim`: Dimensionality of the directional encoding. In the standard implementation, this matches `pos_encd_dim` (10) [S1, unofficial].

### Data Structures and Layout
**1. Positional Encoding**
Both position $x$ and direction $d$ are transformed using positional encoding [S1, unofficial]. For a coordinate $v \in \mathbb{R}^3$ and encoding dimension $D$, the encoding $PE(v)$ is a vector of size $6D$ [G]. It consists of the original coordinates concatenated with sine and cosine functions at different frequencies:
$$ PE(v) = [v, \sin(2^0 \pi v), \cos(2^0 \pi v), \dots, \sin(2^{D-1} \pi v), \cos(2^{D-1} \pi v)] $$
The total dimension of the encoded position $pos\_x$ is $3 + 6 \cdot pos\_encd\_dim$ [S1, unofficial].
The total dimension of the encoded direction $pos\_dir$ is $6 \cdot dir\_dim$ [S1, unofficial].

**2. Network Architecture**
The network is composed of four main linear blocks (Box1, Box2, Box3, Box4) with specific skip connections [S1, unofficial].

*   **Box1 (Position Encoder)**:
    *   **Input**: Concatenation of raw position $x$ and positional encoding of position $pos\_x$. Dimension: $3 + 6 \cdot pos\_encd\_dim$ [S1, unofficial].
    *   **Layers**: 4 sequential linear layers [S1, unofficial].
    *   **Activation**: ReLU after each layer [S1, unofficial].
    *   **Output Size**: `num_of_hidden_nodes` (128) [S1, unofficial].
    *   **Output**: $h_1$ (session1) [S1, unofficial].

*   **Box2 (Position Processor)**:
    *   **Input**: Concatenation of $h_1$ and the full positional input $pos\_x$ (raw + PE). Dimension: `num_of_hidden_nodes` + $3 + 6 \cdot pos\_encd\_dim$ [S1, unofficial].
    *   **Layers**: 1 linear layer [S1, unofficial].
    *   **Output Size**: `num_of_hidden_nodes` (128) [S1, unofficial].
    *   **Output**: $h_2$ (session2) [S1, unofficial].

*   **Density Head**:
    *   **Input**: $h_2$ [S1, unofficial].
    *   **Layer**: Linear layer from `num_of_hidden_nodes` to 1 [S1, unofficial].
    *   **Activation**: ReLU [S1, unofficial].
    *   **Output**: $\sigma$ (density) [S1, unofficial].

*   **Box3 (Direction Processor)**:
    *   **Input**: Concatenation of $h_2$ and positional encoding of direction $pos\_dir$. Dimension: `num_of_hidden_nodes` + $6 \cdot dir\_dim$ [S1, unofficial].
    *   **Layers**: 1 linear layer [S1, unofficial].
    *   **Output Size**: `num_of_hidden_nodes` // 2 (64) [S1, unofficial].
    *   **Output**: $h_3$ (session3) [S1, unofficial].

*   **RGB Head (Box4)**:
    *   **Input**: $h_3$ [S1, unofficial].
    *   **Layer**: Linear layer from `num_of_hidden_nodes` // 2 to 3 [S1, unofficial].
    *   **Activation**: Sigmoid [S1, unofficial].
    *   **Output**: $c$ (RGB color) [S1, unofficial].

### Steps
1. Compute positional encoding for position coordinates ($pos\_x$) and direction vectors ($pos\_dir$) [S1, unofficial].
2. Concatenate raw position with $pos\_x$ [S1, unofficial].
3. Pass through Box1 to get session1 ($h_1$) [S1, unofficial].
4. Concatenate session1 with $pos\_x$ and pass through Box2 to get session2 ($h_2$) [S1, unofficial].
5. Compute density ($\sigma$) from session2 via density head [S1, unofficial].
6. Concatenate session2 with $pos\_dir$ and pass through Box3 to get session3 ($h_3$) [S1, unofficial].
7. Compute RGB from session3 via Box4 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def positional_encoding(x, pos_encd_dim):
    """Applies positional encoding to input x.
    x shape: (..., 3)
    Returns shape: (..., 3 + pos_encd_dim * 6)
    """
    scales = torch.tensor([2**i for i in range(pos_encd_dim)], dtype=x.dtype, device=x.device)
    scaled_x = x.unsqueeze(-1) * scales.unsqueeze(0).unsqueeze(0)
    sin_vals = torch.sin(scaled_x)
    cos_vals = torch.cos(scaled_x)
    pe = torch.cat([x, sin_vals.flatten(start_dim=-2), cos_vals.flatten(start_dim=-2)], dim=-1)
    return pe

def linear(x, W, b):
    """Standard linear transformation: y = x @ W + b"""
    return x @ W + b

def relu(x):
    return torch.clamp(x, min=0.0)

def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

class OriginalNeRF:
    def __init__(self, pos_encd_dim=10, num_of_hidden_nodes=128):
        self.pos_encd_dim = pos_encd_dim
        self.num_of_hidden_nodes = num_of_hidden_nodes
        self.pos_input_dim = 3 + pos_encd_dim * 6
        self.dir_input_dim = pos_encd_dim * 6
        
        # Initialize weights and biases (random or zero initialization not specified)
        self.W1 = torch.randn(self.pos_input_dim, num_of_hidden_nodes)
        self.b1 = torch.zeros(num_of_hidden_nodes)
        self.W2 = torch.randn(num_of_hidden_nodes + self.pos_input_dim, num_of_hidden_nodes)
        self.b2 = torch.zeros(num_of_hidden_nodes)
        self.W_sigma = torch.randn(num_of_hidden_nodes, 1)
        self.b_sigma = torch.zeros(1)
        self.W3 = torch.randn(num_of_hidden_nodes + self.dir_input_dim, num_of_hidden_nodes // 2)
        self.b3 = torch.zeros(num_of_hidden_nodes // 2)
        self.W_rgb = torch.randn(num_of_hidden_nodes // 2, 3)
        self.b_rgb = torch.zeros(3)

    def forward(self, pts, dirs):
        # 1. Compute positional encoding
        pos_x = positional_encoding(pts, self.pos_encd_dim)
        pos_dir = positional_encoding(dirs, self.pos_encd_dim)
        
        # 2. Box1
        session1 = relu(linear(pos_x, self.W1, self.b1))
        for _ in range(3):
            session1 = relu(linear(session1, self.W1, self.b1))
            
        # 3. Box2
        box2_input = torch.cat([session1, pos_x], dim=-1)
        session2 = linear(box2_input, self.W2, self.b2)
        
        # 4. Density Head
        sigma = relu(linear(session2, self.W_sigma, self.b_sigma))
        
        # 5. Box3
        box3_input = torch.cat([session2, pos_dir], dim=-1)
        session3 = linear(box3_input, self.W3, self.b3)
        
        # 6. RGB Head
        rgb = sigmoid(linear(session3, self.W_rgb, self.b_rgb))
        
        return rgb, sigma
```

### Edge Cases and Pitfalls
*   **Local Minima**: Training deep networks without skip connections or raw input auxiliary branches is difficult and prone to getting stuck in local minima, such as "white-out" artifacts, especially within limited epochs [S1, unofficial].
*   **Memory Constraints**: Due to the deeper architecture (4 hidden layers) and higher dimensional positional encodings ($pos\_encd\_dim=10$), this model requires significantly more memory and computation than lighter variants like Tiny_NeRF ($pos\_encd\_dim=6$, 2 hidden layers) [S1, unofficial]. It is unsuitable for single GPU training on large datasets without optimization [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. The forward pass involves multiple matrix multiplications, with the dominant cost being the processing of position coordinates through the 4-layer MLP in Box1 and the concatenation operations [S1, unofficial].
*   **Memory Complexity**: Not given in the sources. The model stores weights for Box1 (4 layers), Box2, Density Head, Box3, and RGB Head [S1, unofficial]. With $H=128$ and $pos\_encd\_dim=10$, the input dimension to Box1 is $3 + 60 = 63$ [S1, unofficial].
*   **Performance**: Provides higher fidelity for complex scenes compared to smaller architectures but requires more computational resources [S1, unofficial].
*   **Strengths**: Capable of modeling complex scene details due to higher capacity [S1, unofficial].
*   **Limitations**: High memory usage; prone to local minima during training if not carefully initialized or regularized; slow training speed on limited hardware [S1, unofficial].

## Background
The Original NeRF Architecture is derived from reference implementations designed to replicate the implicit neural representation approach for 3D scenes [S1, unofficial]. The specific implementation details described here (4-layer hidden network, specific skip connections, and parameter defaults) are documented in the "NeRF-From-Scratch-Study" repository, which aims to provide a complete, from-scratch training pipeline for this architecture [S1, unofficial].

## Sources
[S1] jeonbyoung/NeRF-From-Scratch-Study, https://github.com/jeonbyoung/NeRF-From-Scratch-Study, fetched 2026-11-05 (unofficial)
