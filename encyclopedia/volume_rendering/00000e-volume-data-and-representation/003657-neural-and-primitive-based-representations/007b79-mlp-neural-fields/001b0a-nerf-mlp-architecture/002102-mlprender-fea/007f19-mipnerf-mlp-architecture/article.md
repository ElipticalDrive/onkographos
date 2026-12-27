# MipNerf MLP Architecture

Also called: Mip-NeRF MLP, NeRF with Skip Connections and View-Dependent Branch

## Overview
A Multi-Layer Perceptron (MLP) architecture used in Mip-NeRF that predicts volume density and view-dependent color from encoded 3D positions and view directions [S1, unofficial]. It distinguishes itself by employing skip connections from the input to intermediate layers and a separate branch for view-dependent color prediction [S1, unofficial].

## How it works
The network consists of two parallel branches: a main branch for processing spatial coordinates to predict density, and a conditional branch for processing view directions to predict color [S1, unofficial]. The input features are positional encodings of the 3D point $\mathbf{x}$ and the view direction $\mathbf{v}$ [S1, unofficial].

### Inputs and Outputs
*   **Input**: Concatenated vector $[\mathbf{x}_{enc}, \mathbf{v}_{enc}]$.
    *   $\mathbf{x}_{enc}$: Positional encoding of 3D coordinates. Dimension $xyz\_dim$ [S1, unofficial].
    *   $\mathbf{v}_{enc}$: Positional encoding of view direction. Dimension $view\_dim$ [S1, unofficial].
*   **Output**:
    *   $raw\_density$: Raw density values. Dimension $num\_density\_channels$ [S1, unofficial].
    *   $raw\_rgb$: Raw RGB color values. Dimension $num\_rgb\_channels$ [S1, unofficial].

### Data Structures
The architecture is defined by the following hyperparameters:
*   $net\_depth$: Integer. Number of layers in the main XYZ branch [S1, unofficial].
*   $net\_width$: Integer. Hidden layer width of the main XYZ branch [S1, unofficial].
*   $net\_depth\_condition$: Integer. Number of layers in the view-dependent branch [S1, unofficial].
*   $net\_width\_condition$: Integer. Hidden layer width of the view-dependent branch [S1, unofficial].
*   $skip\_index$: Integer. Frequency of skip connections in the main branch [S1, unofficial].
*   $xyz\_dim$: Integer. Input dimension for encoded positions [S1, unofficial].
*   $view\_dim$: Integer. Input dimension for encoded view directions [S1, unofficial].
*   $num\_density\_channels$: Integer. Output dimension for density [S1, unofficial].
*   $num\_rgb\_channels$: Integer. Output dimension for color [S1, unofficial].

### Algorithm Steps
1.  **Initialize Main Branch Layers**: Create a list of linear layers $L_{main}$ [S1, unofficial].
    *   For $i$ from $0$ to $net\_depth - 1$:
        *   Determine input dimension $d_{in}$:
            *   If $i == 0$: $d_{in} = xyz\_dim$ [S1, unofficial].
            *   Else if $(i - 1) \pmod{skip\_index} == 0$ and $i > 1$: $d_{in} = net\_width + xyz\_dim$ [S1, unofficial].
            *   Else: $d_{in} = net\_width$ [S1, unofficial].
        *   Output dimension is always $net\_width$ [S1, unofficial].
        *   Create Linear layer with $d_{in} \to net\_width$ [S1, unofficial].
2.  **Initialize Density Layer**: Create Linear layer $L_{density}$ with input $net\_width$ and output $num\_density\_channels$ [S1, unofficial].
3.  **Initialize Bottleneck Layer**: Create Linear layer $L_{bottleneck}$ with input $net\_width$ and output $net\_width$ [S1, unofficial]. This acts as a bridge to the view-dependent branch [S1, unofficial].
4.  **Initialize View Branch Layers**: Create a list of linear layers $L_{view}$ [S1, unofficial].
    *   For $i$ from $0$ to $net\_depth\_condition - 1$:
        *   Determine input dimension $d_{in}$:
            *   If $i == 0$: $d_{in} = net\_width + view\_dim$ [S1, unofficial].
            *   Else: $d_{in} = net\_width\_condition$ [S1, unofficial].
        *   Output dimension is always $net\_width\_condition$ [S1, unofficial].
        *   Create Linear layer with $d_{in} \to net\_width\_condition$ [S1, unofficial].
5.  **Initialize Color Layer**: Create Linear layer $L_{color}$ with input $net\_width\_condition$ and output $num\_rgb\_channels$ [S1, unofficial].

### Forward Pass
1.  **Main Branch Processing**:
    *   Let $x = \mathbf{x}_{enc}$ [S1, unofficial].
    *   For $i$ from $0$ to $net\_depth - 1$:
        *   $x = L_{main}[i](x)$ [S1, unofficial].
        *   $x = \text{ReLU}(x)$ [S1, unofficial].
        *   If $i > 0$ and $i \pmod{skip\_index} == 0$:
            *   $x = \text{Concat}(x, \mathbf{x}_{enc})$ [S1, unofficial].
2.  **Density Prediction**:
    *   $raw\_density = L_{density}(x)$ [S1, unofficial].
3.  **Bottleneck Processing**:
    *   $x_{bottleneck} = L_{bottleneck}(x)$ [S1, unofficial].
4.  **View-Dependent Branch Processing**:
    *   Let $v = \text{Concat}(x_{bottleneck}, \mathbf{v}_{enc})$ [S1, unofficial].
    *   For $i$ from $0$ to $net\_depth\_condition - 1$:
        *   $v = L_{view}[i](v)$ [S1, unofficial].
        *   $v = \text{ReLU}(v)$ [S1, unofficial].
5.  **Color Prediction**:
    *   $raw\_rgb = L_{color}(v)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear(input_vec, weight_matrix, bias_vector):
    return [sum(input_vec[j] * weight_matrix[i][j] for j in range(len(input_vec))) + bias_vector[i] for i in range(len(weight_matrix))]

def relu(vec):
    return [max(0.0, v) for v in vec]

def concat(v1, v2):
    return v1 + v2

class MipNerfMLP:
    def __init__(self, xyz_dim, view_dim, net_depth, net_width, 
                 net_depth_condition, net_width_condition, skip_index,
                 num_density_channels=1, num_rgb_channels=3):
        self.xyz_dim = xyz_dim
        self.view_dim = view_dim
        self.net_depth = net_depth
        self.net_width = net_width
        self.net_depth_condition = net_depth_condition
        self.net_width_condition = net_width_condition
        self.skip_index = skip_index
        self.num_density_channels = num_density_channels
        self.num_rgb_channels = num_rgb_channels
        
        # Main Branch Layers
        self.main_layers = []
        for i in range(net_depth):
            if i == 0:
                dim_in = xyz_dim
            elif (i - 1) % skip_index == 0 and i > 1:
                dim_in = net_width + xyz_dim
            else:
                dim_in = net_width
            # Weight and bias initialization not given in the sources.
            self.main_layers.append((net_width, dim_in))
            
        # Density Layer
        self.density_layer = (num_density_channels, net_width)
        
        # Bottleneck Layer
        self.bottleneck_layer = (net_width, net_width)
        
        # View Branch Layers
        self.view_layers = []
        for i in range(net_depth_condition):
            if i == 0:
                dim_in = net_width + view_dim
            else:
                dim_in = net_width_condition
            self.view_layers.append((net_width_condition, dim_in))
            
        # Color Layer
        self.color_layer = (num_rgb_channels, net_width_condition)
        
    def forward(self, xyz_enc, view_enc):
        x = xyz_enc
        
        # Main Branch
        for i, (out_dim, in_dim) in enumerate(self.main_layers):
            # Weight and bias retrieval not given in the sources.
            x = linear(x, self.weights(self.main_layers[i]), self.bias(self.main_layers[i]))
            x = relu(x)
            if i > 0 and i % self.skip_index == 0:
                x = concat(x, xyz_enc)
                
        # Density
        raw_density = linear(x, self.weights(self.density_layer), self.bias(self.density_layer))
        
        # Bottleneck
        x_bottleneck = linear(x, self.weights(self.bottleneck_layer), self.bias(self.bottleneck_layer))
        
        # View Branch
        v = concat(x_bottleneck, view_enc)
        for out_dim, in_dim in self.view_layers:
            v = linear(v, self.weights((out_dim, in_dim)), self.bias((out_dim, in_dim)))
            v = relu(v)
            
        # Color
        raw_rgb = linear(v, self.weights(self.color_layer), self.bias(self.color_layer))
        
        return raw_density, raw_rgb
```

### Parameters and Typical Values
*   $net\_depth$: Integer. Not given in the sources.
*   $net\_width$: Integer. Not given in the sources.
*   $skip\_index$: Integer. Not given in the sources.
*   $net\_depth\_condition$: Integer. Not given in the sources.
*   $net\_width\_condition$: Integer. Not given in the sources.
*   $xyz\_dim$: Integer. Not given in the sources.
*   $view\_dim$: Integer. Not given in the sources.

### Edge Cases and Pitfalls
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] SZU-AdvTech-2022/206-Mip-NeRF-A-Multiscale-Representation-for-Anti-Aliasing-Neural-Radiance-Fields, https://github.com/SZU-AdvTech-2022/206-Mip-NeRF-A-Multiscale-Representation-for-Anti-Aliasing-Neural-Radiance-Fields, fetched 2026-11-05 (unofficial)
