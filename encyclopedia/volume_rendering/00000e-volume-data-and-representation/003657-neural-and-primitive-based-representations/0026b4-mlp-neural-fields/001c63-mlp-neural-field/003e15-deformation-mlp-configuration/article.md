# Deformation MLP Configuration

Also called: Conditional Batch Normalization, Deformation MLP Setup, Feature-wise Linear Modulation (FiLM), Feature-wise transformations, MLP setup

## Overview
The Deformation MLP Configuration defines the architecture, initialization, and hyperparameter settings for a neural network that predicts spatial deformations for dynamic volume rendering [S1]. It configures a Multi-Layer Perceptron (MLP) to map input coordinates and time to a 3D delta position vector [S1]. It sets itself apart from sibling methods by explicitly focusing on the initialization stability required for small deformation vectors and the specific layer depth/width configuration for temporal-spatial coordinate mapping [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A concatenated vector of spatial coordinates $\mathbf{x}$ and time $t$, where spatial coordinates are pre-processed with positional encoding [S1].
*   **Output:** A 3D delta position vector $\delta\mathbf{x}$, representing the displacement from the canonical position to the deformed position [S1].

**Data Structures and Layout:**
The MLP consists of 8 fully connected layers, each containing 256 neurons [S1].
*   **Input Layer:** Accepts the encoded spatial and temporal features, using positional encoding frequencies of $L_x = 10$ for spatial coordinates and $L_t = 10$ for time [S1].
*   **Hidden Layers:** 6 hidden layers (indices 1 to 6), each with 256 units [S1].
*   **Output Layer:** The final linear layer (index 7) maps the 256 features from the previous layer to a 3-dimensional output vector $\delta\mathbf{x}$ [S1].

**Initialization:**
1.  **Hidden Layers:** Weights are initialized using Xavier normal initialization, and biases are initialized to zero [S1].
2.  **Output Layer:** The weights of the final linear layer are initialized from a normal distribution with a standard deviation of $\sigma = 10^{-5}$, and biases are initialized to zero [S1]. This small initialization ensures that the initial deformation $\delta\mathbf{x}$ is close to zero, stabilizing optimization by starting from the canonical space [S1].

**Parameters:**
*   **Learning Rate:** The MLP learning rate starts at $\gamma_{MLP} = 0.0008$ and decays exponentially to $1.6 \times 10^{-6}$ over 60,000 iterations [S1].
*   **Optimizer:** Adam optimizer with $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-15}$ [S1].

**Pseudocode:**
The following Python-like pseudocode implements the initialization and forward pass configuration described in [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def initialize_deformation_mlp(input_dim, hidden_dim=256, num_layers=8, output_dim=3):
    """
    Initializes the weights and biases for the Deformation MLP.
    
    Args:
        input_dim (int): Dimension of the input vector (encoded spatial + time).
        hidden_dim (int): Number of neurons in hidden layers.
        num_layers (int): Total number of layers (8).
        output_dim (int): Dimension of the output delta position (typically 3).
        
    Returns:
        list: A list of dictionaries, each containing 'W' (weights) and 'b' (biases) 
              for each layer.
    """
    layers = []
    
    # Layer 0: Input to first hidden layer
    fan_in, fan_out = input_dim, hidden_dim
    std = np.sqrt(6.0 / (fan_in + fan_out))  # [G] Xavier normal initialization formula
    W0 = np.random.normal(0, std, (hidden_dim, input_dim))
    b0 = np.zeros(hidden_dim)
    layers.append({'W': W0, 'b': b0})
    
    # Hidden Layers 1 to 6
    for i in range(1, num_layers - 1):
        fan_in, fan_out = hidden_dim, hidden_dim
        std = np.sqrt(6.0 / (fan_in + fan_out))  # [G] Xavier normal initialization formula
        Wi = np.random.normal(0, std, (hidden_dim, hidden_dim))
        bi = np.zeros(hidden_dim)
        layers.append({'W': Wi, 'b': bi})
        
    # Final Output Layer (index 7)
    W_out = np.random.normal(0, 1e-5, (output_dim, hidden_dim))
    b_out = np.zeros(output_dim)
    layers.append({'W': W_out, 'b': b_out})
    
    return layers

def forward_deformation_mlp(layers, x):
    """
    Forward pass through the Deformation MLP.
    
    Args:
        layers (list): The initialized layers from initialize_deformation_mlp.
        x (numpy.ndarray): Input vector of shape (input_dim,).
        
    Returns:
        numpy.ndarray: Output delta position vector of shape (3,).
    """
    current_input = x
    for i, layer in enumerate(layers):
        z = np.dot(layer['W'], current_input) + layer['b']
        if i < len(layers) - 1:
            current_input = np.maximum(0, z)  # [G] ReLU activation used as standard default
        else:
            delta_x = z
    return delta_x
```

**Edge Cases and Pitfalls:**
*   **Precision:** The final layer's small weight initialization ($10^{-5}$) requires careful handling of numerical precision during backpropagation to avoid vanishing gradients or unstable updates if the learning rate is not decayed appropriately [S1].

## Subtopics

### [CoDeF](14869-codef.md)
CoDeF is a temporal deformation field representation for dynamic volume rendering that uses a multiresolution hash table to map points from a canonical space to a deformed space. It distinguishes itself from sibling methods by prioritizing storage efficiency and hash-grid-based deformation over explicit MLP parameterizations or latent code conditioning. Choose it when storage efficiency and hash-grid-based deformation are prioritized over explicit MLP parameterizations.

### [Multi-MLP Linear Layer](15116-multi-mlp-linear-layer.md)
The Multi-MLP Linear Layer (also called ECNR Linear Layer) is a linear transformation implementation for the Efficient Compressive Neural Representation (ECNR) that supports parallel training of multiple MLPs by using 3D tensors for weights and biases, indexed by MLP ID. It distinguishes itself from sibling methods by using 3D tensors for parallel training instead of 2D matrices. Choose it when parallel training of multiple MLPs is required without complex coding.

### [Spatial-Ratio Neural Field Configuration](16086-spatial-ratio-neural-field-configuration.md)
The Spatial-Ratio Neural Field is a module that predicts position and shape transformations for selected 3D Gaussians to patch missing areas caused by masking, mapping them from an "all-selected" state to an adapted state under a given elastic ratio $e$. It distinguishes itself from sibling methods by using a multi-plane implicit representation conditioned on a scalar elastic ratio, rather than static latent codes or simple linear projections. Choose it when dynamic adjustment of Gaussian counts is needed without degrading rendering quality.

### [Deformation Network (Static)](16191-deformation-network-static.md)
The Deformation Network (Static) is a neural module that maps 3D points from an original camera space to a canonical voxel space by predicting time-varying deformation vectors. It distinguishes itself from sibling methods by focusing on temporal alignment in dynamic scenes. Choose it when corresponding 3D points from different time steps must map to the same position in canonical space.

### [Multi-Head MLP Decoder](16267-multi-head-mlp-decoder.md)
The Multi-Head MLP Decoder is an uncertainty-aware neural field configuration that attaches multiple lightweight MLP decoders to a shared feature grid encoder. It distinguishes itself from siblings like [Multi-MLP Linear Layer](15116-multi-mlp-linear-layer.md) by using distinct, lightweight MLP heads rather than a single linear layer with multiple outputs, and from [Latent Code Conditioning](16345-latent-code-conditioning.md) by relying on architectural diversity rather than latent variable conditioning to model uncertainty. Choose it when estimating reconstruction uncertainty without the prohibitive parameter cost of full ensemble methods.

### [Latent Code Conditioning](16345-latent-code-conditioning.md)
Latent Code Conditioning is a family of methods that enable a single shared neural field decoder to represent multiple distinct data instances (e.g., different 3D shapes, scenes, or styles) by injecting instance-specific information via a low-dimensional latent vector $z$. It distinguishes itself from sibling methods by varying the injection mechanism of the latent code, from direct input concatenation to dynamic weight generation via hypernetworks. Choose it when a model must generalize across a dataset without training separate independent networks for each sample.

### [1D Convolutional MLP](20590-1d-convolutional-mlp.md)
The 1D Convolutional MLP is a neural network module that stacks 1D convolutional layers with kernel size 1 to process feature vectors, optionally employing residual connections and batch normalization. It distinguishes itself from sibling methods by using 1D convolutions for feature vector processing. Choose it when transforming an input tensor of shape $(N, C_{in}, L)$ into an output tensor of shape $(N, C_{out}, L)$ is required.

### Fused Hash Encoding MLP Architecture
This variant composes the sampler from two consecutive neural density fields, each represented by "fused" MLPs that employ hash encoding to process 3D positions, followed by density prediction using an MLP [S3]. The fused MLPs share common parameters: a minimum hash grid resolution of 16, five levels of hash encoding, 2-dim features for each hash encoding level, two MLP layers, and 16 hidden features in the MLP layers [S3]. The primary distinction between the two fused MLPs lies in their maximum hash grid resolution, with the first set at 512 and the second at 1024 [S3].

### MLP Lidar Encoding
This variant processes LiDAR features using an MLP with three hidden layers [S3]. The hidden layer feature sizes are 64, 96, and 128, respectively, and the output layer produces a 64-dim feature vector [S3].

### Consistency Loss for Canonical Blend Weights
This variant defines a loss function to optimize the neural blend weight field $w_{can}$ in canonical space by enforcing consistency between blend weights of corresponding points in observation and canonical spaces [S4]. For an observation-space point $x$ at frame $i$, it is mapped to the canonical-space point $T_i(x)$ [S4]. The consistency loss is computed as the L1 difference: $L_{nsf} = \sum_{x \in X_i} \| w_i(x) - w_{can}(T_i(x)) \|_1$, where $X_i$ is the set of 3D points sampled within the 3D human bounding box at frame $i$ [S4]. The coefficient weight for $L_{nsf}$ is set to 1 [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** The model stores weights and biases for 8 layers of 256 neurons each, resulting in a fixed memory footprint [S1].
*   **Performance:** The configuration is designed for dynamic scenes, specifically optimizing depth indirectly in dynamic radiance fields [S1]. The exponential learning rate decay helps converge to stable deformation fields over 60,000 iterations [S1].
*   **Strengths:** The specific initialization of the final layer ($10^{-5}$ standard deviation) prevents large initial deformations, aiding convergence [S1]. The use of positional encoding allows the MLP to handle high-frequency spatial and temporal variations [S1].
*   **Limitations:** Not given in the sources [S1].

## Background
The Deformation MLP Configuration originates from the work on "Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields" [S1]. The method is used in dynamic scene rendering [S1].

## Sources
[S1] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
[S3] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S4] Animatable Neural Radiance Fields for Modeling Dynamic Human Bodies, https://doi.org/10.1109/iccv48922.2021.01405, fetched 2026-10-26
