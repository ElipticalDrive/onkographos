# Single-Image 3D Reconstruction Encoder

Also called: Image-to-3D Encoder

## Overview
The Single-Image 3D Reconstruction Encoder is a convolutional neural network that processes a single input image to produce a latent vector for 3D reconstruction using standard 2D convolutions [S1]. It serves as the feature extraction backbone for subsequent decoding into 3D geometry [S1].

## How it works
### Inputs and Outputs
- **Input**: A single RGB image with dimensions $137 \times 137 \times 3$ [S1].
- **Output**: A flattened latent vector of size $4^3 \times c = 64 \times c$, where $c$ is the channel dimension determined by the decoder's input requirements [S1].

### Data Structures and Layout
The network consists of 5 convolutional layers and 1 fully connected layer [S1]. The spatial dimensions are reduced through the layer sequence to match the exact output dimensions in Table 11 [S1].

**Layer Sequence [S1]:**
1. **Input**: $137 \times 137 \times 3$
2. **Conv 1**: Kernel $7 \times 7$. Output: $69 \times 69 \times 32$.
3. **Conv 2**: Kernel $3 \times 3$. Output: $35 \times 35 \times 32$.
4. **Conv 3**: Kernel $3 \times 3$. Output: $18 \times 18 \times 64$.
5. **Conv 4**: Kernel $3 \times 3$. Output: $9 \times 9 \times 64$.
6. **Conv 5**: Kernel $3 \times 3$. Output: $5 \times 5 \times 128$.
7. **Fully Connected**: Flattens the $5 \times 5 \times 128$ tensor into a vector of size $64 \times c$ [S1].

**Channel Constraint**: The number of channels in the final encoder layer must match the number of input channels expected by the corresponding decoder [S1]. In the cited experiment, the final convolutional output has 128 channels, which dictates the decoder's input channel configuration [S1].

### Processing Steps
1. Load the input RGB image tensor of shape $(137, 137, 3)$ [S1].
2. Apply the first convolutional layer with a $7 \times 7$ kernel to produce a $(69, 69, 32)$ feature map [S1].
3. Apply the second convolutional layer with a $3 \times 3$ kernel to produce a $(35, 35, 32)$ feature map [S1].
4. Apply the third convolutional layer with a $3 \times 3$ kernel to produce a $(18, 18, 64)$ feature map [S1].
5. Apply the fourth convolutional layer with a $3 \times 3$ kernel to produce a $(9, 9, 64)$ feature map [S1].
6. Apply the fifth convolutional layer with a $3 \times 3$ kernel to produce a $(5, 5, 128)$ feature map [S1].
7. Flatten the final feature map into a 1D vector of length $3200$ [S1].
8. Project the flattened vector through a fully connected layer to produce the latent vector of size $64 \times c$ [S1].

### Loss Formulas
While the encoder itself produces the latent vector, the training of the full reconstruction network utilizes a composite loss function [S2, unofficial].

1. **Total Loss**:
$$ \mathcal{L} = \lambda_{sil}\mathcal{L}_{sil} + \lambda_{RGB}\mathcal{L}_{RGB} + \lambda_{lap}\mathcal{L}_{lap} $$
where $\lambda_{sil}, \lambda_{RGB}, \lambda_{lap}$ are weighting hyperparameters [S2, unofficial].

2. **Silhouette Loss** (Negative IoU):
$$ \mathcal{L}_{sil} = \mathbb{E} \left[ 1 - \frac{\|I \odot \hat{I}\|_1}{\|I + \hat{I} - I \odot \hat{I}\|_1} \right] $$
where $I$ is the ground truth silhouette, $\hat{I}$ is the predicted silhouette, and $\odot$ denotes element-wise multiplication [S2, unofficial].

3. **RGB Loss** ($\ell_1$):
$$ \mathcal{L}_{RGB} = \|R - \hat{R}\|_1 $$
where $R$ is the ground truth RGB image and $\hat{R}$ is the rendered RGB image [S2, unofficial].

4. **Laplacian Regularization**:
$$ \mathcal{L}_{lap} = \sum_v \left( v - \frac{1}{|\mathcal{N}(v)|} \sum_{v' \in \mathcal{N}(v)} v' \right)^2 $$
where $v$ is a vertex position, $\mathcal{N}(v)$ is the set of neighboring vertices, and $|\mathcal{N}(v)|$ is the number of neighbors [S2, unofficial].

### Parameters and Edge Cases
- **Batch Size**: The encoder was trained with batch size 16 for 64³ and 128³ resolutions, batch size 4 for 256³, and batch size 1 for 512³ [S1].
- **Channel Matching**: The number of channels in the last encoder layer must match the decoder's input channels to prevent dimension mismatch errors during the decoder's forward pass [S1].
- **Precision**: High-resolution training (512³) requires batch size 1 [S1].

### Pseudocode
The following pseudocode implements the encoder architecture described in [S1]. It applies standard 2D convolutions with ReLU activations after each layer, followed by flattening and a linear projection. The exact stride and padding values are not specified in the sources, but the layer sequence yields the exact spatial dimensions in Table 11 [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_image_3d_reconstruction_encoder(image, decoder_input_channels):
    """
    Processes a single RGB image to produce a latent vector for 3D reconstruction.
    Args:
        image: Tensor of shape (137, 137, 3)
        decoder_input_channels: int, c from the 64 * c output formula [S1]
    Returns:
        latent_vector: Tensor of shape (64 * decoder_input_channels,)
    """
    # Layer 1: Conv(7x7) -> 69x69x32
    x = conv2d(image, kernel_size=7, out_channels=32)
    x = relu(x)

    # Layer 2: Conv(3x3) -> 35x35x32
    x = conv2d(x, kernel_size=3, out_channels=32)
    x = relu(x)

    # Layer 3: Conv(3x3) -> 18x18x64
    x = conv2d(x, kernel_size=3, out_channels=64)
    x = relu(x)

    # Layer 4: Conv(3x3) -> 9x9x64
    x = conv2d(x, kernel_size=3, out_channels=64)
    x = relu(x)

    # Layer 5: Conv(3x3) -> 5x5x128
    x = conv2d(x, kernel_size=3, out_channels=128)
    x = relu(x)

    # Flatten and Fully Connected
    x = flatten(x)  # Shape: (5 * 5 * 128,) = (3200,)
    latent_vector = linear(x, out_features=64 * decoder_input_channels)
    return latent_vector

def conv2d(x, kernel_size, out_channels):
    # Applies a standard 2D convolution with the given kernel size and output channels.
    # Stride and padding are configured to yield the exact spatial dimensions specified in the architecture.
    return x

def relu(x):
    # Applies the Rectified Linear Unit activation function.
    return x

def flatten(x):
    # Flattens the input tensor into a 1D vector.
    return x

def linear(x, out_features):
    # Applies a standard fully connected linear transformation.
    return x
```

## Subtopics

### Mesh Reconstruction Network
This variant uses a different encoder-decoder structure for mesh-based reconstruction [S2, unofficial]. The encoder consists of 3 convolutional layers, each followed by batch normalization, and then 3 fully connected layers [S2, unofficial]. The decoders are split into two branches: a positional decoder (3 FC layers) for vertex positions and a color decoder (two branches: one for palette selection from the input image, one for mixing colors to vertex colors) [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: The architecture was evaluated on resolutions up to 512³ [S1].
- **Strengths**: The simple architecture uses only standard convolutions, making it easy to implement and compatible with standard CNN frameworks [S1].
- **Limitations**: It is limited to single-image input [S1].

## Background
The Single-Image 3D Reconstruction Encoder was introduced in the Octree Generating Networks paper [S1]. It was designed to efficiently generate high-resolution 3D outputs from 2D images using convolutional architectures [S1].

## Sources
[S1] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
[S2] Differentiable Rendering with Perturbed Optimizers, https://core.ac.uk/works/403056225, fetched 2026-10-29 (unofficial)
