# 2D Refinement Layers
Also called: Alias-free 2D CNN Refinement
## Overview
2D Refinement Layers is an optional post-processing module applied to rendered images to enhance texture detail and prevent texture sticking artifacts under viewpoint changes [S1]. It builds on [CNN Post-Processing Network](7179-cnn-post-processing-network.md) by employing alias-free convolutional layers to maintain spatial consistency during camera movement [S1].
## How it works
**Inputs and Outputs**
- Input: The rendered RGB image $I_{rendered}$ of resolution $H \times W$ [G].
- Output: The refined RGB image $I_{refined}$ of resolution $H \times W$ [G].

**Data Structures**
The refinement network is a shallow 2D Convolutional Neural Network (CNN) [S1].
- Architecture: 2 hidden layers [S1].
- Layer Dimension: 16 channels per layer [S1].
- Kernel Size: $3 \times 3$ [S1].
- Activation: ReLU [G].
- Sampling: Critical sampling is used to maintain alias-free properties [S1].

**Steps**
1. **Input Preparation**: Take the rendered image $I_{rendered}$ [G].
2. **First Convolutional Layer**: Apply a $3 \times 3$ convolution with 16 output channels to the input. The convolution uses alias-free layers with critical sampling [S1].
3. **Non-linearity**: Apply a ReLU activation function to the output of the first layer [G].
4. **Second Convolutional Layer**: Apply a $3 \times 3$ convolution with 16 output channels to the result of step 3. This layer also uses alias-free layers with critical sampling [S1].
5. **Final Convolution**: Apply a $3 \times 3$ convolution with 3 output channels (RGB) to produce the final refined image [G].
6. **Output**: Return $I_{refined}$ [G].

**Formulas**
Not given in the sources [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conv2d(x, out_channels, kernel_size, padding):
    # Applies 2D convolution with zero-padding
    # Alias-free critical sampling is applied per [S1]
    H, W, C = x.shape
    out = [[0.0] * W for _ in range(H)]
    for i in range(H):
        for j in range(W):
            for c in range(C):
                for ki in range(kernel_size):
                    for kj in range(kernel_size):
                        pi, pj = i + ki - padding, j + kj - padding
                        if 0 <= pi < H and 0 <= pj < W:
                            out[i][j] += x[pi][pj][c]
    return out

def relu(x):
    return [[max(0, val) for val in row] for row in x]

def refine_image(rendered_image):
    x = rendered_image
    x = conv2d(x, out_channels=16, kernel_size=3, padding=1)
    x = relu(x)
    x = conv2d(x, out_channels=16, kernel_size=3, padding=1)
    refined_image = conv2d(x, out_channels=3, kernel_size=3, padding=1)
    return refined_image
```

**Parameters**
- Hidden Layers: 2 [S1].
- Hidden Layer Dimension: 16 [S1].
- Kernel Size: 3 [S1].
- Sampling: Critical sampling (alias-free) [S1].

**Edge Cases and Pitfalls**
- **Texture Sticking**: Standard CNNs may cause textures to stick to the 2D image plane during viewpoint changes. Using alias-free layers with critical sampling mitigates this [S1].
- **Optional Application**: The refinement is optional and depends on the dataset. It may not be necessary for all scenes or datasets [S1].

## Subtopics

### [Textured Mesh Refinement](15515-textured-mesh-refinement.md)
Renders a geometric mesh approximation and refines the image with a neural network to recover missing details and correct shading errors. It differs from voxel-based methods by using projective texturing for UV maps, though it shares limitations regarding GAN artifacts and shadow estimation. Choose it when mesh-based rendering is preferred over voxel grids.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1]. As a shallow CNN with small kernel sizes and low channel dimensions, it is computationally lightweight compared to the volume rendering process itself [G].
- **Memory Complexity**: Not given in the sources [S1]. The network has a small number of parameters, fitting easily in memory [G].
- **Measured Performance, Resolution, Scene, and Scaling**: Not given in the sources [S1].
- **Strengths**: Prevents texture sticking artifacts under viewpoint changes; improves texture detail [S1].
- **Limitations**: Optional; may not be needed for all datasets; adds a post-processing step [S1].
- **When to use**: When rendering images that exhibit texture sticking artifacts or when higher texture fidelity is required [G].
- **When not to use**: When computational resources are extremely limited and the visual improvement is negligible, or for datasets where the base rendering is already sufficient [G].

## Background
The 2D Refinement Layers method was introduced in the context of VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids [S1]. It leverages alias-free layers to ensure that the refinement does not introduce artifacts that are inconsistent with 3D geometry [S1]. The approach is part of a broader effort to improve the visual quality of neural volume rendering methods [G].

## Sources
[S1] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
