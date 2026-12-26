# RenderNet

Also called: A differentiable rendering convolutional neural network that renders 2D images from 3D voxel grids by jointly learning visibility computation and pixel color calculation (shading)

## Overview
RenderNet is a differentiable rendering convolutional neural network that generates 2D images from 3D voxel grids by jointly learning visibility computation and pixel color calculation [S2, unofficial]. Unlike traditional rasterizers that rely on discrete, non-differentiable operations like z-buffering, RenderNet uses a neural architecture to implicitly handle occlusion and shading, enabling its use in inverse rendering tasks such as shape, pose, and texture estimation from single images [S2, unofficial]. It distinguishes itself from other voxel-based methods by replacing explicit geometric visibility tests with a learnable projection unit that collapses the depth dimension while preserving visibility information [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D voxel grid $V$ of dimensions $H_V \times W_V \times D_V \times C_V$ (height, width, depth, channels) representing the 3D shape [S2, unofficial]. Typical input resolution is $64 \times 64 \times 64$ with 1 channel [S2, unofficial].
*   **Parameters:** Camera pose (azimuth $\theta$, elevation $\phi$, distance $R$) and light position [S2, unofficial].
*   **Output:** A 2D RGB image $I$ of dimensions $H_I \times W_I \times C_I$ (height, width, channels) [S2, unofficial]. Typical output resolution is $512 \times 512 \times 3$ [S2, unofficial].

**Data Structures**
The core data structure is the tensor representation of the voxel grid [S2, unofficial]. The network processes this through intermediate tensors:
1.  **Neural Voxels:** A 4D tensor $(H, W, D, C)$ extracted by the 3D CNN [S1, unofficial].
2.  **Squeezed Tensor:** A 3D tensor $V'$ with dimensions $W \times H \times (D \cdot C)$, created by collapsing the depth dimension into the channel dimension [S2, unofficial].
3.  **Neural Pixels:** A 3D tensor representing the 2D feature map after projection, with dimensions $H_{out} \times W_{out} \times K$ [S2, unofficial].

**Algorithm Steps**
The rendering process follows a feed-forward pipeline inspired by the traditional graphics pipeline but implemented entirely via differentiable operations [S1, unofficial].

1.  **Coordinate Transformation:**
    The input voxel grid $V$ is transformed from world coordinates to camera coordinates [S3, unofficial]. The camera is assumed to be axis-aligned, looking along the negative z-axis [S2, unofficial]. The transformation is parameterized by:
    *   Rotation around the y-axis (azimuth) [S2, unofficial].
    *   Rotation around the z-axis (elevation) [S2, unofficial].
    *   Distance $R$ (scaling factor) [S2, unofficial].
    The input grid is embedded into a larger grid to prevent clipping after rotation [S2, unofficial]. The transformed grid is then trilinearly sampled to handle the coordinate change [S2, unofficial].

2.  **3D Feature Extraction:**
    The transformed voxel grid is processed by a 3D Convolutional Neural Network (3D CNN) to extract geometric features [S3, unofficial]. The architecture typically consists of:
    *   Reshaping the input to modify channel dimensions (e.g., $32 \times 32 \times (32 \times 16)$) [S2, unofficial].
    *   A sequence of 3D convolutions and PReLU activations: `Conv3d`, `PReLU`, `Conv3d`, `PReLU`, `PReLU`, `Down-conv3d` [S2, unofficial].
    This produces a 4D tensor of neural voxels [S1, unofficial].

3.  **Projection Unit (Visibility and Projection):**
    This is the core differentiable component that replaces rasterization [S2, unofficial]. It bridges the 3D input and 2D output.
    *   **Reshaping:** The depth dimension $D$ and feature channel $C$ are collapsed into a single channel dimension. The 4D tensor is mapped to a 3D squeezed tensor $V'$ with dimensions $W \times H \times (D \cdot C)$ [S2, unofficial]. This allows each spatial location to access all features along the camera ray (depth axis) [S2, unofficial].
    *   **MLP/1x1 Convolution:** A Multilayer Perceptron (implemented as a $1 \times 1$ 2D convolution) is applied to each $(D \cdot C)$ vector [S2, unofficial]. This operation reduces the channels from $D \cdot C$ to $K$ channels [S2, unofficial].
    *   **Visibility Computation:** Unlike max pooling which only creates a silhouette, this unit learns to determine the visibility of different parts of the 3D input along the depth dimension [S2, unofficial]. The operation is defined as:
        $$
        I'_{i,j,k} = \sum_{d,c} w_{k,d,c} \cdot V'_{i,j,d,c} + b_k
        $$
        where $i, j$ are pixel coordinates, $k$ is the output channel, $d$ is the depth index, $c$ is the original channel index, and $w, b$ are the weights and biases of the $1 \times 1$ convolution [S2, unofficial].

4.  **2D Shading and Rendering:**
    The projected 2D feature map is processed by a 2D CNN to compute shading and generate the final image [S1, unofficial].
    *   The network applies 2D convolutions and PReLU activations: `Conv2d`, `PReLU`, `Conv2d`, `PReLU`, `Up-conv2d`, `PReLU`, `PReLU`, `Up-conv2d` [S2, unofficial].
    *   This upsamples the feature map to the target resolution ($512 \times 512$) and outputs the RGB channels [S2, unofficial].
    *   Optionally, the network can output a Normal Map and an Albedo Map [S2, unofficial].

5.  **Phong Illumination (Optional Extension):**
    If normal maps and albedo maps are generated, Phong shading can be applied post-rendering or integrated into the loss:
    $$
    S = \max(0, \tilde{l} \cdot \tilde{n} + a)
    $$
    $$
    I = A \cdot S
    $$
    where $\tilde{l}$ is the unit light direction vector, $\tilde{n}$ is the normal vector (from the normal map RGB channels), $a$ is the ambient constant, and $A$ is the albedo map [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_net(voxel_grid, camera_pose, light_position):
    """
    voxel_grid: Tensor of shape (H_V, W_V, D_V, C_V)
    camera_pose: Tuple (azimuth, elevation, distance_R)
    light_position: Vector (L_x, L_y, L_z)
    """
    # 1. Coordinate Transformation
    # Apply rigid-body transformation (rotation around y/z, scaling by R)
    # and trilinear resampling to camera coordinates.
    transformed_grid = trilinear_resample(voxel_grid, camera_pose)
    
    # 2. 3D Feature Extraction
    # Reshape input channels if needed (e.g., expand to 16 channels)
    features_3d = reshape_channels(transformed_grid, target_channels=16)
    # Apply 3D CNN: Conv3d -> PReLU -> Conv3d -> PReLU -> PReLU -> Down-conv3d
    features_3d = conv3d_block(features_3d)
    
    # 3. Projection Unit
    # Collapse depth D and channels C into a single dimension: (H, W, D*C)
    squeezed_tensor = reshape_depth_to_channel(features_3d)
    # Apply 1x1 convolution (MLP) to compute visibility and project to K channels
    projected_features = conv1x1(squeezed_tensor, out_channels=K)
    
    # 4. 2D Shading and Rendering
    # Apply 2D CNN: Conv2d -> PReLU -> Conv2d -> PReLU -> Up-conv2d -> PReLU -> PReLU -> Up-conv2d
    image = conv2d_upsample_net(projected_features, out_channels=3)
    
    return image

def trilinear_resample(grid, pose):
    # Apply rotation (azimuth, elevation) and scaling (distance_R)
    # then trilinearly sample the grid at camera coordinates
    return grid.transform(pose).sample(method='trilinear')

def reshape_channels(grid, target_channels):
    # Reshape channel dimension to target size
    return grid.view(grid.shape[0], grid.shape[1], grid.shape[2], target_channels)

def conv3d_block(grid):
    # Conv3d -> PReLU -> Conv3d -> PReLU -> PReLU -> Down-conv3d
    x = conv3d(grid)
    x = prelu(x)
    x = conv3d(x)
    x = prelu(x)
    x = prelu(x)
    x = down_conv3d(x)
    return x

def reshape_depth_to_channel(tensor):
    # Collapse depth and channel dimensions: (H, W, D, C) -> (H, W, D*C)
    H, W, D, C = tensor.shape
    return tensor.view(H, W, D * C)

def conv1x1(tensor, out_channels):
    # 1x1 convolution over spatial dimensions to project D*C channels to K
    return conv2d(tensor, kernel_size=1, out_channels=out_channels)

def conv2d_upsample_net(tensor, out_channels):
    # Conv2d -> PReLU -> Conv2d -> PReLU -> Up-conv2d -> PReLU -> PReLU -> Up-conv2d
    x = conv2d(tensor)
    x = prelu(x)
    x = conv2d(x)
    x = prelu(x)
    x = up_conv2d(x)
    x = prelu(x)
    x = prelu(x)
    x = up_conv2d(x)
    return x
```

**Parameters and Training**
*   **Optimizer:** Adam with learning rate $0.00001$ [S2, unofficial].
*   **Loss Function:** Mean Squared Error (MSE) for colored images; Binary Cross Entropy for grayscale images [S2, unofficial].
*   **Training Strategy:** Patch training [S2, unofficial]. Random spatially cropped samples are used during training (width/height cropped, depth/channel intact) [S2, unofficial]. Patch size starts at $1/8$ of the full grid and increases to $1/2$ by the end of training [S2, unofficial]. Full-sized grids are used only during inference [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Inverse Rendering Instability:** Directly minimizing reconstruction loss for shape recovery leads to noisy, unstable results [S2, unofficial].
    *   *Solution:* Use a shape prior (a pre-trained 3D auto-encoder) to regularize the optimization [S2, unofficial]. Instead of optimizing the voxel grid $z$ directly, optimize its latent representation $z'$:
        $$
        \min_{z', \theta, \phi, \eta} \| I - f(g(z'), \theta, h(\phi'), \eta) \|^2
        $$
        where $g$ is the decoder of the shape prior [S2, unofficial].
*   **Input Quality:** RenderNet handles low-resolution and noisy voxel inputs robustly, unlike mesh-based differentiable renderers which require clean, high-quality meshes [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources [S2, unofficial]. However, the use of CNNs implies complexity proportional to the number of voxels and the kernel sizes of the 3D and 2D convolutions [G]. The projection unit reduces the depth dimension, which may lower the computational load compared to explicit ray marching for high-resolution scenes [G].
*   **Memory Complexity:** Depends on the voxel grid resolution ($64^3$ is typical) and the intermediate feature maps [S2, unofficial]. The projection unit collapses the depth dimension, potentially reducing memory bandwidth requirements compared to storing full depth buffers [G].
*   **Performance:** On the Phong-shaded chair dataset, RenderNet achieved a PSNR of 25.39 [S2, unofficial]. It generalizes well to unseen categories (e.g., rendering the Stanford Bunny when trained on chairs) [S2, unofficial].
*   **Strengths:**
    *   Fully differentiable, enabling inverse rendering tasks (shape, pose, texture estimation) [S2, unofficial].
    *   Handles occlusion and complex shaders (Phong, contour, ambient occlusion) without explicit geometric visibility tests [S2, unofficial].
    *   Robust to low-resolution and noisy voxel inputs [S2, unofficial].
    *   Can learn to render high-resolution images from low-resolution voxel grids [S3, unofficial].
*   **Limitations:**
    *   Trained on voxel-image pairs for each shader style, but uses the same network architecture for all [S2, unofficial].
    *   Retrainable per object category (unlike some generalizable NeRF variants) [S3, unofficial].
    *   Does not explicitly model perspective transformation in the base architecture (though 3D convolutions can morph the scene) [S2, unofficial].

## Background
RenderNet was introduced by Thu Nguyen-Phuoc, Chuan Li, Stephen Balaban, and Yong-Liang Yang in 2018 [S2, unofficial]. It was published as a preprint on arXiv (arXiv:1806.06575) in April 2019 [S2, unofficial]. The work addresses the non-differentiability of traditional rendering pipelines (rasterization and ray tracing) which rely on discrete operations like z-buffering and ray-object intersection [S2, unofficial]. By framing rendering as a feed-forward CNN, RenderNet enables the use of gradient-based optimization for inverse graphics problems such as novel view synthesis, pose prediction, and image-based 3D shape reconstruction [S2, unofficial]. It is cited in reviews of neural rendering and voxel-based scene representations [S1, unofficial][S3, unofficial].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S3] State of the Art on Neural Rendering., https://arxiv.org/abs/2004.03805, fetched 2026-10-27 (unofficial)
