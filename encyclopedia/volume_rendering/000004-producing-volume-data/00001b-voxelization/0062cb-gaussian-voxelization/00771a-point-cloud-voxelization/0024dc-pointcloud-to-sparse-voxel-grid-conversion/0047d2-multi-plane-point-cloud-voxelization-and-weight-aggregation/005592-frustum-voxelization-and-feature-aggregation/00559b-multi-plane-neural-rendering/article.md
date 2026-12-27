# Multi-plane Neural Rendering

Also called: 3D Convolutional Renderer, MPP Network, Multi-Plane Projection, Neural Volume Rendering Network, NPR-MPP, Neural Point Cloud Rendering via Multi-Plane Projection

## Overview
Multi-plane Neural Rendering (MPP) is a deep learning pipeline that renders images from raw 3D point clouds by projecting features into a layered 3D volume (camera frustum) instead of directly onto a 2D image plane, using a 3D CNN to produce multi-plane images blended by learned weights [S2]. It solves the problem of ghosting artifacts and temporal jittering caused by false visibility checks and noise interference when projecting directly to a 2D image plane, as seen in methods like Neural Point Graphics (NPG) [S2]. Unlike NPG, which ignores visibility and suffers from noise, MPP maintains all features from points in the field-of-view within a 3D volume, allowing the network to learn visibility and handle occlusions appropriately [S2]. It builds on [Frustum Voxelization and Feature Aggregation](15511-frustum-voxelization-and-feature-aggregation.md) by defining the specific aggregation rules and the subsequent 3D CNN architecture used to decode the volume into images [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw 3D point cloud of a scene. Each point has a 3D position and an 11-dimensional feature vector [S2].
*   **Output:** Image or image sequences from a novel view or trajectory [S2].

**Data Structures:**
1.  **Point Feature:** An 11-dimensional vector per point [S2].
    *   Dimensions 0–7: Learnable appearance feature (8 dimensions) [S2]. Initialized to 0.5 for the first 5 dimensions, RGB (3 dimensions) for the next 3 [S2]. Only these first 8 dimensions are updated during training [S2].
    *   Dimensions 8–10: Normalized view direction vector (3 dimensions) between the camera position and the point [S2]. This is not trainable [S2].
2.  **3D Feature Volume:** A tensor of shape $P \times H \times W \times 11$ containing aggregated point features [S2].
3.  **Network Input:** The 3D Feature Volume concatenated with the normalized view direction vector [S2].
4.  **Network Output:** A tensor of shape $P \times H \times W \times 4$, containing RGB (3 channels) and blending weight (1 channel) per plane [S2].

**Parameters:**
*   $P$: Pre-defined number of depth planes/frustum voxels along the z-axis. Typical value: 32 [S2].
*   $H, W$: Image dimensions. Not given in the sources.
*   $a, b$: Aggregation weight parameters controlling the influence of camera distance and pixel center distance in the pooling operator. Typical values: $a=1, b=1$ [S2].
*   `use_dilation`: Boolean flag to enable dilation rate $[1,2,2]$ in the bottleneck convolution. Default: True [S2].

**Steps:**
1.  **Feature Initialization:** For each point in the input point cloud, initialize the 11-dimensional feature vector as described in Data Structures [S2].
2.  **Voxelization and Aggregation:**
    a. Define the camera frustum based on the target view's projection matrix, near plane (minimum depth of projected points), and far plane (maximum depth) [S2].
    b. Divide the frustum into $P \times H \times W$ voxels [S2].
    c. For each voxel, aggregate features from points inside it using a weighted pooling operator $\psi$ [S2].
    d. The aggregation weight $w$ for a point is determined by its distance to the camera and its distance to the pixel center, controlled by parameters $a$ and $b$ [S2].
    e. Store the aggregated feature vector in the corresponding voxel of the 3D Feature Volume [S2].
3.  **Network Forward Pass:**
    a. Concatenate the 3D Feature Volume with the normalized view direction vector to form the input tensor [S2].
    b. Pass the input through a U-Net-like 3D CNN backbone [S2].
    c. The network predicts RGB images $I_p$ and blending weights $\alpha_p$ for each plane $p$ [S2].
4.  **Rendering:**
    a. Composite the multi-plane images using the learned weights:
       $$ I = \sum_{p} I_p \cdot \alpha_p $$
       where $I_p$ is the RGB image for plane $p$ and $\alpha_p$ is the blending weight [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def multi_plane_neural_rendering(point_cloud, camera_extrinsics, camera_intrinsics, H, W, P, use_dilation=True):
    """
    Renders an image from a point cloud using multi-plane projection.
    
    Args:
        point_cloud: Array of shape (N, 3) containing 3D coordinates.
        camera_extrinsics: 4x4 matrix [R|t] for the target view.
        camera_intrinsics: 3x3 intrinsic matrix K.
        H, W: Output image height and width.
        P: Number of depth planes.
        use_dilation: Boolean for dilation in bottleneck layer.
        
    Returns:
        rendered_image: Array of shape (H, W, 3).
    """
    
    # Step 1: Transform points to camera space
    R = camera_extrinsics[:3, :3]
    t = camera_extrinsics[:3, 3]
    points_cam = (R @ point_cloud.T).T + t  # (N, 3)
    
    # Step 2: Initialize Point Features (N, 11)
    N = point_cloud.shape[0]
    point_features = np.zeros((N, 11))
    point_features[:, :5] = 0.5
    # point_features[:, 5:8] = point_colors  # Assumed available from input
    view_dirs = -points_cam / (np.linalg.norm(points_cam, axis=1, keepdims=True) + 1e-8)
    point_features[:, 8:11] = view_dirs
    
    # Step 3: Voxelization and Aggregation
    depths = points_cam[:, 2]
    min_depth, max_depth = np.min(depths), np.max(depths)
    volume = np.zeros((P, H, W, 11))
    weight_sum = np.zeros((P, H, W, 1))
    
    for i in range(N):
        x, y, z = points_cam[i]
        if z <= 0: continue
        u = camera_intrinsics[0, 0] * x / z + camera_intrinsics[0, 2]
        v = camera_intrinsics[1, 1] * y / z + camera_intrinsics[1, 2]
        if not (0 <= u < W and 0 <= v < H): continue
        u, v = int(u), int(v)
        
        depth_ratio = (z - min_depth) / (max_depth - min_depth + 1e-8)
        p_idx = int(np.clip(depth_ratio * P, 0, P - 1))
        
        # Aggregation weight controlled by a and b [S2]
        dist_cam = z
        dist_pixel = np.sqrt((u - W/2)**2 + (v - H/2)**2)
        a, b = 1.0, 1.0
        w = 1.0 / (dist_cam**a + dist_pixel**b + 1e-8)
        
        volume[p_idx, v, u] += w * point_features[i]
        weight_sum[p_idx, v, u] += w
        
    volume = volume / (weight_sum + 1e-8)
    
    # Step 4: Network Input: Concatenate volume with view direction
    camera_forward = np.array([0.0, 0.0, 1.0])
    view_dir_vol = np.broadcast_to(camera_forward, (P, H, W, 3))
    input_tensor = np.concatenate([volume, view_dir_vol], axis=-1)  # (P, H, W, 14)
    
    # Step 5: 3D CNN Forward Pass (U-Net-like architecture [S2])
    skips = []
    
    # Encoder
    x = conv3d(input_tensor, 16, (1,1,1), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,2,2), stride=2)
    x = conv3d(x, 32, (3,3,3), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,1,1), stride=(2,1,1))
    x = conv3d(x, 32, (3,3,3), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,2,2), stride=2)
    x = conv3d(x, 64, (3,3,3), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,1,1), stride=(2,1,1))
    x = conv3d(x, 64, (3,3,3), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,2,2), stride=2)
    x = conv3d(x, 128, (3,3,3), activation='LReLU')
    skips.append(x)
    x = pool3d(x, (2,2,2), stride=2)
    
    # Bottleneck with dilation [S2]
    dilation = [1,2,2] if use_dilation else [1,1,1]
    x = conv3d(x, 128, (1,3,3), dilation=dilation, activation='LReLU')
    
    # Decoder with skip connections
    x = upsample3d(x, (2,2,2), stride=2)
    x = concat(x, skips.pop())
    x = conv3d(x, 128, (3,3,3), activation='LReLU')
    x = upsample3d(x, (2,1,1), stride=(2,1,1))
    x = concat(x, skips.pop())
    x = conv3d(x, 64, (3,3,3), activation='LReLU')
    x = upsample3d(x, (2,2,2), stride=2)
    x = concat(x, skips.pop())
    x = conv3d(x, 64, (3,3,3), activation='LReLU')
    x = upsample3d(x, (2,1,1), stride=(2,1,1))
    x = concat(x, skips.pop())
    x = conv3d(x, 32, (3,3,3), activation='LReLU')
    x = upsample3d(x, (2,2,2), stride=2)
    x = concat(x, skips.pop())
    x = conv3d(x, 32, (3,3,3), activation='LReLU')
    
    # Output
    color = conv3d(x, 3, (1,1,1), activation='linear')  # (P, H, W, 3)
    alpha = conv3d(x, 1, (1,1,1), activation='linear')   # (P, H, W, 1)
    
    # Step 6: Rendering: Blend multi-plane images [S2]
    alpha = np.exp(alpha) / np.sum(np.exp(alpha), axis=0, keepdims=True) # Softmax over planes [G]
    rendered_image = np.sum(color * alpha, axis=0)
    return rendered_image

# Standard 3D convolution with padding to preserve spatial dimensions [G]
def conv3d(x, filters, kernel_size, activation='LReLU', dilation=[1,1,1]):
    # Applies 3D convolution with given filters, kernel size, and dilation rate.
    # Pads input to maintain spatial dimensions, applies activation function.
    pass

# Standard 3D max/average pooling [G]
def pool3d(x, kernel_size, stride):
    # Applies 3D pooling with given kernel size and stride.
    pass

# Standard 3D upsampling (e.g., trilinear or transposed convolution) [G]
def upsample3d(x, kernel_size, stride):
    # Upsamples 3D tensor by given stride factor.
    pass

def concat(x1, x2):
    return np.concatenate([x1, x2], axis=-1)
```

## Subtopics

### [ConvGLR](22005-convglr.md)
ConvGLR is a convolutional architecture for generalizable novel view synthesis that renders target views by operating on all camera rays jointly in a low-resolution latent space. It solves the problem of grainy artifacts common in single-ray methods by learning a global rendering operator directly from a 5-dimensional Plane Sweep Volume (PSV) representation, rather than predicting radiance/density fields or layered representations. Unlike its sibling [Multi-plane Neural Rendering](15529-multi-plane-neural-rendering.md), which uses a U-Net-like 3D CNN to predict multi-plane images, ConvGLR collapses the depth dimension progressively in a latent space to produce the final image without explicit alpha blending or volumetric integration.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S2].
*   **Memory Complexity:** Not given in the sources [S2].
*   **Measured Performance:** Evaluated on ScanNet and Matterport 3D datasets [S2]. Produces more stable renderings compared to previous methods, especially near object boundaries [S2]. Performs reasonably well given relatively sparse point clouds [S2].
*   **Strengths:** Robust to noisy and relatively sparse point clouds [S2]. Handles occlusions and noise appropriately by projecting to a layered 3D volume [S2]. Temporally more stable than methods like NPG [S2].
*   **Limitations:** Requires a point cloud as input.
*   **When to use:** When rendering from sparse or noisy point clouds and temporal stability is important [S2].
*   **When not to use:** Not given in the sources [S2].

## Background
Multi-plane Neural Rendering was introduced by Peng Dai, Yinda Zhang, Zhuwen Li, Shuaicheng Liu, and Bing Zeng in 2020 [S2]. It was presented at CVPR 2020 [S2]. The method addresses limitations of Neural Point Graphics (NPG) [S2], which projects features directly to 2D, ignoring visibility and suffering from noise [S2]. It builds on the concept of voxelization and feature aggregation from [Frustum Voxelization and Feature Aggregation](15511-frustum-voxelization-and-feature-aggregation.md) [S2].

## Sources
[S1] Multi-View Stereo Network Based on Attention Mechanism and Neural Volume Rendering, https://doi.org/10.3390/electronics12224603, fetched 2026-10-26
[S2] Neural Point Cloud Rendering via Multi-Plane Projection, https://doi.org/10.1109/cvpr42600.2020.00785, fetched 2026-10-30
[S3] https://github.com/Mayxmu/PCMP-NeRF, https://github.com/Mayxmu/PCMP_NeRF, fetched 2026-10-30 (unofficial)
