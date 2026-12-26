# Instant-NGP

Also called: Hash-based NeRF Rendering Pipeline, Instant NGP-accelerated NeRF, Instant Neural Graphics Primitives, Instant Neural Graphics Primitives with a Multiresolution Hash Encoding, Instant neural graphics primitive-accelerated NeRF, Instant-NGP Hash-Based Rendering Pipeline, InstantNGP, InstantNGP-based NeRF

## Overview
Instant-NGP is a method for accelerating the training and rendering of Neural Radiance Fields (NeRFs) by replacing conventional positional encodings with a multi-resolution hash encoding and optimizing the rendering pipeline for real-time performance [S1, S3, S7]. It solves the prohibitive computational cost of traditional NeRFs, which require hours to days to train, by offloading representational burden from a deep MLP to efficient hash-table lookups and interpolation [S3, S7]. It sets itself apart from its siblings by combining this specific hash encoding with a fully-fused, shallow neural network and occupancy-grid-based ray marching, achieving speedups of up to 1000x compared to vanilla NeRF [S7].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera parameters (position, orientation, intrinsics), viewing direction $\mathbf{d}$, and a set of training images [S4, S7].
*   **Outputs:** Predicted density $\sigma$, color $\mathbf{c}$, and final pixel color $C(\mathbf{r})$ for rays $\mathbf{r}$ [S4].

**Data Structures:**
1.  **Multi-Resolution Hash Grids:** A set of $L$ resolution levels [S5, unofficial][S7]. Each level $\ell$ contains a hash table with $T$ entries [S5, unofficial][S7]. Each entry stores a trainable feature vector of dimension $F$ [S5, unofficial][S7].
2.  **Occupancy Grids:** Multiscale grids storing a single bit per voxel to indicate empty or non-empty space. These are updated during training based on density predictions [S7].
3.  **Neural Network:** A fully-fused MLP with 4 layers, each containing 64 neurons [S7]. (Note: Some sources describe a 3-layer variant with 64, 80, and 64 neurons [S2, unofficial]).

**Parameters:**
*   $L$: Number of resolution levels for features [S7].
*   $T$: Number of feature vectors (entries) in each hash grid [S7].
*   $F$: Dimensionality of the feature vectors [S7].
*   $\delta_i$: Distance between consecutive samples $s_{i+1}$ and $s_i$ along a ray [S4].

**Algorithm Steps:**

1.  **Ray Generation:** Generate rays $\mathbf{r}$ based on camera parameters and viewing direction [S4].
2.  **Occupancy-Guided Sampling:**
    *   Maintain multiscale occupancy grids where occupancy is stored as a single bit [S7].
    *   Sample points along the ray. Skip samples if the occupancy is too low (empty space) or if the ray is behind high-density areas [S7].
    *   This increases sampling speed by 10-100x compared to naive approaches [S7].
3.  **Hash Encoding (per sample point $\mathbf{x}$):**
    *   For each of the $L$ resolution levels:
        *   Identify the enclosing voxel for $\mathbf{x}$ at level $\ell$ [S3, S7].
        *   Identify the 8 vertices of this voxel [S4].
        *   Hash the coordinates of these 8 vertices to compute indices in the hash table of size $T$ [S3, S4]. The hash function uses the table size and scaling factors [S3].
        *   Retrieve the 8 trainable feature vectors from the hash table using these indices [S3, S4].
        *   Perform trilinear interpolation of these 8 vectors based on the continuous position of $\mathbf{x}$ within the voxel to obtain the interpolated feature vector $\mathbf{f}_\ell$ [S3, S4, S7].
    *   Concatenate the feature vectors $\mathbf{f}_\ell$ from all $L$ levels [S3, S7].
    *   Concatenate the viewing direction $\mathbf{d}$, encoded using spherical harmonics, to the concatenated features [S7].
4.  **MLP Inference:**
    *   Feed the concatenated feature vector into the fully-fused MLP [S4, S7].
    *   The MLP predicts the density $\sigma_i$ and color $\mathbf{c}_i$ for the sample [S4].
5.  **Volume Rendering:**
    *   Integrate the $N$ samples along the ray to compute the pixel color $C(\mathbf{r})$ [S4]:
        $$ C(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) \mathbf{c}_i $$
    *   Where the transmittance $T_i$ is:
        $$ T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j} $$
    *   Apply early ray termination to skip samples where transmittance is sufficiently low [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_vertex(vertex_coords, table_size):
    """Hashes a 3D vertex coordinate to a table index."""
    x, y, z = vertex_coords
    # Standard hash function for grid vertices [G]
    h = 0
    for c in [x, y, z]:
        h = (h + int(c * 1000)) * 2654435761
        h = h & 0xFFFFFFFF
    return h % table_size

def get_voxel_indices_and_fractions(x, level, grid_size):
    """Returns 8 voxel vertex coordinates and their trilinear interpolation weights."""
    ix = int(math.floor(x[0]))
    iy = int(math.floor(x[1]))
    iz = int(math.floor(x[2]))
    # Clamp to grid bounds
    ix = max(0, min(ix, grid_size - 1))
    iy = max(0, min(iy, grid_size - 1))
    iz = max(0, min(iz, grid_size - 1))
    
    fx = x[0] - ix
    fy = x[1] - iy
    fz = x[2] - iz
    
    vertices = [
        [ix, iy, iz], [ix+1, iy, iz], [ix, iy+1, iz], [ix+1, iy+1, iz],
        [ix, iy, iz+1], [ix+1, iy, iz+1], [ix, iy+1, iz+1], [ix+1, iy+1, iz+1]
    ]
    weights = [
        (1-fx)*(1-fy)*(1-fz), fx*(1-fy)*(1-fz), (1-fx)*fy*(1-fz), fx*fy*(1-fz),
        (1-fx)*(1-fy)*fz, fx*(1-fy)*fz, (1-fx)*fy*fz, fx*fy*fz
    ]
    return vertices, weights

def trilinear_interpolate(features, weights):
    """Trilinearly interpolates 8 feature vectors using given weights."""
    result = [0.0] * len(features[0])
    for i in range(8):
        for j in range(len(features[0])):
            result[j] += weights[i] * features[i][j]
    return result

def mlp_forward(input_vec, weights):
    """Forward pass through a 4-layer, 64-neuron MLP with ReLU activations."""
    x = input_vec
    for i in range(0, len(weights), 2):
        W = weights[i]
        b = weights[i+1]
        x = [sum(W[j][k] * x[k] for k in range(len(x))) + b[j] for j in range(len(b))]
        if i < len(weights) - 2:
            x = [max(0, v) for v in x]
    return x

def encode_direction_spherical_harmonics(direction, degree=3):
    """Encodes viewing direction using spherical harmonics up to degree 3."""
    x, y, z = direction
    # Standard SH basis functions [G]
    return [1.0, 0.0, 0.0, 0.0, z, 0.0, 0.0, x, 0.0, y, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

def hash_encode(x, L, T, F, hash_tables, grid_sizes):
    """Multi-resolution hash encoding for a 3D point."""
    concatenated_features = []
    for level in range(L):
        vertices, weights = get_voxel_indices_and_fractions(x, level, grid_sizes[level])
        table_indices = [hash_vertex(v, T) for v in vertices]
        features = [hash_tables[level][idx] for idx in table_indices]
        interpolated = trilinear_interpolate(features, weights)
        concatenated_features.append(interpolated)
    return concatenated_features

def render_ray(ray_origin, ray_direction, hash_tables, L, T, F, mlp_weights, occupancy_grids, grid_sizes, near, far, num_samples):
    """Renders a single ray using occupancy-guided sampling and volume rendering."""
    total_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    # Generate uniform samples along the ray segment [G]
    points = []
    for j in range(num_samples):
        t = near + (far - near) * j / (num_samples - 1)
        points.append([ray_origin[k] + ray_direction[k] * t for k in range(3)])
        
    for i, point in enumerate(points):
        if accumulated_transmittance < 1e-5:
            break
            
        # Check occupancy grid (simplified bit check) [G]
        occ_idx = int(point[0] * 64)
        if occ_idx < len(occupancy_grids) and not occupancy_grids[occ_idx]:
            continue
            
        features = hash_encode(point, L, T, F, hash_tables, grid_sizes)
        encoded_dir = encode_direction_spherical_harmonics(ray_direction)
        input_vec = features + encoded_dir
        output = mlp_forward(input_vec, mlp_weights)
        
        sigma = output[0]
        color = output[1:4]
        
        if i + 1 < num_samples:
            delta = math.sqrt(sum((points[i+1][k] - point[k])**2 for k in range(3)))
        else:
            delta = 0.0
            
        alpha = 1.0 - math.exp(-sigma * delta)
        contribution = [accumulated_transmittance * alpha * c for c in color]
        total_color = [total_color[k] + contribution[k] for k in range(3)]
        accumulated_transmittance *= (1.0 - alpha)
        
    return total_color
```

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Hash collisions are not explicitly handled. Multiple vertices may map to the same hash index. Because the feature vectors are trainable, vertices with higher gradients for the specific output dominate the optimization of that feature [S7].
*   **Reflective Surfaces:** Artifacts may appear as minor noise or blurry reconstructions on highly reflective surfaces [S2, unofficial].
*   **High Resolution Complexity:** While training is fast, rendering at high resolutions in complex scenes may still struggle to maintain consistent real-time performance (≥ 25 fps) due to the computational demand of alpha composition [S1].
*   **Dense Sampling:** Dependence on dense sampling can cause duplicate computation in areas with less information, influencing scalability [S1].

## Operating characteristics
*   **Time Complexity:** Training is accelerated by three orders of magnitude compared to vanilla NeRF, taking seconds (5–30s for typical scenes) [S5, unofficial][S7]. Rendering takes tens of milliseconds at 1920×1080 resolution [S6].
*   **Memory Complexity:** The memory usage is determined by the hash table size $T$ and feature dimension $F$ across $L$ levels. The method trades off quality, memory, and performance via these parameters [S7].
*   **Measured Performance:**
    *   Trains 300-400 times faster than NeRF with little to no difference in visual quality [S2, unofficial].
    *   Training time is 6-7 minutes on an NVIDIA Jetson TX2 [S2, unofficial].
    *   Occupancy grid sampling increases sampling speed by 10-100x [S7].
    *   The fully-fused neural network is 5-10x faster than a TensorFlow implementation [S7].
*   **Strengths:** Extremely fast training and rendering; suitable for consumer-grade GPUs and even onboard spacecraft hardware [S1][S2, unofficial].
*   **Limitations:** May not achieve consistent real-time performance (≥ 25 fps) at very high resolutions in complex scenes [S1]. Artifacts on reflective surfaces [S2, unofficial].
*   **When to use:** When rapid training and real-time or near-real-time rendering are required, and the scene is static or quasi-static [G].
*   **When not to use:** When absolute photorealism on highly reflective surfaces is critical, or when the scene is extremely complex and high-resolution real-time frame rates (≥ 25 fps) are mandatory [G].

## Background
Instant-NGP (Instant Neural Graphics Primitives) was introduced by NVIDIA researchers to address the slow training times of NeRFs [S1, S7]. It was designed to enable real-time training of NeRFs by breaking the process into three pillars: improved ray marching with occupancy grids, a smaller fully-fused neural network, and multi-resolution hash encoding [S7]. The method has become a foundational component for subsequent neural rendering techniques, such as Nerfacto in Nerfstudio [S7], and is used as a base model for applications like RealFusion [S8]. It has also been applied to 3D reconstruction of non-cooperative resident space objects [S2, unofficial].

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S2] 3D Reconstruction of Non-cooperative Resident Space Objects using Instant NGP-accelerated NeRF and D-NeRF, https://doi.org/10.48550/arxiv.2301.09060, fetched 2026-10-26 (unofficial)
[S3] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S4] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
[S5] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S6] Neural Rendering: Graphics Learned From Images, https://www.ultralytics.com/glossary/neural-rendering, fetched 2026-10-27
[S7] Instant-NGP - nerfstudio, https://docs.nerf.studio/nerfology/methods/instant_ngp.html, fetched 2026-10-29
[S8] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
