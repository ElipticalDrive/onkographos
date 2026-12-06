# Point-to-Ellipsoid Network (P2ENet)
Also called: Neural Elliptical Parameter Estimation, P2ENet, Sparse 3D Convolutional Network for Gaussian Parameters

## Overview
P2ENet is a feed-forward 3D sparse convolutional neural network that transforms a colored 3D point cloud into a set of 3D Gaussian primitives (ellipsoids) with estimated parameters, enabling high-quality, hole-free rendering without per-scene optimization [S1]. It differs from per-scene optimization methods by using a single trained network to predict Gaussian parameters directly from the input geometry, and it differs from sibling methods like [Point-to-Gaussian Generation](15582-point-to-gaussian-generation.md) by employing a UNet-like sparse 3D convolutional architecture that processes the global context of the voxelized point cloud rather than local point neighborhoods alone [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A frame of 3D point cloud $P = \{(p_i, c_i) | i = 1, \dots, N\}$, where each point has a 3D coordinate $p=(x,y,z)$ and an RGB color $c=(r,g,b)$ [S1].
*   **Output:** For each point, a set of 11 parameters defining a 3D Gaussian primitive: center offset $\delta = (\delta_x, \delta_y, \delta_z)$, scale parameters $\sigma_x, \sigma_y, \sigma_z$, quaternion rotation $q = (q_w, q_x, q_y, q_z)$, and opacity $o$ [S1]. The network may also estimate a surface normal $n$ [S1].

**Data Structures and Layout:**
1.  **Input Feature Vector:** For each point, the input feature vector consists of absolute coordinates, color, and coordinate residuals: $\{p = (x, y, z), c = (r, g, b), r = (\delta_x, \delta_y, \delta_z)\}$ [S1].
2.  **Voxel Grid:** A sparse 3D voxel grid representing the point cloud. The grid is pruned to maintain geometry consistent with the encoder's occupancy [S1].
3.  **Primitive Parameters:** The final output for each occupied point is the tuple $\langle G(p + \delta, \Sigma), o, c, n \rangle$ [S1].

**Steps:**
1.  **Adaptive Voxelization:**
    *   Determine a scaling factor such that the scaled point cloud has an average density of 1 point per voxel [S1].
    *   Voxelize the scaled point cloud with a voxel size of 1 [S1].
    *   Calculate coordinate residuals $\delta = (\delta_x, \delta_y, \delta_z)$ resulting from the voxelization process (the difference between the original point coordinate and the voxel center) [S1].
    *   Construct the input feature for each point as $\{p, c, \delta\}$ [S1].

2.  **Encoder (Downsampling):**
    *   Process the voxelized data using a UNet-like architecture with 3D convolutions [S1].
    *   Perform 3 downsampling layers. In each layer, take every $2 \times 2 \times 2$ voxels and aggregate them into one voxel [S1].
    *   The new voxel is conceptually at the center of the $2 \times 2 \times 2$ block and holds the mean feature of the non-empty voxels in that block [S1].
    *   This effectively enlarges the voxel size by a factor of $8^3$ (or $2^9$) across the three layers [S1].

3.  **Decoder (Upsampling):**
    *   Perform 3 upsampling layers symmetric to the encoder [S1].
    *   In each layer, use transposed 3D convolution. Each non-empty voxel in the input generates $2 \times 2 \times 2$ voxels in the output [S1].
    *   Prune the output voxel grid using the ground truth occupancy mask from the corresponding encoder voxel grid to ensure the geometry matches the original point cloud structure [S1].
    *   The last layer of the decoder contains the same set of points as the original point cloud [S1].

4.  **Parameter Prediction:**
    *   For each occupied point in the final decoder layer, extract the point's feature vector [S1].
    *   Pass the feature vector through a shared Multi-Layer Perceptron (MLP) to predict the 11 Gaussian parameters [S1].

**Formulas:**
The covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ is parameterized to guarantee positive semi-definiteness [S1]:
$$ \Sigma = R^T S^T S R $$
where:
*   $R$ is the rotation matrix derived from the predicted quaternion $q = (q_w, q_x, q_y, q_z)$ [S1].
*   $S = \text{diag}(\sigma_x, \sigma_y, \sigma_z)$ is a diagonal matrix of scale parameters [S1].

The final Gaussian primitive is defined as $G(p + \delta, \Sigma)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def p2enet(point_cloud):
    """
    point_cloud: List of tuples (p, c) where p=(x,y,z) and c=(r,g,b)
    Returns: List of tuples (center_offset, scales, quaternion, opacity) for each point
    """
    # Step 1: Adaptive Voxelization [S1]
    points = [p for p, c in point_cloud]
    colors = [c for p, c in point_cloud]
    
    # Determine scaling factor for 1 point per voxel density [G]
    bounds_min = np.min(points, axis=0)
    bounds_max = np.max(points, axis=0)
    volume = np.prod(bounds_max - bounds_min)
    scale_factor = (len(points) / volume) ** (1.0 / 3.0)
    scaled_points = [np.array(p) * scale_factor for p in points]
    
    # Voxelize with voxel size 1 [S1]
    voxel_size = 1.0
    voxel_coords = [np.floor(p / voxel_size).astype(int) for p in scaled_points]
    voxel_centers = [c * voxel_size for c in voxel_coords]
    
    # Calculate coordinate residuals (voxel offsets) [S1]
    voxel_residuals = [scaled_points[i] - voxel_centers[i] for i in range(len(scaled_points))]
    
    # Input feature: absolute coords, color, residuals [S1]
    input_features = list(zip(scaled_points, colors, voxel_residuals))
    
    # Step 2: Encoder (3 Downsampling Layers) [S1]
    encoder_layers = []
    current_voxels = list(set(voxel_coords))
    current_features = [input_features[i] for i in range(len(input_features))]
    
    for _ in range(3):
        # Group 2x2x2 voxels, aggregate to one with mean feature of non-empty [S1]
        grouped = {}
        for v, f in zip(current_voxels, current_features):
            key = (v[0]//2, v[1]//2, v[2]//2)
            grouped.setdefault(key, []).append(f)
        new_voxels = list(grouped.keys())
        new_features = [np.mean(group, axis=0) for group in grouped.values()]
        encoder_layers.append((new_voxels, new_features))
        current_voxels, current_features = new_voxels, new_features
        
    # Step 3: Decoder (3 Upsampling Layers) [S1]
    for i in range(3):
        # Transposed conv: each non-empty voxel generates 2x2x2 [S1]
        new_voxels = []
        new_features = []
        for v, f in zip(current_voxels, current_features):
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        new_voxels.append((v[0]*2+dx, v[1]*2+dy, v[2]*2+dz))
                        new_features.append(f)
        
        # Prune using encoder occupancy mask [S1]
        encoder_occ = set(encoder_layers[2-i][0])
        pruned_voxels = [v for v in new_voxels if v in encoder_occ]
        current_voxels = pruned_voxels
        current_features = [f for v, f in zip(new_voxels, new_features) if v in encoder_occ]
        
    # Step 4: Parameter Prediction [S1]
    # Last layer matches original point cloud set [S1]
    predictions = []
    for feat in current_features:
        # Shared MLP predicts 11 parameters: delta(3), sigma(3), q(4), o(1) [S1]
        # Implementation depends on trained weights [G]
        params = apply_mlp(feat)
        center_offset = params[0:3]
        scales = params[3:6]
        quaternion = params[6:10]
        opacity = params[10]
        predictions.append((center_offset, scales, quaternion, opacity))
    return predictions

def apply_mlp(features):
    # Standard MLP forward pass with trained weights [G]
    return np.tanh(features)
```

**Parameters and Typical Values:**
*   **Voxelization Density:** 1 point per voxel [S1].
*   **Voxel Size:** 1 (after scaling) [S1].
*   **Encoder Layers:** 3 downsampling layers [S1].
*   **Decoder Layers:** 3 upsampling layers [S1].
*   **Splatting Boundary:** 3 times the standard deviation of the Gaussian [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The parameterization $\Sigma = R^T S^T S R$ guarantees positive semi-definiteness, avoiding invalid covariance matrices [S1].
*   **Geometry Preservation:** The decoder pruning step is critical to ensure the output voxel grid matches the input geometry; without it, transposed convolutions may introduce artifacts or incorrect occupancy [S1].
*   **Input Preprocessing:** Point clouds should be preprocessed to remove noise and outliers before input [S1].

## Subtopics

### Point-to-Gaussian Generation
A sibling method that transforms point clouds into Gaussian ellipsoids. It uses the same variance function as the mesh converter but determines distance based on point proximity, whereas P2ENet uses a global sparse convolutional network. [Point-to-Gaussian Generation](15582-point-to-gaussian-generation.md)

## Operating characteristics
*   **Time Complexity:** Real-time processing is achieved on high-end GPUs (e.g., RTX 4090) for high-density point clouds [S1]. The sparse convolution approach is more efficient than nearest-neighbor based methods like DGCNN or PointNet++ for large-scale point clouds [S1].
*   **Memory Complexity:** Efficient handling of large point clouds with millions of points on GPU due to sparse data structures [S1].
*   **Strengths:** No per-scene optimization required; hole-free rendering; supports normal map generation for relighting and meshing; real-time performance [S1].
*   **Limitations:** Requires a trained neural network and cannot be applied to unseen domains without retraining [S1].
*   **When to Use:** When rendering dynamic point cloud video or large static point clouds with high quality and speed, and when per-scene optimization is prohibitive [S1].

## Background
P2ENet was introduced in "Low Latency Point Cloud Rendering with Learned Splatting" (2024) [S1]. It builds on the concept of 3D Gaussian splatting [15] and aims to overcome the need for per-scene optimization by using a feed-forward neural network. The method leverages the Minkowski Engine for efficient 3D sparse convolutions [S1]. It is designed for rendering 3D point cloud data captured by RGB-D cameras, LiDAR, or multi-view reconstruction [S1].

## Sources
[S1] Low Latency Point Cloud Rendering with Learned Splatting, https://doi.org/10.1109/cvprw63382.2024.00584, fetched 2026-10-26
