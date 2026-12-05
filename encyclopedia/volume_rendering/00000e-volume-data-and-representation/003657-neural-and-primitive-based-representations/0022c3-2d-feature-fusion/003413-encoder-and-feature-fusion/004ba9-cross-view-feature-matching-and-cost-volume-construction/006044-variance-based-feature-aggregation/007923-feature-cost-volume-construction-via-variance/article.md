# Feature Cost Volume Construction via Variance


## Overview
This method constructs a multi-view feature cost volume by warping features from source views into a reference camera frustum and fusing them using the statistical variance across views to measure multi-view consistency [S1]. It differs from mean-based aggregation by using variance as the fusion metric, which inherently penalizes inconsistent features and highlights regions of occlusion or view-dependent effects [S1].

## How it works
**Inputs:**
*   A set of $N$ input images $\{I_j\}_{j=1}^N$, where $I_1$ is the reference view and $I_{j>1}$ are source views [S1].
*   Camera parameters for each view: intrinsic matrix $K$ and extrinsic transformation $T$ (relative to the reference view) [S1].
*   Depth hypothesis range: Not given in the sources [S1].

**Outputs:**
*   A refined feature cost volume $C$ [S1].
*   A depth map for the reference view $I_1$ [S1].

**Data Structures:**
*   **Warped Feature Volumes:** A set of 3D volumes $\{V_j\}_{j=1}^N$, where each $V_j$ has dimensions matching the reference frustum (height, width, depth steps) and the feature dimensionality of the 2D encoder [S1].
*   **Feature Cost Volume:** A 3D volume $C$ with the same spatial and depth dimensions as $V_j$, storing the variance value per voxel [S1].

**Steps:**

1.  **Feature Encoding:** Encode each input image $I_j$ using a shared 2D U-Net encoder to generate pixel-wise feature maps $F_j$ [S1].
2.  **Voxel Projection:** For each voxel position $x$ in the reference camera frustum, project its 3D coordinates into the 2D image plane of every source view $j$ using the intrinsic $K$ and extrinsic $T$ parameters [S1].
3.  **Feature Warping:** Query the pixel features from the encoded feature maps $F_j$ at the projected 2D coordinates using bilinear interpolation [S1]. This creates the warped feature volumes $\{V_j\}_{j=1}^N$ [S1].
4.  **Variance Fusion:** Compute the common feature cost volume $C$ by calculating the variance of the warped features across all $N$ views for each voxel [S1]. The formula is:
    $$C = \text{Var}(V_1, \dots, V_N) = \frac{\sum_{j=1}^N (V_j - \bar{V})^2}{N}$$
    where:
    *   $C$ is the common feature volume [S1].
    *   $V_j$ is the warped feature volume for view $j$ [S1].
    *   $N$ is the number of views [S1].
    *   $\bar{V}$ is the mean of the warped features across views, defined as $\bar{V} = \frac{1}{N}\sum_{j=1}^N V_j$ [S1].
    *   The subtraction $(V_j - \bar{V})$ and squaring are performed element-wise across the feature dimensions [S1].
5.  **Refinement:** Refine the feature cost volume $C$ using a 3D U-Net [S1].
6.  **Depth Output:** Output the final depth map for the reference view in a coarse-to-fine manner [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_variance_cost_volume(images, cameras, depth_steps, feature_dim, H, W, min_depth, max_depth):
    """
    Construct feature cost volume via variance.
    
    Args:
        images: List of N input images [I_1, ..., I_N].
        cameras: List of camera parameters [(K_1, T_1), ..., (K_N, T_N)].
                 T_j is the transformation from reference to view j.
        depth_steps: Number of depth hypotheses in the reference frustum.
        feature_dim: Dimensionality of the encoded features.
        H, W: Height and width of the reference view.
        min_depth, max_depth: Depth hypothesis range bounds.
        
    Returns:
        C: Refined feature cost volume.
        depth_map: Predicted depth map for reference view.
    """
    N = len(images)
    
    # Step 1: Feature Encoding
    # Shared 2D U-Net encoder (architecture details not given in sources)
    encoder = Shared2DUNet()
    features = [encoder(img) for img in images]
    
    # Step 2 & 3: Voxel Projection and Feature Warping
    # Initialize warped feature volumes: list of N arrays of shape [H, W, depth_steps, feature_dim]
    warped_volumes = []
    for j in range(N):
        K_j, T_j = cameras[j]
        V_j = [[[ [0.0] * feature_dim for _ in range(depth_steps)] for _ in range(W)] for _ in range(H)]
        for d in range(depth_steps):
            Z_d = min_depth + d * (max_depth - min_depth) / (depth_steps - 1)
            for y in range(H):
                for x in range(W):
                    # 1. Unproject pixel (x, y) at depth Z_d to 3D in reference frame
                    P_ref = unproject_pixel(x, y, Z_d, cameras[0][0])
                    # 2. Transform to source view frame
                    P_src = T_j @ P_ref
                    # 3. Project to 2D image coordinates in source view
                    uv_src = project_to_pixel(P_src, K_j)
                    # 4. Bilinear interpolation from feature map F_j
                    V_j[y][x][d] = bilinear_interpolate(features[j], uv_src)
        warped_volumes.append(V_j)
        
    # Step 4: Variance Fusion
    # Compute mean across views
    mean_features = [[[ [0.0] * feature_dim for _ in range(depth_steps)] for _ in range(W)] for _ in range(H)]
    for j in range(N):
        for y in range(H):
            for x in range(W):
                for d in range(depth_steps):
                    for f in range(feature_dim):
                        mean_features[y][x][d][f] += warped_volumes[j][y][x][d][f]
    for y in range(H):
        for x in range(W):
            for d in range(depth_steps):
                for f in range(feature_dim):
                    mean_features[y][x][d][f] /= N
                    
    # Compute variance: C = sum((V_j - mean)^2) / N
    C_raw = [[[ [0.0] * feature_dim for _ in range(depth_steps)] for _ in range(W)] for _ in range(H)]
    for j in range(N):
        for y in range(H):
            for x in range(W):
                for d in range(depth_steps):
                    for f in range(feature_dim):
                        diff = warped_volumes[j][y][x][d][f] - mean_features[y][x][d][f]
                        C_raw[y][x][d][f] += diff * diff
    for y in range(H):
        for x in range(W):
            for d in range(depth_steps):
                for f in range(feature_dim):
                    C_raw[y][x][d][f] /= N
                    
    # Step 5: Refinement
    refiner = 3DUNet()
    C = refiner(C_raw)
    
    # Step 6: Depth Output
    # Coarse-to-fine depth prediction from C (implementation details not given in sources)
    depth_map = depth_predictor(C)
    
    return C, depth_map

def unproject_pixel(u, v, z, K):
    """Unproject 2D pixel to 3D point in camera frame given depth z."""
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    return [x, y, z, 1.0]

def project_to_pixel(P, K):
    """Project 3D point to 2D pixel coordinates."""
    P_cam = P[:3]
    u = K[0][0] * P_cam[0] / P_cam[2] + K[0][2]
    v = K[1][1] * P_cam[1] / P_cam[2] + K[1][2]
    return [u, v]

def bilinear_interpolate(feature_map, uv):
    """Bilinear interpolation of feature map at continuous coordinates uv."""
    u, v = uv
    u0, u1 = int(u), int(u) + 1
    v0, v1 = int(v), int(v) + 1
    du, dv = u - u0, v - v0
    # Clamp coordinates to image bounds
    u0, u1 = max(0, min(u0, W-2)), max(0, min(u1, W-1))
    v0, v1 = max(0, min(v0, H-2)), max(0, min(v1, H-1))
    f00 = feature_map[v0][u0]
    f01 = feature_map[v0][u1]
    f10 = feature_map[v1][u0]
    f11 = feature_map[v1][u1]
    return [(1-du)*(1-dv)*f00[f] + du*(1-dv)*f01[f] + (1-du)*dv*f10[f] + du*dv*f11[f] for f in range(feature_dim)]
```

**Parameters:**
*   $N$: Number of input views. Typical values depend on the dataset (e.g., 3-5 for few-shot, more for dense capture) [S1].
*   Depth hypothesis range: Not given in the sources [S1].
*   Feature dimension: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Occlusions:** Variance is high in occluded regions because features from different views will not match, which helps identify unreliable depth hypotheses [S1].

## Subtopics

### Mean-based Feature Aggregation
*   **What it is:** Fuses warped features by computing their mean across views [G].
*   **Difference:** Uses central tendency rather than dispersion [G].
*   **When to choose:** When views are highly consistent and occlusion handling is less critical [G].
*   **Link:** [Mean-based Feature Aggregation](18102-mean-based-feature-aggregation.md)

### Cross-View Feature Matching
*   **What it is:** Explicitly matches features between pairs of views using correlation or distance metrics [G].
*   **Difference:** Does not construct a single fused volume via variance; instead, builds a cost volume based on pairwise similarities [G].
*   **When to choose:** When explicit matching scores are preferred over statistical aggregation [G].
*   **Link:** [Cross-View Feature Matching and Cost Volume Construction](18102-cross-view-feature-matching-and-cost-volume-construction.md)

## Operating characteristics
*   **Time Complexity:** Dominated by the 2D U-Net encoding ($O(N \cdot H \cdot W)$) and the warping/refinement steps. Variance computation is linear in $N$ and feature dimension [G].
*   **Memory Complexity:** Requires storing $N$ warped feature volumes plus the cost volume. Memory usage scales linearly with $N$ and the depth hypothesis count [G].
*   **Strengths:** Unsupervised learning capability; handles view-dependent effects and occlusions via variance [S1].
*   **When to use:** Unsupervised multi-view stereo with neural rendering, especially when ground truth depth is unavailable [S1].

## Background
*   **Origin:** Proposed in RC-MVSNet, which builds on differentiable volumetric rendering and the CasMVSNet architecture [S1].
*   **History:** Follows approaches that use 2D CNN encoders for novel view synthesis with few input images [S1].
*   **Usage:** Used in unsupervised multi-view stereo networks to predict depth maps without ground truth supervision [S1].

## Sources
[S1] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
