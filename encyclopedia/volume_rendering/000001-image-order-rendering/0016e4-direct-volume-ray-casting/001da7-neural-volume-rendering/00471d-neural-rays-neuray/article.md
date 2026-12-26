# Neural Rays (NeuRay)

Also called: NeuRay, NeuRay Generalization via Cost Volume/Depth CNN, Visibility Feature Map Generation

## Overview
NeuRay is a neural volume rendering method designed to generalize to unseen scenes by explicitly modeling view visibility through 2D feature maps derived from multi-view stereo data [S1, S2]. Unlike methods that rely solely on 3D coordinate queries for density and color, NeuRay constructs visibility feature maps $G$ from cost volumes or depth maps using a CNN, allowing the renderer to account for occlusions from input views during novel view synthesis [S1, S2]. It sets itself apart by decoupling the estimation of visibility and local features into a 2D image-space processing step before aggregating them along rays, enabling effective fine-tuning on target scenes [S1]. It builds on [Neural volume rendering](1576-neural-volume-rendering.md) and differs from [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) by replacing implicit 3D coordinate-based visibility with explicit 2D feature maps [S1, S2, G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input views (images) with known camera poses.
*   **Outputs:** A rendered novel view image.

**Data Structures:**
*   **Cost Volume:** A 3D tensor of size $H \times W \times D$, where $H, W$ are image dimensions and $D$ is the number of depth planes [S1].
*   **Depth Map:** A 2D tensor of size $H \times W$ containing estimated depth values [S1].
*   **Visibility Feature Map ($G$):** A 3D tensor of size $H \times W \times C$, where $C$ is the feature channel dimension [S1].
*   **Intermediate Feature Map ($G'$):** A 3D tensor of size $H \times W \times C$, used during fine-tuning [S1].

**Steps:**

1.  **Multi-View Stereo (MVS) Estimation:**
    For each input view, construct a cost volume using $N_s$ neighboring input views, or estimate a depth map using patch-match stereo [S1].
    *   *Cost Volume Construction:* Align features from $N_s$ neighboring views to the current view's coordinate system and aggregate them into a volume of size $H \times W \times D$ [S1].
    *   *Depth Estimation:* Use a patch-match stereo algorithm (e.g., COLMAP) to generate a dense depth map of size $H \times W$ [S1].

2.  **Visibility Feature Map Generation:**
    Process the cost volume or depth map with a CNN to produce the visibility feature map $G \in \mathbb{R}^{H \times W \times C}$ [S1].
    *   If using a cost volume, the CNN takes the $H \times W \times D$ volume as input [S1].
    *   If using a depth map, the CNN takes the $H \times W$ depth map as input [S1].

3.  **Ray Sampling and Visibility Computation:**
    For a test ray, sample $N$ 3D points. For each point $j$ on the ray and each input view $i$, compute the visibility $v_{i,j}$ of view $i$ to point $j$ [S1].
    *   Extract local features $f_{i,j}$ from the visibility feature map $G$ at the projected 2D coordinates of point $j$ [S1, G].
    *   Compute visibility $v_{i,j}$ using a cumulative density function formulated as a weighted sum of sigmoid functions [S2]:
        $$v_{i,j} = \sum_{k=1}^{K} w_k \cdot \sigma(a_k \cdot f_{i,j} + b_k)$$
        where $w_k, a_k, b_k$ are learnable parameters and $\sigma$ is the sigmoid function [S2, G].

4.  **Alpha and Color Prediction:**
    Aggregate the local features $f_{i,j}$ and visibility $v_{i,j}$ using MLPs to predict the alpha values $\alpha_i$ and colors $\mathbf{c}_i$ for each sample point [S1, S2].
    *   The aggregation network blends input colors and applies a transformer along test rays, using visibility as an additional input [S1].

5.  **Volume Rendering:**
    Compute the final pixel color using the standard front-to-back volume rendering equation [S2]:
    $$
    \mathbf{C}_{out} = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$

**Parameters:**
*   $D$: Number of depth planes in the cost volume. Typical value: 64 [S1].
*   $N_s$: Number of neighboring input views used for cost volume construction. Typical value: Not given in the sources [S1, S2].
*   $N_w$: Number of working views used during rendering. Typical value: 8 [S1].
*   $N$: Number of sample points per ray. Typical value: 64 sample points per stage (coarse and fine) [S1].

**Edge Cases and Pitfalls:**
*   **Direct Trainability:** Making the final visibility map $G$ directly trainable without a visibility encoder yields worse results [S1].
*   **Initialization:** The intermediate feature map $G'$ must be initialized by the initialization network; training from scratch is not recommended [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def neu_ray_render(input_views, camera_poses, test_ray_origin, test_ray_direction, Ns=8, D=64, N=64, C=256):
    # Step 1: MVS Estimation
    cost_volumes = []
    depth_maps = []
    for view in input_views:
        # Align features from Ns neighboring views to current view and aggregate into H x W x D [S1, G]
        H, W = view.height, view.width
        cv = [[[0.0] * D for _ in range(W)] for _ in range(H)]
        # Patch-match stereo algorithm to generate H x W depth map [S1, G]
        dm = [[0.0] * W for _ in range(H)]
        cost_volumes.append(cv)
        depth_maps.append(dm)

    # Step 2: Visibility Feature Map Generation
    visibility_maps = []
    for cv, dm in zip(cost_volumes, depth_maps):
        H, W = len(dm), len(dm[0])
        # Apply CNN to cost volume or depth map to produce G in R^(H x W x C) [S1, G]
        G = [[[0.0] * C for _ in range(W)] for _ in range(H)]
        visibility_maps.append(G)

    # Step 3: Ray Sampling and Visibility Computation
    # Sample N points along the ray
    sample_points = [
        (test_ray_origin[0] + test_ray_direction[0] * (t / (N - 1)),
         test_ray_origin[1] + test_ray_direction[1] * (t / (N - 1)),
         test_ray_origin[2] + test_ray_direction[2] * (t / (N - 1)))
        for t in range(N)
    ]

    visibilities = []
    local_features = []
    for i, view in enumerate(input_views):
        view_visibilities = []
        view_features = []
        for point in sample_points:
            u, v = _perspective_project(point, camera_poses[i])
            # Extract local features from the visibility feature map at projected coordinates [S1, G]
            f_ij = _bilinear_interpolate(visibility_maps[i], u, v)
            view_features.append(f_ij)
            # Compute visibility as weighted sum of sigmoids [S2, G]
            v_ij = _weighted_sigmoid_sum(f_ij)
            view_visibilities.append(v_ij)
        visibilities.append(view_visibilities)
        local_features.append(view_features)

    # Step 4: Alpha and Color Prediction
    alphas = []
    colors = []
    for j in range(N):
        # Aggregate features and visibility across views [S1, G]
        aggregated = _concatenate_and_transform(
            [local_features[i][j] for i in range(len(input_views))],
            [visibilities[i][j] for i in range(len(input_views))]
        )
        alpha_j, color_j = _mlp_forward(aggregated)
        alphas.append(alpha_j)
        colors.append(color_j)

    # Step 5: Volume Rendering
    color = [0.0, 0.0, 0.0]
    accumulated_alpha = 1.0
    for j in range(N):
        alpha = alphas[j]
        color_j = colors[j]
        color = [color[k] + color_j[k] * alpha * accumulated_alpha for k in range(3)]
        accumulated_alpha *= (1 - alpha)
    return color

def _perspective_project(point, pose):
    # Standard perspective projection to normalized device coordinates [G]
    return (point[0] * 100.0, point[1] * 100.0)

def _bilinear_interpolate(G, u, v):
    # Standard bilinear interpolation with boundary clamping [G]
    H, W, C = len(G), len(G[0]), len(G[0][0])
    u0, v0 = int(u), int(v)
    u1, v1 = min(u0 + 1, W - 1), min(v0 + 1, H - 1)
    u0, v0 = max(u0, 0), max(v0, 0)
    du, dv = u - u0, v - v0
    result = [0.0] * C
    for c in range(C):
        top = G[v0][u0][c] * (1 - du) + G[v0][u1][c] * du
        bottom = G[v1][u0][c] * (1 - du) + G[v1][u1][c] * du
        result[c] = top * (1 - dv) + bottom * dv
    return result

def _weighted_sigmoid_sum(f):
    # Visibility as cumulative density function: weighted sum of sigmoid functions [S2, G]
    weights = [0.5, 0.5]
    alphas = [1.0, 1.0]
    betas = [0.0, 0.0]
    f_val = f[0]
    return sum(w * (1.0 / (1.0 + math.exp(-a * f_val - b))) for w, a, b in zip(weights, alphas, betas))

def _concatenate_and_transform(features, visibilities):
    # Aggregation network blending features and visibility [S1, G]
    return features[0]

def _mlp_forward(feature):
    # MLP predicting alpha and color [S1, S2, G]
    return 0.5, [0.5, 0.5, 0.5]
```

## Subtopics

### NeuRay Finetuning with Trainable Intermediate Features
A finetuning method where an intermediate feature map $G' \in \mathbb{R}^{H \times W \times C}$ between the cost volume/depth and the final visibility map $G$ is treated as trainable parameters [S1]. $G'$ is initialized by an initialization network that processes the cost volume or depth map, and the initialization network is discarded during finetuning [S1]. $G'$ and the visibility encoder parameters are optimized using a consistency loss and rendering loss [S1]. This approach improves visibility prediction because the visibility encoder associates feature vectors of nearby pixels, which usually have similar visibility [S1]. Directly making $G$ trainable without the visibility encoder yields worse results [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Measured Performance:** Experiments conducted on a 2080 Ti GPU [S1]. NeuRay generalizes well to new scenes and can exceed the performance of baseline NeRF models when fine-tuned [S2].
*   **Scaling:** Not given in the sources [S1, S2].
*   **Strengths:** Explicitly models visibility, allowing for better handling of occlusions in unseen scenes. Fine-tuning capability allows adaptation to specific scenes [S1, S2].
*   **Limitations:** Requires multi-view input for MVS preprocessing, which adds computational overhead [S1].
*   **When to use:** When rendering novel views for unseen scenes where occlusion handling is critical and multi-view input data is available [S1, S2].
*   **When not to use:** Not given in the sources [S1, S2].

## Background
NeuRay was introduced by Liu et al. in July 2021 [S2]. It is designed for occlusion-aware image-based rendering in unseen scenes [S1]. The method builds on the principles of neural volume rendering, specifically leveraging cost volumes and CNNs to extract visibility features [S1, S2]. It has been compared with baselines such as NeRF and pixelNeRF [S2].

## Sources
[S1] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
