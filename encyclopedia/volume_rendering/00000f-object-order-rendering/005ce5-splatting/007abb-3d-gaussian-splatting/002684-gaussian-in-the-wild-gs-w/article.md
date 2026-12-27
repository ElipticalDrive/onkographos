# Gaussian in the Wild (GS-W)
Also called: GS-W, Intrinsic and Dynamic Appearance Fusion

## Overview
Gaussian in the Wild (GS-W) is a novel view synthesis method for unconstrained image collections that explicitly separates scene appearance into intrinsic material properties and dynamic environmental factors (such as illumination and weather) per 3D Gaussian point [S2]. It differs from standard 3D Gaussian Splatting and NeRF-based methods by avoiding global latent embeddings, which allows it to capture local high-frequency changes without blurring intrinsic textures with dynamic variations [S2]. The method employs adaptive sampling from image features and 2D visibility maps to mitigate transient occlusions and photometric variations [S1][S2].

## How it works
### Inputs and Outputs
- **Inputs**: A set of unconstrained 2D images with known camera poses (extrinsics and intrinsics) [S2].
- **Outputs**: A rendered image from a novel viewpoint, and implicitly, the optimized 3D Gaussian scene representation [S2].

### Data Structures
The scene is represented as a collection of $M$ 3D Gaussian points $GP$ [S2]. Each Gaussian point $i$ stores the following attributes:
1. **Position** $X_i \in \mathbb{R}^3$: The center of the Gaussian [S2].
2. **Covariance** $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$: Modeled via a scaling matrix $S$ and rotation matrix $R$ (stored as quaternion $q$) to ensure positive semi-definiteness during optimization [S2].
   - $\boldsymbol{\Sigma} = R S S^T R^T$ [S2].
3. **Intrinsic Appearance Feature** $s_{f}^i \in \mathbb{R}^d$: A learnable vector representing the static material properties of the point [S2].
4. **Dynamic Appearance Feature** $d_{f}^i \in \mathbb{R}^d$: A feature vector sampled from image features, representing dynamic environmental factors [S2].
5. **Opacity** $\alpha_i$: Controls transparency [S2].
6. **View-dependent Color**: Derived from the fused appearance feature and view direction via an MLP [S2].

### Rendering Pipeline
1. **Projection**: Each 3D Gaussian $i$ is projected onto the 2D image plane [S2]. The 3D covariance $\boldsymbol{\Sigma}_i$ is transformed into the 2D screen space covariance $\boldsymbol{\Sigma}'_i$ using the affine approximation of the projective transformation $J$ and the view matrix $W$ [S2]:
   $$ \boldsymbol{\Sigma}'_i = J W \boldsymbol{\Sigma}_i W^T J^T $$
   The 2D Gaussian function is defined as:
   $$ G(x - X, \boldsymbol{\Sigma}) = e^{-\frac{1}{2}(x-X)^T \boldsymbol{\Sigma}^{-1}(x-X)} $$
   where $x$ is a point in space (or pixel coordinates) and $X$ is the Gaussian center [S2].

2. **Sorting**: Gaussian points are sorted by depth for each tile on the image plane [S2]. The image plane is divided into a grid of $16 \times 16$ tiles [S2].

3. **Alpha Blending**: For each pixel $px'$, the color $C(px')$ is aggregated from the sorted Gaussian points $GP_{px'}$ using alpha blending [S2]:
   $$ \sigma_i = G(px' - X_i, \boldsymbol{\Sigma}'_i) $$
   $$ C(px') = \sum_{i \in GP_{px'}} c_i \sigma_i \prod_{j=1}^{i-1} (1 - \sigma_j) $$
   where $c_i$ is the color of the $i$-th Gaussian point [S2].

### Appearance Modeling
The core innovation of GS-W is the separation and fusion of appearance features [S2].

1. **Feature Extraction**: Image features are extracted from a reference image using a U-Net model [S2]. These features are reshaped into $K$ feature maps and one projection feature map [S2].

2. **Dynamic Feature Sampling**: For each Gaussian point $GP_i$, dynamic appearance features $d_{f}^i$ are sampled from the extracted feature maps using an adaptive sampling strategy [S2]. This strategy allows each point to focus on local and detailed information more effectively [S2].

3. **Fusion**: The intrinsic appearance feature $s_{f}^i$ (learnable per point) and the sampled dynamic appearance feature $d_{f}^i$ are fused with the position $X_i$ using a fusion network $M_f$ [S2]. The network $M_f$ is composed of two Multi-Layer Perceptrons (MLPs) [S2]:
   $$ a_{f}^i = M_f(s_{f}^i, d_{f}^i, X_i) $$
   where $a_{f}^i$ is the holistic appearance feature [S2].

4. **Color Decoding**: The fused appearance feature $a_{f}^i$ and the view direction $\phi$ are decoded by another MLP $M_c$ to obtain the final color $c_i$ of the Gaussian point [S2]:
   $$ c_i = M_c(a_{f}^i, \phi) $$

### Training and Optimization
1. **Initialization**: 3D Gaussian points $GP$ are initialized with positions $X$ extracted from a point cloud generated via Structure-from-Motion (SfM) from the input image set [S2].

2. **Loss Calculation**: The loss is computed between the rendered image $I_r$ and the ground truth reference image $I_{gt}$ [S2]. To mitigate the impact of transient occluders (e.g., moving people, vehicles), a 2D visibility map $V_M \in \mathbb{R}^{1 \times H \times W}$ obtained from a U-Net model facilitates accurate segmentation between transient and static objects [S2]. The loss is weighted by this visibility map [S2].

3. **Optimization**: All Gaussian attributes (position, covariance, opacity, intrinsic features $s_f^i$) are jointly optimized [S2]. The method employs point growth and pruning strategies based on gradients and opacity to manage the number of Gaussians [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def project_covariance(cov_3d, W, J):
    """Transform 3D covariance to 2D screen space: Sigma' = J W Sigma W^T J^T."""
    return J @ W @ cov_3d @ W.T @ J.T

def gaussian_2d_eval(pixel_pos, gauss_pos, cov_2d):
    """Evaluate 2D Gaussian at pixel position."""
    diff = gauss_pos - pixel_pos
    inv_cov = np.linalg.inv(cov_2d)
    exponent = -0.5 * diff.T @ inv_cov @ diff
    return math.exp(exponent)

def alpha_blend(sorted_gaussians, pixel_pos):
    """Aggregate color using alpha blending for a single pixel."""
    accum_alpha = 0.0
    color = np.zeros(3)
    for g in sorted_gaussians:
        sigma = gaussian_2d_eval(pixel_pos, g['pos'], g['cov_2d'])
        sigma = min(sigma, 0.99)
        color += g['color'] * sigma * (1.0 - accum_alpha)
        accum_alpha += sigma * (1.0 - accum_alpha)
    return color, accum_alpha

def tile_rasterize(projected_gaussians, width, height):
    """Tile-based alpha blending rasterizer."""
    image = np.zeros((height, width, 3))
    tile_size = 16
    for ty in range(0, height, tile_size):
        for tx in range(0, width, tile_size):
            tile_gaussians = [g for g in projected_gaussians 
                              if tx <= g['pos'][0] < tx + tile_size and 
                                 ty <= g['pos'][1] < ty + tile_size]
            tile_gaussians.sort(key=lambda g: g['depth'])
            for px in range(tx, min(tx + tile_size, width)):
                for py in range(ty, min(ty + tile_size, height)):
                    color, _ = alpha_blend(tile_gaussians, np.array([px, py]))
                    image[py, px] = color
    return image

def adaptive_sample(feature_maps, pos):
    # Sources do not specify the exact adaptive sampling mechanism.
    pass

def fusion_network(intrinsic, dynamic, pos):
    # Sources do not specify the MLP architecture for M_f.
    pass

def color_network(holistic, view_dir):
    # Sources do not specify the MLP architecture for M_c.
    pass

def gs_w_pipeline(reference_images, camera_poses, initial_point_cloud):
    gaussians = []
    for p in initial_point_cloud:
        gaussians.append({
            'pos': np.array(p[:3]),
            'cov_3d': np.eye(3),
            'opacity': 1.0,
            'intrinsic_feat': np.zeros(64),
            'dynamic_feat': np.zeros(64),
            'color': np.zeros(3)
        })
    for g in gaussians:
        g['intrinsic_feat'] = np.random.randn(64) * 0.01

    num_epochs = 1000
    image_width, image_height = 512, 512

    for epoch in range(num_epochs):
        for ref_img, cam_pose in zip(reference_images, camera_poses):
            # A. Feature Extraction
            # Sources do not specify U-Net architecture.
            img_features = np.random.rand(image_height, image_width, 64)
            feature_maps = np.split(img_features, 5, axis=-1)

            # B. Dynamic Feature Sampling
            for g in gaussians:
                homogenous = np.append(g['pos'], 1.0)
                clip = cam_pose['proj'] @ cam_pose['view'] @ homogenous
                pix_pos = clip[:2] / clip[2]
                g['dynamic_feat'] = adaptive_sample(feature_maps, pix_pos)

            # C. Appearance Fusion and Color Prediction
            for g in gaussians:
                holistic_feat = fusion_network(g['intrinsic_feat'], g['dynamic_feat'], g['pos'])
                view_direction = cam_pose['camera_center'] - g['pos']
                view_direction = view_direction / (np.linalg.norm(view_direction) + 1e-8)
                g['color'] = color_network(holistic_feat, view_direction)

            # D. Rasterization
            projected_gaussians = []
            for g in gaussians:
                cov_2d = project_covariance(g['cov_3d'], cam_pose['view'], cam_pose['proj'])
                homogenous = np.append(g['pos'], 1.0)
                clip = cam_pose['proj'] @ cam_pose['view'] @ homogenous
                pix_pos = clip[:2] / clip[2]
                projected_gaussians.append({
                    'pos': pix_pos,
                    'cov_2d': cov_2d,
                    'color': g['color'],
                    'opacity': g['opacity'],
                    'depth': g['pos'][2]
                })
            projected_gaussians.sort(key=lambda x: x['depth'])
            rendered_image = tile_rasterize(projected_gaussians, image_width, image_height)

            # E. Loss Computation with Visibility Map
            visibility_map = np.ones((image_height, image_width))
            loss = np.mean((rendered_image - ref_img) ** 2 * visibility_map)

            # F. Optimization Step
            # loss.backward() and optimizer.step() would follow in a deep learning framework
            pass

            # G. Point Management
            gaussians = [g for g in gaussians if g['opacity'] > 0.01]

    return gaussians
```

### Edge Cases and Pitfalls
- **Transient Occluders**: Without the 2D visibility map, moving objects (people, cars) cause artifacts like floating points or ghosting because the model attempts to reconstruct their geometry and appearance as static [S2][S3, unofficial].
- **Dynamic Variations**: Failing to separate intrinsic and dynamic features leads to blurring of material textures when lighting or weather changes, as the model conflates static properties with environmental effects [S2].
- **Local Detail**: Global appearance representations (common in NeRF) struggle with high-frequency local changes [S2]. GS-W's per-point adaptive sampling mitigates this [S2].

## Operating characteristics
- **Rendering Speed**: GS-W surpasses state-of-the-art NeRF-based methods in rendering speed by over 1000x [S2]. It matches real-time rendering speeds similar to standard 3D Gaussian Splatting (3DGS) on wild data [S1].
- **Quality**: Outperforms NeRF-based methods in reconstruction quality and detail, particularly in unconstrained environments with dynamic lighting and transient objects [S2].
- **Memory**: Requires storage for intrinsic features per Gaussian point, increasing memory usage compared to standard 3DGS which typically uses a single SH coefficient set or simple color per point [S2]. The exact memory overhead is not specified in the sources.
- **Strengths**: Handles unconstrained image collections (wild data) with varying illumination, weather, and transient occluders [S2]. Real-time rendering capability [S1].
- **Limitations**: Requires a U-Net for feature extraction and visibility map generation, adding complexity to the training pipeline [S2].

## Background
- **Origin**: Gaussian in the Wild (GS-W) was proposed to address the limitations of existing NeRF-based methods and standard 3DGS when applied to unconstrained image collections [S2]. Existing methods primarily focus on static scenes captured without transient occluders or dynamic appearance variations like changing sky, weather, and illumination [S2].
- **Key Insight**: The appearance of a point in the real world is determined by its intrinsic material properties and dynamic environmental impacts [S2]. Separating these allows for better reconstruction of static geometry and appearance while handling dynamic variations [S2].
- **Development**: GS-W builds upon the 3D Gaussian Splatting framework [16] (referenced as [S2] in the context of 3DGS) and introduces the appearance separation module, adaptive sampling, and visibility map handling [S2].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Gaussian in the Wild: 3D Gaussian Splatting for Unconstrained Image Collections, https://doi.org/10.1007/978-3-031-73116-7_20, fetched 2026-10-27
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
