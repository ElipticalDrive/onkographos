# Semantics-Controlled Gaussian Splatting
## Overview
Semantics-Controlled Gaussian Splatting (SCGS) integrates semantic segmentation directly into the 3D Gaussian Splatting representation by assigning class IDs to individual Gaussians [S1]. It solves the problem of accurate scene editing and large-scale object removal in non-circular capturing setups, where traditional convex hull methods fail [S1]. Unlike sibling methods that rely on separate classifiers or feature similarity grouping, SCGS alters the rasterization process to allow direct classification in both 2D image space and 3D Gaussian space, enabling targeted removal of specific classes without feature-based ambiguity [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse point cloud (from COLMAP), camera poses, RGB images, and ground-truth semantic segmentation maps (continuous labels from SAM DEVA) [S1].
*   **Outputs:** Optimized 3D Gaussians with semantic class IDs, rendered RGB images, and rendered semantic maps [S1].

**Data Structures:**
Each Gaussian $G$ is defined by the standard 3D GS parameters plus a semantic attribute [S1]:
*   Center position: $\mathbf{x} \in \mathbb{R}^3$ [S1]
*   Covariance matrix: $\Sigma \in \mathbb{R}^{3 \times 3}$ (derived from rotation and scaling) [S1]
*   Density: $\sigma$ [S1]
*   Spherical Harmonics (SH) coefficients: $\mathbf{c}$ for RGB color [S1]
*   Semantic class ID: $s_i$ (assigned directly to the Gaussian) [S1]

**Numbered Steps:**

1.  **Initialization:** Initialize 3D Gaussians from a sparse point cloud. Each Gaussian $G$ is represented by its 3D center position $\mathbf{x}$, a 3D covariance matrix $\Sigma$, a density value $\sigma$, and SH coefficients for RGB [S1].

2.  **2D Rasterization (RGB):** Convert SH coefficients into RGB values. Splat Gaussians onto the 2D image plane using alpha blending to retrieve pixel color [S1]:
    $$ \text{RGB} = \sum_{i \in \mathcal{N}} T_i \alpha_i c_i $$
    where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance, $\alpha_i$ is opacity, and $c_i$ is the color [S1].

3.  **2D Rasterization (Semantic):** Perform a parallel rasterization process for the semantic map. Set SH components to zero to isolate semantic attributes from RGB. The segmentation value for a pixel is computed via alpha blending of class probabilities [S1]:
    $$ \text{SEGMENTATION} = \sum_{i \in \mathcal{N}} T_i \alpha_i \hat{s}_{ic} $$
    where $\hat{s}_{ic}$ is the predicted probability for class $c$ at pixel $i$ [S1].

4.  **Covariance Transformation:** Calculate the 2D rasterized Gaussian covariance $\Sigma'$ from the 3D covariance $\Sigma$ using the Jacobian $J$ of the affine approximation and the world-to-camera transformation matrix $W$ [S1]:
    $$ \Sigma' = J W \Sigma W^T J^T $$
    [S1]

5.  **Loss Computation:** Apply cross-entropy loss to supervise the 3D GS segmentation through the 2D loss function, enabling backpropagation of the segmentation map similarly to RGB values [S1]. The loss function is defined as:
    $$ \mathcal{L}_{seg} = - \sum_{i} (s_{ic} \log(\hat{s}_{ic})) $$
    where $s_{ic}$ is the ground truth segmentation for class $c$ at pixel $i$, and $\hat{s}_{ic}$ is the predicted probability [S1].

6.  **Object Removal (Inference):** For object removal, filter Gaussians using an indicator function to retain only those not belonging to the removed class ID $c_r$:
    $$ G_{new}(\mathbf{x}; \Sigma) = G(\mathbf{x}; \Sigma) \cdot I(s_i \neq c_r) $$
    where $I$ is the indicator function, ensuring only Gaussians not belonging to the removed class ID are retained [S1].

**Parameters:**
*   Hardware: Single RTX 4090 with 24GB VRAM [S1].
*   Other training hyperparameters: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   Traditional convex hull methods for object removal may remove too much of the scene or fail in non-circular capturing setups; SCGS avoids this by using direct class-based removal [S1].
*   Feature similarity issues in outdoor scenes with significant reflections are addressed by direct class assignment rather than feature space grouping [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scgs_render(gaussians, camera, image_width, image_height):
    """
    Renders RGB and Semantic maps for a single view.
    
    Args:
        gaussians: List of Gaussian dicts with keys: 'center', 'cov3d', 'opacity', 'sh_rgb', 'semantic_id'
        camera: Dict with key 'W2C' (4x4 world-to-camera matrix)
        image_width, image_height: int
        
    Returns:
        rgb_image: (H, W, 3)
        semantic_image: (H, W, C) Probability map over classes
    """
    # 1. Project Gaussians to 2D
    projected = []
    for g in gaussians:
        # Sigma' = J * W * Sigma * W^T * J^T [S1]
        cov2d = project_covariance(g['cov3d'], camera['W2C'])
        projected.append({
            'center': project_center(g['center'], camera['W2C']),
            'cov2d': cov2d,
            'opacity': g['opacity'],
            'sh_rgb': g['sh_rgb'],
            'semantic_id': g['semantic_id']
        })

    # 2. Rasterize RGB and Semantic in parallel [S1]
    rgb_image = alpha_blend_rasterize(projected, 'sh_rgb', 'opacity', image_width, image_height)
    semantic_image = alpha_blend_rasterize(projected, 'semantic_id', 'opacity', image_width, image_height)

    return rgb_image, semantic_image

def project_covariance(cov3d, W):
    # Sigma' = J * W * Sigma * W^T * J^T [S1]
    # J is the top-left 2x3 submatrix of W [G]
    J = [W[0][:3], W[1][:3]]
    return mat_mul(J, mat_mul(cov3d, mat_transpose(J)))

def project_center(center, W):
    # Homogeneous transformation and perspective division [G]
    homo = [
        W[0][0]*center[0] + W[0][1]*center[1] + W[0][2]*center[2] + W[0][3],
        W[1][0]*center[0] + W[1][1]*center[1] + W[1][2]*center[2] + W[1][3],
        W[2][0]*center[0] + W[2][1]*center[1] + W[2][2]*center[2] + W[2][3]
    ]
    return [homo[0]/homo[2], homo[1]/homo[2]]

def alpha_blend_rasterize(projected_gaussians, attr_key, alpha_key, width, height):
    # Initialize output image and transmittance buffer [G]
    image = [[0.0] * 3 for _ in range(height)]
    transmittance = [[1.0] * width for _ in range(height)]
    # Sort Gaussians back-to-front by depth [G]
    sorted_gs = sorted(projected_gaussians, key=lambda g: g['center'][1], reverse=True)
    for g in sorted_gs:
        pixels = get_pixel_coverage(g['center'], g['cov2d'], width, height)
        pdf = evaluate_gaussian(g['center'], g['cov2d'], pixels)
        alpha = g[alpha_key] * pdf
        alpha = min(alpha, 0.999) # Clamp to avoid numerical instability [G]
        attr = g[attr_key]
        for y, x in pixels:
            t = transmittance[y][x]
            a = alpha
            attr_val = attr
            # Front-to-back blending: C = sum(T_i * alpha_i * c_i) [S1]
            image[y][x] = [
                image[y][x][k] * (1.0 - a * t) + attr_val[k] * a * t
                for k in range(3)
            ]
            transmittance[y][x] *= (1.0 - a)
    return image

def get_pixel_coverage(center, cov2d, width, height):
    # Compute bounding box from 2D covariance eigenvalues [G]
    # Returns list of (y, x) tuples within the bounding box
    pass # Standard bounding box computation [G]

def evaluate_gaussian(center, cov2d, pixels):
    # Standard multivariate Gaussian PDF evaluation [G]
    return 1.0 # Placeholder for standard PDF math [G]

def mat_mul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Outperforms baseline using continuous labels from SAM DEVA on all tested outdoor scenes [S1]. On the 3D-OVS dataset, it outperforms existing work on one out of five scenes and performs competitively on others [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Enables accurate scene editing and extraction of large scene parts; works well in non-"circling" setups; avoids feature similarity issues in reflective outdoor scenes; allows direct removal of complete classes at a large scale [S1].
*   **Limitations:** Requires ground-truth semantic segmentation maps for training (continuous labels from SAM DEVA) [S1].
*   **When to use:** When accurate large-scale object removal or scene editing is required in non-circular capturing setups, especially for outdoor scenes with reflections [S1].
*   **When not:** When ground-truth semantic labels are unavailable, as the method relies on cross-entropy loss supervision [S1].

## Background
*   **Origin:** SCGS was introduced in the paper "Semantics-Controlled Gaussian Splatting for Outdoor Scene Reconstruction and Rendering in Virtual Reality" [S1].
*   **History and Development:** The method builds on 3D Gaussian Splatting [20] and addresses limitations in object removal for non-circular capturing setups [S1]. It diverges from traditional classification-based approaches [60, 63] by assigning class IDs directly during training [S1].
*   **Where it is used:** Outdoor scene reconstruction and rendering in Virtual Reality, specifically for scenarios where the user is surrounded by the virtual environment [S1].

## Sources
[S1] Semantics-Controlled Gaussian Splatting for Outdoor Scene Reconstruction and Rendering in Virtual Reality, https://doi.org/10.1109/vr59515.2025.00056, fetched 2026-10-30
