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
*   Covariance matrix: $\Sigma$ (parameterized as a rotation matrix and a scaling matrix) [S1]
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
import math

def scgs_render(gaussians, camera_W2C, image_width, image_height, num_classes):
    """
    Renders RGB and Semantic maps for a single view.
    Args:
        gaussians: List of dicts with keys: 'center' (3,), 'cov3d' (3,3), 'opacity' (float), 'sh_rgb' (3,), 'semantic_id' (int)
        camera_W2C: 4x4 world-to-camera matrix
        image_width, image_height: int
        num_classes: int
    Returns:
        rgb_image: (H, W, 3)
        semantic_image: (H, W, C) Probability map over classes
    """
    # 1. Project Gaussians to 2D [G]
    projected = []
    for g in gaussians:
        # Sigma' = J * W * Sigma * W^T * J^T [S1]
        # J is the top-left 2x3 submatrix of W [G]
        J = [camera_W2C[0][:3], camera_W2C[1][:3]]
        cov2d = mat_mul(J, mat_mul(g['cov3d'], mat_transpose(J)))
        # Homogeneous transform and perspective division [G]
        homo = [
            camera_W2C[0][0]*g['center'][0] + camera_W2C[0][1]*g['center'][1] + camera_W2C[0][2]*g['center'][2] + camera_W2C[0][3],
            camera_W2C[1][0]*g['center'][0] + camera_W2C[1][1]*g['center'][1] + camera_W2C[1][2]*g['center'][2] + camera_W2C[1][3],
            camera_W2C[2][0]*g['center'][0] + camera_W2C[2][1]*g['center'][1] + camera_W2C[2][2]*g['center'][2] + camera_W2C[2][3]
        ]
        center_2d = [homo[0]/homo[2], homo[1]/homo[2]]
        projected.append({
            'center': center_2d, 'cov2d': cov2d, 'opacity': g['opacity'],
            'sh_rgb': g['sh_rgb'], 'semantic_id': g['semantic_id']
        })

    # 2. Sort back-to-front by depth [G]
    projected.sort(key=lambda g: g['center'][1], reverse=True)

    # 3. Initialize buffers [G]
    rgb_image = [[0.0, 0.0, 0.0] for _ in range(image_height)]
    semantic_image = [[0.0] * num_classes for _ in range(image_height)]
    transmittance = [[1.0] * image_width for _ in range(image_height)]

    # 4. Rasterize RGB and Semantic in parallel [S1]
    for g in projected:
        cov2d = g['cov2d']
        det = cov2d[0][0]*cov2d[1][1] - cov2d[0][1]*cov2d[1][0]
        inv_det = 1.0 / det if det != 0 else 1e-6
        inv_cov = [[cov2d[1][1]*inv_det, -cov2d[0][1]*inv_det], [-cov2d[1][0]*inv_det, cov2d[0][0]*inv_det]]
        cx, cy = g['center']
        spread = 2.0 * max(cov2d[0][0], cov2d[1][1])
        x_min = max(0, int(cx - spread))
        x_max = min(image_width, int(cx + spread))
        y_min = max(0, int(cy - spread))
        y_max = min(image_height, int(cy + spread))

        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dx, dy = x - cx, y - cy
                quad = dx*inv_cov[0][0]*dx + 2.0*dx*inv_cov[0][1]*dy + dy*inv_cov[1][0]*dx + dy*inv_cov[1][1]*dy
                pdf = 0.5 * math.exp(-0.5 * quad) / math.pi
                alpha = g['opacity'] * pdf
                alpha = min(alpha, 0.999) # Clamp to avoid numerical instability [G]
                t = transmittance[y][x]
                # Front-to-back blending: C = sum(T_i * alpha_i * c_i) [S1]
                for k in range(3):
                    rgb_image[y][x][k] += t * alpha * g['sh_rgb'][k]
                # Semantic blending: SEGMENTATION = sum(T_i * alpha_i * s_ic) [S1]
                sem_vec = [0.0] * num_classes
                sem_vec[g['semantic_id']] = 1.0
                for c in range(num_classes):
                    semantic_image[y][x][c] += t * alpha * sem_vec[c]
                transmittance[y][x] *= (1.0 - alpha)

    return rgb_image, semantic_image

def scgs_remove_class(gaussians, class_id_to_remove):
    """
    Filters Gaussians by class ID using the indicator function [S1].
    G_new(x; Σ) = G(x; Σ) * I(s_i != c_r)
    """
    return [g for g in gaussians if g['semantic_id'] != class_id_to_remove]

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
*   **When not:** When ground-truth semantic labels are unavailable, as the method requires them for cross-entropy loss supervision [S1].

## Background
*   **Origin:** SCGS was introduced in the paper "Semantics-Controlled Gaussian Splatting for Outdoor Scene Reconstruction and Rendering in Virtual Reality" [S1].
*   **History and Development:** The method builds on 3D Gaussian Splatting [20] and addresses limitations in object removal for non-circular capturing setups [S1]. It diverges from traditional classification-based approaches [60, 63] by assigning class IDs directly during training [S1].
*   **Where it is used:** Outdoor scene reconstruction and rendering in Virtual Reality, specifically for scenarios where the user is surrounded by the virtual environment [S1].

## Sources
[S1] Semantics-Controlled Gaussian Splatting for Outdoor Scene Reconstruction and Rendering in Virtual Reality, https://doi.org/10.1109/vr59515.2025.00056, fetched 2026-10-30
