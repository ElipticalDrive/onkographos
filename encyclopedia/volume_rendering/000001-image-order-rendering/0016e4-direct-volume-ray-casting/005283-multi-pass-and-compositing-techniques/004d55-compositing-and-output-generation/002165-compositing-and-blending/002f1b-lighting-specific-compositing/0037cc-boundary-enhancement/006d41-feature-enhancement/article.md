# Feature Enhancement

Also called: Feature Enhancement Network

## Overview
Feature enhancement is a compositing step that adds texture and contrast to a volume render, furthering the effects of edge enhancement [S1]. In 3D Gaussian Splatting, it refers to a lightweight network that refines coarse RGB outputs by decoding feature vectors assigned to each Gaussian, compensating for missing high-frequency details [S2, unofficial].

## How it works
The technique appears in two rendering pipelines described in the sources.

### Volumetric Ray Casting Pipeline
In traditional pipelines, this step follows edge enhancement to add 3D features and texture [S1]. The pipeline order is: basic ray casting, volumetric filtering, edge enhancement, feature enhancement, depth based shading, and Phong shading [S1]. Specific algorithmic steps for this context are not detailed in the sources beyond the qualitative description of adding texture and contrast [S1].

### Anchor-Based 3D Gaussian Splatting Pipeline
In Anchor3DGS, feature enhancement is a learnable module that refines the rendering output [S2, unofficial].

**Data Structures:**
* **Gaussian Primitive**: Contains standard attributes (position $\mathbf{p}$, $3\times3$ covariance $\mathbf{\Sigma}$, opacity $\alpha$, base color) plus a **Feature Vector** $\mathbf{f}$ [S2, unofficial].
* **Feature Vector**: A latent representation assigned to each Gaussian [S2, unofficial].
* **Lightweight Network**: A neural network decoder $N(\cdot)$ that maps splatted features to refined colors [S2, unofficial]. Architecture details are not specified beyond being lightweight [S2, unofficial].

**Steps:**
1. **Assign Features**: Assign a feature vector $\mathbf{f}_i$ to each Gaussian primitive $i$ in addition to standard attributes [S2, unofficial].
2. **Splat Features**: Project and accumulate feature vectors $\mathbf{f}_i$ into screen-space feature buffers using the same splatting projection as the RGB attributes [S2, unofficial]. Let $\mathbf{F}_{\text{pixel}}$ be the accumulated feature vector for a pixel [S2, unofficial].
3. **Decode**: Pass the accumulated feature vector $\mathbf{F}_{\text{pixel}}$ through the lightweight network $N$ to produce the refined output $C_{\text{refined}} = N(\mathbf{F}_{\text{pixel}})$ [S2, unofficial].
4. **Refine**: Use $C_{\text{refined}}$ to compensate for high-frequency details missing from the coarse splatted RGB image [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def feature_enhance(gaussians, network, H, W, K, V):
    # K: 3x3 camera intrinsics, V: 4x4 view matrix
    feature_dim = gaussians[0].feature_vector.shape[0]
    # Initialize screen-space feature accumulator as flat list
    F = [0.0] * (H * W * feature_dim)

    for g in gaussians:
        # 1. Project 3D center to screen coordinates (u, v)
        u, v = project_3d_to_2d(g.pos, K, V)
        # 2. Project 3D covariance to 2D screen-space ellipse
        cov_2d = project_cov_to_2d(g.cov, K, V)
        # 3. Accumulate feature vector into screen pixels using alpha blending
        rasterize_feature_to_buffer(u, v, cov_2d, g.feature_vector, g.opacity, F, H, W, feature_dim)

    # 4. Reshape accumulator to (H, W, feature_dim)
    F_img = reshape_tensor(F, H, W, feature_dim)
    # 5. Decode features to refined RGB
    refined_rgb = network(F_img)
    return refined_rgb

def project_3d_to_2d(pos, K, V):
    # Standard perspective projection: p_cam = V @ pos, p_proj = K @ p_cam
    p_cam = [V[0][0]*pos[0] + V[0][1]*pos[1] + V[0][2]*pos[2] + V[0][3],
             V[1][0]*pos[0] + V[1][1]*pos[1] + V[1][2]*pos[2] + V[1][3],
             V[2][0]*pos[0] + V[2][1]*pos[1] + V[2][2]*pos[2] + V[2][3]]
    if p_cam[2] == 0: return (0, 0)
    p_proj = [K[0][0]*p_cam[0] + K[0][2], K[1][1]*p_cam[1] + K[1][2]]
    return p_proj[0] / p_cam[2], p_proj[1] / p_cam[2]

def project_cov_to_2d(cov, K, V):
    # Jacobian J (2x3) of perspective projection: J = K[0:2, :] @ V[0:3, :]
    J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(2):
        for j in range(3):
            for k in range(3):
                J[i][j] += K[i][k] * V[k][j]
    # Project covariance: cov_2d = J @ cov @ J.T
    cov_2d = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(2):
        for j in range(2):
            for k in range(3):
                for l in range(3):
                    cov_2d[i][j] += J[i][k] * cov[k][l] * J[j][l]
    return cov_2d

def rasterize_feature_to_buffer(u, v, cov_2d, feat, alpha, buffer, H, W, feature_dim):
    # Compute bounding box for the 2D Gaussian
    std_x = math.sqrt(cov_2d[0][0])
    std_y = math.sqrt(cov_2d[1][1])
    min_x = max(0, int(u - 3 * std_x))
    max_x = min(W - 1, int(u + 3 * std_x))
    min_y = max(0, int(v - 3 * std_y))
    max_y = min(H - 1, int(v + 3 * std_y))

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            dx = x - u
            dy = y - v
            # Evaluate 2D Gaussian weight
            weight = math.exp(-0.5 * (dx*dx/cov_2d[0][0] + dy*dy/cov_2d[1][1]))
            idx = (y * W + x) * feature_dim
            # Alpha blend feature vector into buffer
            for d in range(feature_dim):
                buffer[idx + d] += feat[d] * weight * alpha

def reshape_tensor(flat_data, H, W, D):
    # Pure Python reshape from flat list to 3D list
    return [[[flat_data[(y * W + x) * D + d] for d in range(D)] for x in range(W)] for y in range(H)]
```

**Parameters:**
* **Network Depth/Width**: Described as lightweight; exact dimensions not specified [S2, unofficial].
* **Feature Dimension**: Not given in the sources.

**Edge Cases:**
* **Unobserved Regions**: The method leverages context from well-observed neighbors to produce plausible appearances in poorly observed regions, avoiding holes common in pixel-aligned methods [S2, unofficial].
* **Precision**: Standard floating-point precision applies for feature accumulation.

## Operating characteristics
* **Time Complexity**: Adds the cost of a lightweight network inference pass per pixel after splatting [S2, unofficial].
* **Memory Complexity**: Requires storing an additional feature vector per Gaussian primitive [S2, unofficial].
* **Performance**: In sparse-view settings (3 and 6 input views), Anchor3DGS with feature enhancement significantly outperforms baselines [S2, unofficial]. In dense-view settings (32 views), it achieves comparable quality with an order of magnitude fewer Gaussians than pixel-aligned approaches [S2, unofficial].
* **Strengths**: Improves rendering fidelity and high-frequency detail recovery without requiring a massive number of Gaussian primitives [S2, unofficial].

## Background
* **Volumetric Context**: The term was used in early volumetric visualization pipelines for medical imaging (e.g., OCT) to describe a step that adds texture and contrast after edge enhancement [S1].
* **Gaussian Splatting Context**: The specific implementation as a "Feature Enhancement Network" was introduced in Anchor3DGS, a feed-forward 3D Gaussian Splatting method using a compact anchor-based representation [S2, unofficial].

## Sources
[S1] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S2] Anchor3DGS: Feed-Forward 3D Gaussian Splatting with Compact Anchor-Based Representation, https://doi.org/10.48550/arxiv.2610.21634, fetched 2026-10-26 (unofficial)
