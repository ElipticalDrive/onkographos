# 3D Gaussian Splatting with Feature Vectors

Also called: Semantic-Extended 3D Gaussian Splatting Rendering

## Overview
This method extends 3D Gaussian Splatting by attaching a high-dimensional semantic embedding vector to each primitive, enabling simultaneous photometric and semantic rasterization within a unified alpha-compositing pipeline [S2]. It solves the problem of decoupled geometry and semantics by ensuring that the blending weights for semantic features are identical to those for color, thereby hard-coding alignment between visual and semantic boundaries [S2]. Unlike standard 3D Gaussian Splatting which renders only color, this approach produces a feature map suitable for downstream tasks like segmentation or CLIP-based comparison [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussian primitives, each parameterized by position, scale, rotation, opacity, spherical harmonic (SH) coefficients for color, and a semantic embedding vector [S2]. Camera parameters (view and projection matrices) are also required [G].
*   **Output:** A 2D image of photometric colors and a 2D feature map of blended semantic embeddings [S2].

**Data Structures:**
Each primitive $i$ stores the following fields contiguously for rasterization [S2]:
*   `position`: 3D vector $\mathbf{p}_i$ (center of the Gaussian) [S2].
*   `scale`: 3D vector $\mathbf{s}_i$ (scaling factors along principal axes) [S2].
*   `rotation`: Quaternion $\mathbf{q}_i$ (defines orientation) [S2].
*   `opacity`: Scalar $\alpha_i \in [0, 1]$ [S2].
*   `sh_coeffs`: Set of coefficients for view-dependent color evaluation [S2].
*   `semantic_embedding`: Vector $\mathbf{f}_i$ of dimension 512 [S2].

**Steps:**
1.  **Parameterization:** Define each primitive with its geometric attributes (position, scale, rotation) and attributes (opacity, SH coefficients, semantic embedding) [S2].
2.  **Projection:** Project the 3D Gaussians to the 2D image plane using an affine approximation of the perspective transformation, yielding 2D Gaussians with a transformed mean and a 2D covariance matrix [S2].
3.  **Sorting:** Sort the projected primitives front-to-back according to their depth relative to the camera [S2].
4.  **Rasterization (Alpha Compositing):** Iterate over the sorted overlapping Gaussians for each pixel. Compute the final pixel value by blending the semantic embedding vectors using the exact same alpha compositing weights as the color [S2].

**Formula:**
The rendered feature vector $\mathbf{F}(p)$ at pixel $p$ is computed as [S1, unofficial]:

$$
\mathbf{F}(p) = \sum_{i \in \mathcal{O}_p} \mathbf{f}_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1} (1 - \alpha_j)
$$

where:
*   $\mathcal{O}_p$ is the set of overlapping Gaussians sorted front-to-back for pixel $p$ [S2].
*   $\mathbf{f}_i$ is the semantic embedding vector of the $i$-th Gaussian [S2].
*   $\alpha_i$ is the opacity of the $i$-th Gaussian [S2].
*   The term $\prod_{j=1}^{i-1} (1 - \alpha_j)$ represents the transmittance from all preceding Gaussians [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_semantic_gaussians(gaussians, camera):
    """
    Render semantic feature maps from 3D Gaussians.
    
    Args:
        gaussians: List of Gaussian primitives. Each primitive has:
            - position: (3,) float32
            - scale: (3,) float32
            - rotation: (4,) float32 (quaternion)
            - opacity: float32
            - sh_coeffs: (N,) float32
            - semantic_embedding: (512,) float32
        camera: Camera object with view and projection matrices, and image dimensions (H, W).
        
    Returns:
        feature_map: (H, W, 512) list of lists
    """
    H, W = camera.height, camera.width
    feature_dim = 512
    feature_map = [[0.0] * feature_dim for _ in range(H * W)]

    # 1. Project 3D Gaussians to 2D using affine approximation of perspective transformation
    projected = []
    for g in gaussians:
        mean_2d, cov_2d, depth = project_affine(g.position, g.rotation, g.scale, camera.view_matrix, camera.proj_matrix)
        projected.append({'mean': mean_2d, 'cov': cov_2d, 'depth': depth, 'opacity': g.opacity, 'f': g.semantic_embedding})

    # 2. Sort projected primitives front-to-back by depth
    projected.sort(key=lambda x: x['depth'])

    # 3. Rasterize: alpha compositing for each pixel
    for y in range(H):
        for x in range(W):
            transmittance = 1.0
            pixel_feat = [0.0] * feature_dim
            for g in projected:
                # Check if Gaussian covers this pixel
                if not covers_pixel(g['mean'], g['cov'], x, y):
                    continue
                # Evaluate 2D Gaussian density at pixel
                alpha_weight = evaluate_2d_gaussian(g['mean'], g['cov'], x, y) * g['opacity']
                # Blend semantic embedding using alpha compositing weights
                for k in range(feature_dim):
                    pixel_feat[k] += g['f'][k] * alpha_weight * transmittance
                transmittance *= (1.0 - alpha_weight)
                if transmittance < 1e-4:
                    break
            feature_map[y * W + x] = pixel_feat

    return feature_map

def project_affine(position, rotation, scale, view_mat, proj_mat):
    """Standard affine approximation of perspective transformation [G]."""
    # Compute 3D covariance from scale and rotation, transform by view/projection matrices
    # Return 2D mean, 2D covariance, and depth
    # (Implementation follows standard graphics pipeline [G])
    pass # Standard operation [G]

def covers_pixel(mean, cov, x, y):
    """Quick bounding box check to skip Gaussians far from pixel."""
    dx, dy = x - mean[0], y - mean[1]
    return dx * dx + dy * dy < 4.0 * (cov[0][0] + cov[1][1])

def evaluate_2d_gaussian(mean, cov, x, y):
    """Evaluate 2D Gaussian PDF at (x, y)."""
    dx, dy = x - mean[0], y - mean[1]
    det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0]
    inv_det = 1.0 / det if det != 0 else 0.0
    dist_sq = (cov[1][1] * dx * dx - 2 * cov[0][1] * dx * dy + cov[0][0] * dy * dy) * inv_det
    return math.exp(-0.5 * dist_sq)
```

**Parameters:**
*   Semantic embedding dimension: 512 [S2].
*   Typical values for other parameters (opacity, scale) are inherited from standard 3D Gaussian Splatting [S2].

**Edge Cases and Pitfalls:**
*   **Boundary Bleeding:** In previous volumetric approaches, decoupling geometry and semantics caused boundary bleeding [S2]. This method eliminates this issue because geometric parameters (position, scale, rotation, opacity) dictate the blending weights for both color and semantic rendering, ensuring intrinsic alignment [S2].
*   **Precision:** Standard floating-point precision is used for the accumulation. No specific numerical stability tricks are mentioned beyond standard alpha compositing [S2].

## Subtopics

### Scale-Aware Semantic Feature Gating
A mechanism to modulate rendered semantic features based on scale, using learned or fixed gate vectors derived from sampled scales [S3, unofficial]. It maps the distribution of sampled scales to a Gaussian distribution using `self.q_trans(sampled_scales)` [S3, unofficial]. If `scale_aware_dim <= 0` or `scale_aware_dim >= 32`, gates are computed by passing sampled scales through `self.scale_gate`: `gates = self.scale_gate(sampled_scales.unsqueeze(-1))` [S3, unofficial]. Otherwise, scales are discretized to integers: `int_sampled_scales = ((1 - sampled_scales.squeeze()) * scale_aware_dim).long()`, and pre-computed gates are looked up: `gates = self.fixed_scale_gate[int_sampled_scales].detach()` [S3, unofficial]. The rendered features are repeated for each sampled scale: `feature_with_scale = rendered_features.unsqueeze(0).repeat([sampled_scales.shape[0], 1, 1, 1])` [S3, unofficial], and multiplied by the gate vectors: `feature_with_scale = feature_with_scale * gates.unsqueeze(-1).unsqueeze(-1)` [S3, unofficial]. This variant is chosen when scale-dependent semantic modulation is required [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of Gaussians and pixels, dominated by the rasterization step which is highly optimized on GPU [S1, unofficial].
*   **Memory Complexity:** Increases by the size of the semantic embedding vector per Gaussian. For a 512-dimensional float32 vector, this adds $512 \times 4 = 2048$ bytes per primitive [S2].
*   **Performance:** Enables real-time open-vocabulary semantic segmentation when combined with CLIP or similar encoders [S1, unofficial].
*   **Strengths:** Hard-coded alignment between visual and semantic boundaries eliminates bleeding artifacts [S2]. Unified pipeline allows joint optimization of geometry and semantics [S2].
*   **Limitations:** Requires higher memory per Gaussian due to feature vectors [S2].

## Background
The method builds on the speed of the 3DGS rasterizer, which makes it an ideal platform for distilling 2D vision-model features into a 3D representation [S1, unofficial]. Feature-3DGS and LangSplat pioneered this direction by adding high-dimensional feature vectors to each Gaussian [S1, unofficial]. Language Embedded 3D Gaussians expanded this to full scene understanding, encoding object-level embeddings for phrase grounding [S1, unofficial]. SplatTalk and 3D Vision-Language GS further extended these capabilities [S1, unofficial]. The specific formulation with 512-dimensional semantic embeddings and unified alpha-compositing is detailed in [S2].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Open-World 3D Vision-Language Scene Representation with Gaussian Splatting and Cross-Modal Alignment, https://doi.org/10.66238/jaiec72, fetched 2026-10-26
[S3] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
