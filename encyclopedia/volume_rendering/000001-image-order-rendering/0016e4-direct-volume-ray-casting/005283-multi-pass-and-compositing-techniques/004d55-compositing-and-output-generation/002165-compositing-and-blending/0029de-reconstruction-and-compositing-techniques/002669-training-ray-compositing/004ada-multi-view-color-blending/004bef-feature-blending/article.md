# Feature Blending

Also called: Pixel Alignment Feature Aggregation

## Overview
Feature Blending aggregates pixel-aligned features from multiple source views to provide a rich input representation for a neural radiance field (NeRF), utilizing viewing directions and angular relationships relative to the source cameras [S1]. It differs from its parent method, Multi-View Color Blending, by explicitly computing blending weights via a lightweight MLP conditioned on feature similarity and view geometry rather than relying solely on view-dependent color compositing [S1, 12853-multi-view-color-blending.md].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $K$ source views with feature maps $f^k \in \mathbb{R}^{H \times W \times C}$; a 3D spatial point $p \in \mathbb{R}^3$; the camera view direction $\vec{v}$ for point $p$; and optionally scene geometry parameters (e.g., distances and directions to skeleton joints) [S1].
*   **Outputs:** An aggregated pixel alignment feature vector $F_p$, which is subsequently used to predict volume density $\sigma$ and color $c$ [S1].

**Data Structures:**
*   **Source Features:** $f^k$ is a 3D tensor of height $H$, width $W$, and channel depth $C$ for each view $k \in \{1, \dots, K\}$ [S1].
*   **Blending Weights:** $w^k_q$ are scalar weights estimated per view [S1].
*   **Aggregated Feature:** $F_p$ is a vector resulting from the weighted sum of features [S1].

**Steps:**
1.  **Projection:** For each spatial point $p \in \mathbb{R}^3$, project it into the 2D image plane of each source view $k$ to obtain coordinates $q_k \in \mathbb{R}^2$ [S1].
2.  **Feature Fetching:** Fetch the corresponding feature vector $f_{q_k}$ from the feature map $f^k$ at location $q_k$ [S1].
3.  **Weight Estimation:** Compute the blending weight $w^k_q$ for each view $k$ using a blending MLP $\mathbf{MLP}_{\mathcal{B}}$ [S1]. The inputs to this MLP are:
    *   $\vec{v}$: The view direction of $p$ in the camera view [S1].
    *   $\theta^k_q$: The angle of the viewing direction $\vec{v}$ with respect to the sample ray from $p$ to $q_k$ [S1].
    *   $f^k_q$: The fetched feature vector from view $k$ [S1].
    *   Formula:
        $$ w^k_q = \mathbf{MLP}_{\mathcal{B}} (\vec{v}, \theta^k_q, f^k_q) $$
4.  **Aggregation:** Compute the aggregated pixel alignment feature $F_p$ as a weighted summation of the image features from all $K$ views:
    $$ F_p = \sum_{k=1}^{K} w^k_q f_{q_k} $$
5.  **NeRF Input:** In dynamic human rendering, $F_p$ is concatenated with deformation fields (modeling distances $R_d$ and directions $R_v$ to SMPL joints) and passed to a deformation field MLP to predict a canonical pose $p'$, which is then fed into the NeRF to predict density and color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feature_blending(p, views, camera_view_direction, W1, b1, W2, b2):
    """
    Aggregates pixel alignment features for point p from multiple views.
    Args:
        p: 3D point (x, y, z).
        views: List of K view dicts with 'proj_matrix' (4x4), 'feature_map' (H,W,C), 'camera_center' (3D).
        camera_view_direction: 3D vector.
        W1, b1, W2, b2: Learned weights for MLP_B [G].
    Returns:
        F_p: Aggregated feature vector.
    """
    K = len(views)
    H, W, C = views[0]['feature_map'].shape
    F_p = [0.0] * C

    for k in range(K):
        view = views[k]
        # 1. Project p to 2D
        p_hom = [p[0], p[1], p[2], 1.0]
        clip = mat_mul(view['proj_matrix'], p_hom)
        if clip[3] == 0.0: continue
        ndc_x = clip[0] / clip[3]
        ndc_y = clip[1] / clip[3]
        u = int((ndc_x + 1.0) * 0.5 * W)
        v_idx = int((1.0 - ndc_y) * 0.5 * H)
        u = max(0, min(u, W - 1))
        v_idx = max(0, min(v_idx, H - 1))

        # 2. Fetch feature
        f_qk = view['feature_map'][v_idx][u]

        # 3. Compute angle
        ray_to_cam = [view['camera_center'][i] - p[i] for i in range(3)]
        ray_len = norm(ray_to_cam)
        if ray_len == 0.0: continue
        ray_to_cam = [x / ray_len for x in ray_to_cam]
        cam_dir = [x / norm(camera_view_direction) for x in camera_view_direction]
        dot = sum(cam_dir[i] * ray_to_cam[i] for i in range(3))
        theta_qk = acos(max(-1.0, min(1.0, dot)))

        # 4. MLP weight
        input_vec = cam_dir + [theta_qk] + f_qk
        # MLP_B forward pass: 2-layer network with ReLU activation [G]
        h = relu([sum(W1[i][j] * input_vec[j] for j in range(len(input_vec))) + b1[i] for i in range(len(W1))])
        w_qk = sum(W2[i][j] * h[j] for j in range(len(h))) + b2[0]

        # 5. Accumulate
        F_p = [F_p[i] + w_qk * f_qk[i] for i in range(C)]
    return F_p

# Helper definitions
def mat_mul(M, v): return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]
def norm(v): return (sum(x*x for x in v)) ** 0.5
def acos(x): import math; return math.acos(x)
def relu(x): return [max(0.0, val) for val in x]
```

**Parameters:**
*   $K$: Number of source views. Not given in the sources.
*   $C$: Channel depth of the feature maps. Not given in the sources.
*   $\vec{v}$: View direction vector.
*   $\theta^k_q$: Viewing angle in radians.

**Edge Cases and Pitfalls:**
*   **Out-of-bounds Projection:** If point $p$ projects outside the image boundaries of view $k$, the feature fetch is invalid. The implementation must clamp coordinates or skip the view [G].
*   **Depth Ambiguity:** Projecting a 3D point to 2D requires depth information. If $p$ is not on the surface, the projected pixel $q_k$ may correspond to a different depth layer in the source view, leading to feature misalignment [G].

## Subtopics

### Point Feature Aggregation for Neural Rendering
This variant aggregates geometric and appearance features along rays to predict density and color via an MLP, using neural features from an implicit volume to improve generalization [S2]. Unlike standard Feature Blending which uses pixel-aligned features from source images directly, this method queries an implicit neural volume $F$ (learned via a 3D U-Net from a cost volume) to obtain a neural feature $f = F(q)$ at location $q$ [S2]. It emits rays from a reference camera center, queries RGB values $\ell$ from source images via bilinear sampling, and concatenates location $q$, direction $\phi$, neural feature $f$, and RGB values $\ell$ into an MLP $M(\cdot)$ to predict density $\sigma$ and color $c$ [S2]. Positional encoding is applied to $q$ and direction $d$ [S2]. This approach is chosen when generalization across diverse scenes is required, as it leverages geometric-aware cost volumes rather than per-scene training [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of source views $K$ for the aggregation step, as each view requires projection, feature fetch, and MLP inference [G].
*   **Strengths:** Enables generalizable neural rendering by leveraging multi-view consistency and view-dependent weighting [S1]. It handles dynamic scenes (e.g., humans) by integrating deformation fields [S1].
*   **Limitations:** Performance depends on the accuracy of the projection and the quality of the source features. Misalignment due to incorrect depth or occlusion can degrade results [G].

## Background
Feature Blending was introduced in "HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs" by [S1] in 2022. It addresses the challenge of rendering dynamic humans from sparse input views by aggregating pixel-aligned features from multiple source views [S1]. The method incorporates SMPL skeleton information to model distances and directions between sample points and joints, enabling non-rigid deformation handling within the radiance field framework [S1].

## Sources
[S1] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
[S2] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
