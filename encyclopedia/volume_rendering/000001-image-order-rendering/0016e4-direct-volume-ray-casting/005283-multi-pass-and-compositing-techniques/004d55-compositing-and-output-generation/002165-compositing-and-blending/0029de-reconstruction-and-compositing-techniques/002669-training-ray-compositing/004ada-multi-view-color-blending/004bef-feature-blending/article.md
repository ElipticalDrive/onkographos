# Feature Blending

Also called: Pixel Alignment Feature Aggregation

## Overview
Feature Blending aggregates pixel-aligned features from multiple source views to provide a rich input representation for a neural radiance field (NeRF), utilizing viewing directions and angular relationships relative to the source cameras [S1]. It differs from sibling methods like the Reference View Aggregator Transformer by employing a lightweight MLP to estimate blending weights based on feature similarity and view geometry, rather than attention mechanisms [S1, 19224-reference-view-aggregator-transformer.md]. This approach enables generalizable neural rendering by fusing original colors and features from $N$ reference views into query points using view-dependent weights [12853-multi-view-color-blending.md].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $K$ source views with images $I^k$ and feature maps $f^k \in \mathbb{R}^{H \times W \times C}$; a 3D spatial point $p \in \mathbb{R}^3$; the camera view direction $\vec{v}$ for point $p$; and the geometry of the scene (e.g., SMPL skeleton joints for human dynamics) [S1].
*   **Outputs:** An aggregated pixel alignment feature vector $F_p$ and, subsequently, volume density $\sigma$ and color $c$ [S1].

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
5.  **NeRF Input (Optional Context):** In dynamic human rendering, $F_p$ is concatenated with deformation fields (modeling distances $R_d$ and directions $R_v$ to SMPL joints) and passed to a deformation field MLP to predict a canonical pose $p'$, which is then fed into the NeRF to predict density and color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feature_blending(p, views, camera_view_direction):
    """
    Aggregates pixel alignment features for point p from multiple views.
    
    Args:
        p: 3D point (x, y, z) in world space.
        views: List of K view objects, each containing:
               - 'proj_matrix': Camera projection matrix.
               - 'feature_map': 3D tensor (H, W, C) of features.
               - 'camera_center': 3D point (x, y, z) of the camera origin.
        camera_view_direction: 3D vector representing the viewing direction of p.
        
    Returns:
        F_p: Aggregated feature vector.
    """
    K = len(views)
    F_p = zeros(C) # C is the channel depth of feature maps
    
    for k in range(K):
        view = views[k]
        
        # Step 1: Project p into view k's 2D plane
        # Homogeneous coordinates
        p_hom = [p[0], p[1], p[2], 1.0]
        
        # Project to normalized device coordinates or screen space depending on implementation
        # Assuming proj_matrix maps world to clip space, then perspective divide
        clip_coords = mat_mul(view['proj_matrix'], p_hom)
        
        # Perspective division
        if clip_coords[3] == 0:
            continue # Point is at infinity or invalid
            
        ndc_x = clip_coords[0] / clip_coords[3]
        ndc_y = clip_coords[1] / clip_coords[3]
        ndc_z = clip_coords[2] / clip_coords[3]
        
        # Convert NDC [-1, 1] to image coordinates [0, W], [0, H]
        # Note: Y-axis orientation may need inversion depending on coordinate system
        h, w, c = view['feature_map'].shape
        u = int((ndc_x + 1) * 0.5 * w)
        v = int((1 - ndc_y) * 0.5 * h) # Invert Y if needed
        
        # Clamp to boundaries
        u = max(0, min(u, w - 1))
        v = max(0, min(v, h - 1))
        
        # Step 2: Fetch feature vector
        f_qk = view['feature_map'][v, u, :]
        
        # Step 3: Compute angle theta between camera view direction and ray to q_k
        # Ray from p to camera center of view k
        ray_to_camera = view['camera_center'] - p
        ray_to_camera = normalize(ray_to_camera)
        
        # Angle between camera_view_direction and ray_to_camera
        # Note: The source defines theta_qk as the angle of the viewing direction 
        # w.r.t the sample ray from p to q_k. 
        # If camera_view_direction is the direction FROM camera TO p, 
        # and ray_to_camera is FROM p TO camera, they are opposite.
        # We use the absolute angle between the vectors.
        dot_product = dot(camera_view_direction, ray_to_camera)
        # Clamp for numerical stability
        dot_product = max(-1.0, min(1.0, dot_product))
        theta_qk = acos(dot_product)
        
        # Step 4: Estimate blending weight using MLP
        # Inputs: view_direction (v), angle (theta), feature (f_qk)
        # The MLP takes these as a concatenated vector or separate inputs.
        # We assume a standard MLP function here.
        w_qk = blending_mlp(camera_view_direction, theta_qk, f_qk)
        
        # Step 5: Accumulate weighted feature
        F_p += w_qk * f_qk
        
    return F_p

def blending_mlp(v, theta, f_qk):
    """
    Placeholder for the MLP_B network described in [S1].
    In a real implementation, this would be a neural network layer.
    """
    # Concatenate inputs
    input_vector = concatenate([v, [theta], f_qk])
    # Apply MLP layers (weights and biases are learned parameters)
    # output = activation(W * input_vector + b)
    # For the purpose of this article, we denote the result as the weight.
    return neural_network_forward(input_vector)
```

**Parameters:**
*   $K$: Number of source views. Typical values depend on the dataset (e.g., sparse inputs may use $K < 10$) [S1].
*   $C$: Channel depth of the feature maps. Not given in the sources.
*   $\vec{v}$: View direction vector.
*   $\theta^k_q$: Viewing angle in radians.

**Edge Cases and Pitfalls:**
*   **Out-of-bounds Projection:** If point $p$ projects outside the image boundaries of view $k$, the feature fetch is invalid. The implementation must clamp coordinates or skip the view [G].
*   **Depth Ambiguity:** Projecting a 3D point to 2D requires depth information. If $p$ is not on the surface, the projected pixel $q_k$ may correspond to a different depth layer in the source view, leading to feature misalignment [G].
*   **Angle Calculation:** The angle $\theta^k_q$ must be computed consistently with the definition of $\vec{v}$. If $\vec{v}$ is defined as the direction from the camera to the point, and the ray is from the point to the camera, the vectors are antiparallel, affecting the dot product sign [S1].

## Subtopics

### Point Feature Aggregation for Neural Rendering
This variant aggregates geometric and appearance features along rays to predict density and color via an MLP, using neural features from an implicit volume to improve generalization [S2]. Unlike standard Feature Blending which uses pixel-aligned features from source images directly, this method queries an implicit neural volume $F$ (learned via a 3D U-Net from a cost volume) to obtain a neural feature $f = F(q)$ at location $q$ [S2]. It emits rays from a reference camera center, queries RGB values $\ell$ from source images via bilinear sampling, and concatenates location $q$, direction $\phi$, neural feature $f$, and RGB values $\ell$ into an MLP $M(\cdot)$ to predict density $\sigma$ and color $c$ [S2]. Positional encoding is applied to $q$ and direction $d$ [S2]. This approach is chosen when generalization across diverse scenes is required, as it leverages geometric-aware cost volumes rather than per-scene training [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of source views $K$ for the aggregation step, as each view requires projection and feature fetch [S1]. The MLP inference for weights is constant per view.
*   **Memory Complexity:** Proportional to the size of the feature maps $H \times W \times C$ for all $K$ views [S1].
*   **Strengths:** Enables generalizable neural rendering from sparse inputs by leveraging multi-view consistency and view-dependent weighting [S1]. It handles dynamic scenes (e.g., humans) by integrating deformation fields [S1].
*   **Limitations:** Performance depends on the accuracy of the projection and the quality of the source features. Misalignment due to incorrect depth or occlusion can degrade results [G].
*   **When to Use:** Suitable for generalizable neural rendering tasks, particularly with sparse input views and dynamic subjects like humans [S1].
*   **When Not to Use:** Not suitable for dense, static scenes where per-scene optimization (standard NeRF) might yield higher fidelity, or when computational resources are extremely limited and MLP inference is prohibitive [G].

## Background
Feature Blending was introduced in "HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs" by [S1] in 2022. It addresses the challenge of rendering dynamic humans from sparse input views by aggregating pixel-aligned features from multiple source views. The method builds on the idea of generalizable neural radiance fields, extending it to handle non-rigid deformations by incorporating SMPL skeleton information [S1].

## Sources
[S1] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
[S2] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
