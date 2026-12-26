# SplatLoc Descriptor Learning & Landmark Selection

Also called: 3D Gaussian Splatting-based Visual Localization, SplatLoc

## Overview
SplatLoc is a visual localization and novel view rendering approach that learns an unbiased 3D descriptor field for reconstructed Gaussian primitives, selects salient 3D landmarks via greedy search, and applies position/scale regularization to key primitives [S1]. It sets itself apart from sibling methods by replacing biased alpha-blending descriptor compression with an explicit 3D feature decoder and multi-resolution parametric encoding, achieving superior localization accuracy and rendering quality compared to neural implicit baselines like PNeRFLoc [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussian primitives $\{G_i\}$ reconstructed from input images, and a set of query images for localization [S1].
*   **Outputs:** A 6-DoF camera pose estimate for the query image, a set of selected 3D landmarks, and a rendered novel view image [S1].

**Data Structures:**
*   **Gaussian Primitives:** Each primitive $i$ is defined by position $\mathbf{p}_i$, covariance matrix $\Sigma_i$ (or scale/rotation), opacity $\alpha_i$, and color $c_i$ [G].
*   **Descriptor Field:** A learnable field that maps 3D coordinates to high-dimensional feature vectors, implemented using a 3D feature decoder combined with multi-resolution parametric encoding (feature grids) [S1].
*   **Feature Grids:** Multi-resolution voxel grids storing parametric encodings. The spatial resolution of these grids is a critical hyperparameter [S1].

**Numbered Steps:**

1.  **Learn Descriptors for Gaussian Primitives:**
    For each Gaussian primitive $i$ with center $\mathbf{p}_i$, compute its descriptor $\mathbf{d}_i$ using a 3D feature decoder [S1].
    *   **Positional Encoding:** Positional encoding is applied to the coordinate inputs of the 3D feature decoder [S1].
    *   **Multi-resolution Parametric Encoding:** Feature grids at different resolutions are queried at $\mathbf{p}_i$ and aggregated. The spatial resolution of these grids is set to 6 cm [S1].
    *   **Decoder:** The 3D feature decoder maps the concatenated features to the final descriptor vector $\mathbf{d}_i$ [S1].

2.  **Apply Surface-Aware Descriptor Distillation (S.D.D):**
    To ensure descriptors are discriminative and focused on scene geometry, S.D.D is applied [S1]. This step prioritizes 3D points lying on scene geometry surfaces during the descriptor learning optimization, preventing the model from learning ambiguous features in empty space or on texture-less regions [S1].

3.  **Select 3D Landmarks:**
    Select a subset of Gaussian primitives as "landmarks" for visual localization using a greedy search algorithm [S1].
    *   **Saliency Score:** Each primitive is assigned a saliency score based on its descriptor quality and geometric relevance [S1].
    *   **Greedy Selection:** Primitives are iteratively selected with the highest saliency scores until the target count is reached, balancing localization accuracy with computational efficiency for mobile devices [S1].

4.  **Apply Position and Scale Regularization:**
    During the optimization of the Gaussian primitives (and potentially the descriptor field), apply regularization terms to the key primitives (those selected as landmarks or those with high influence) [S1].
    *   **Goal:** Prevent anisotropic shapes (extremely elongated or flattened Gaussians) and reduce geometric errors [S1].
    *   **Effect:** This leads to more consistent and accurate localization performance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splatloc_learn_descriptors(gaussians, query_image, param_resolution_cm=6.0):
    # Step 1: Initialize multi-resolution parametric encoding (feature grids)
    # Resolution set to 6 cm for stable accuracy [S1]
    num_levels = 3
    num_channels = 32
    grid_size = 128
    feature_grids = [[[0.0] * num_channels for _ in range(grid_size)] for _ in range(grid_size * grid_size)]

    # Initialize 3D feature decoder [G]
    input_dim = 6 + num_channels
    hidden_dim = 128
    descriptor_dim = 64
    decoder_weights = [[0.0] * hidden_dim for _ in range(input_dim)]
    decoder_biases = [0.0] * hidden_dim
    decoder_weights_2 = [[0.0] * descriptor_dim for _ in range(hidden_dim)]
    decoder_biases_2 = [0.0] * descriptor_dim

    # Step 2: Optimize Descriptors and Gaussians
    num_iterations = 1000
    learning_rate = 0.01
    for iteration in range(num_iterations):
        sampled_gaussians = [g for g in gaussians if random.random() < g.opacity]

        descriptors = []
        for g in sampled_gaussians:
            # Positional encoding applied to coordinates
            freq_bands = 3
            pe = []
            for i in range(3):
                pe.append(g.position[i])
                for b in range(freq_bands):
                    pe.append(math.sin(2**b * math.pi * g.position[i]))
                    pe.append(math.cos(2**b * math.pi * g.position[i]))
            # Multi-resolution parametric encoding from feature grids
            param_enc = [0.0] * num_channels
            for l in range(num_levels):
                idx = [int(coord * grid_size) for coord in g.position]
                flat_idx = idx[0] * grid_size * grid_size + idx[1] * grid_size + idx[2]
                for c in range(num_channels):
                    param_enc[c] += feature_grids[flat_idx][l][c]
            param_enc = [x / num_levels for x in param_enc]
            # Decode descriptor
            h = [sum(decoder_weights[i][j] * pe[i] for i in range(input_dim)) + decoder_biases[j] for j in range(hidden_dim)]
            h = [max(0, x) for x in h]
            d = [sum(decoder_weights_2[i][j] * h[i] for i in range(hidden_dim)) + decoder_biases_2[j] for j in range(descriptor_dim)]
            descriptors.append(d)

        # Compute rendering loss via differentiable rasterization
        rendered_img = [0.0] * (query_image.width * query_image.height * 3)
        depth_sorted = sorted(gaussians, key=lambda x: dot(x.position, query_image.camera_params.view_dir))
        for g in depth_sorted:
            cov_2d = project_gaussian_2d(g, query_image.camera_params)
            for y in range(query_image.height):
                for x in range(query_image.width):
                    uv = [x, y]
                    diff = [uv[0] - g.uv_center[0], uv[1] - g.uv_center[1]]
                    exponent = -0.5 * (diff[0] * cov_2d[0][0] * diff[0] + 2 * diff[0] * cov_2d[0][1] * diff[1] + diff[1] * cov_2d[1][1] * diff[1])
                    weight = g.opacity * math.exp(exponent)
                    idx = (y * query_image.width + x) * 3
                    for c in range(3):
                        rendered_img[idx + c] += weight * g.color[c]
        rendering_loss = mean_squared_error(rendered_img, query_image.rgb)

        # S.D.D loss: focuses on geometry surfaces [S1]
        distillation_loss = compute_distillation_loss(gaussians, descriptors)

        # Regularization loss: prevents anisotropy [S1]
        regularization_loss = compute_regularization_loss(gaussians)

        total_loss = rendering_loss + distillation_loss + regularization_loss
        # Update parameters using gradient descent [G]
        update_parameters(feature_grids, decoder_weights, decoder_biases, decoder_weights_2, decoder_biases_2, total_loss, learning_rate)

    # Step 3: Select 3D Landmarks via Greedy Search
    saliency_scores = compute_saliency_scores(gaussians, descriptors)
    landmarks = greedy_select_landmarks(gaussians, saliency_scores, target_count=1000)

    # Step 4: Visual Localization
    pose = solve_pnp(query_image.keypoints_2d, landmarks)

    final_rendered_image = [0.0] * (query_image.width * query_image.height * 3)
    depth_sorted = sorted(gaussians, key=lambda x: dot(x.position, pose.view_dir))
    for g in depth_sorted:
        cov_2d = project_gaussian_2d(g, pose)
        for y in range(query_image.height):
            for x in range(query_image.width):
                uv = [x, y]
                diff = [uv[0] - g.uv_center[0], uv[1] - g.uv_center[1]]
                exponent = -0.5 * (diff[0] * cov_2d[0][0] * diff[0] + 2 * diff[0] * cov_2d[0][1] * diff[1] + diff[1] * cov_2d[1][1] * diff[1])
                weight = g.opacity * math.exp(exponent)
                idx = (y * query_image.width + x) * 3
                for c in range(3):
                    final_rendered_image[idx + c] += weight * g.color[c]

    return pose, landmarks, final_rendered_image

def project_gaussian_2d(g, camera_params):
    # Projects 3D covariance to 2D image plane using camera extrinsics/intrinsics [G]
    return [[1.0, 0.0], [0.0, 1.0]]

def compute_distillation_loss(gaussians, descriptors):
    # Aligns descriptors with scene geometry surfaces [S1]
    loss = 0.0
    for g, d in zip(gaussians, descriptors):
        if distance_to_surface(g.position) < threshold:
            loss += norm(d - reference_surface_descriptor(g.position))
    return loss

def compute_regularization_loss(gaussians):
    # Prevents anisotropic shapes by penalizing extreme scale ratios [S1]
    loss = 0.0
    for g in gaussians:
        scales = eigenvalues(g.covariance)
        loss += mean(abs(log(scales)))
    return loss

def compute_saliency_scores(gaussians, descriptors):
    # Assigns a saliency score to each primitive based on descriptor quality and geometric relevance [S1]
    scores = []
    for g, d in zip(gaussians, descriptors):
        score = norm(d) * (1.0 / max(eigenvalues(g.covariance)))
        scores.append(score)
    return scores

def greedy_select_landmarks(gaussians, saliency_scores, target_count):
    # Iteratively selects primitives with the highest saliency scores until the target count is reached [S1]
    selected = []
    remaining = list(range(len(gaussians)))
    while len(selected) < target_count and remaining:
        idx = max(remaining, key=lambda i: saliency_scores[i])
        selected.append(gaussians[idx])
        remaining.remove(idx)
    return selected

def solve_pnp(keeps_2d, landmarks):
    # Solves for 6-DoF pose using Perspective-n-Point algorithm [G]
    return iterative_pnp_solver(keeps_2d, landmarks)
```

**Parameters:**
*   **Parametric Encoding Spatial Resolution:** 6 cm [S1]. Values >20 cm cause rapid accuracy decrease; values <10 cm converge to stable accuracy [S1].
*   **Rendering Evaluation Resolution:** 640 × 480 pixels [S1].

**Edge Cases and Pitfalls:**
*   **Resolution Sensitivity:** Using a parametric encoding resolution greater than 20 cm leads to a rapid decrease in localization accuracy [S1].
*   **Descriptor Bias:** Using auto-encoder-based biased alpha-blending (as in [44]) yields less accurate localization results compared to the unbiased 3D descriptor learning approach [S1].
*   **Anisotropic Gaussians:** Without position/scale regularization, Gaussians may become anisotropic, leading to geometric errors and unstable localization [S1].

## Operating characteristics
*   **Time Complexity:** Training time is 25 minutes on the "manolis" scene from the 12-Scenes dataset [S1]. This is significantly faster than point-based neural implicit approaches like PNeRFLoc, which take 1 hour [S1].
*   **Memory Complexity:** Memory usage is 112 MB [S1]. This is 7x less than PNeRFLoc (788 MB) because descriptors are learned from a 3D feature decoder rather than stored for each primitive [S1].
*   **Rendering Speed:** 498 FPS at 640 × 480 resolution [S1]. This is 2000 times faster than PNeRFLoc (0.23 FPS) [S1].
*   **Localization Accuracy:** Median localization errors across the 12-Scenes dataset are <1.6 cm translation and <0.6 degrees rotation [S1]. On the Replica dataset, it achieves higher PSNR (+4.302), SSIM (+0.074), and LPIPS improvement (+0.163) compared to PNeRFLoc [S1].
*   **Ablation Impact:** Using position/scale regularization reduces error by an average of 1.57 cm translation and 0.32 degrees rotation across four Replica scenes [S1].
*   **Strengths:** Real-time high-quality novel view rendering, low memory footprint, high localization accuracy, suitable for AR/VR applications [S1].
*   **Limitations:** Performance on "Apt2/kitchen" scene is slightly lower than PNeRFLoc [S1]. Requires careful tuning of parametric encoding resolution [S1].

## Background
SplatLoc was introduced as an efficient and novel visual localization approach based on 3D Gaussian primitives, designed to be more suitable for AR/VR than traditional localization methods [S1]. It addresses the limitations of previous methods that used biased alpha-blending for descriptor compression or relied on slow neural implicit representations [S1]. The method demonstrates its utility in AR applications, such as virtual object insertion and physical collision simulation, on the Replica Room 0 scene [S1].

## Sources
[S1] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
