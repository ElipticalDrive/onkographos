# ViP-NeRF

Also called: Visibility Prior NeRF

## Overview
ViP-NeRF enhances Neural Radiance Field (NeRF) efficiency in limited input scenarios by standardizing the training procedure with a visibility prior derived from Planar Scanning Volume (PSV) [S1, S2]. It introduces visibility priors to supervise density and improve rendering quality under sparse input view conditions (fewer than 50-100 views), preventing artifacts caused by insufficient training data [S2]. Unlike methods that rely on pre-trained depth estimators or semantic segmentation, ViP-NeRF computes visibility directly from geometric consistency between views without requiring pre-training [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of sparse input images $\{I_i\}$ with known camera poses.
*   **Outputs:** A trained NeRF model parameterized by density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x}, \mathbf{d})$, where density is supervised by visibility priors [S2].

**Data Structures:**
*   **Visibility Prior Map ($V$):** A 2D map corresponding to the primary view image, where each pixel indicates visibility based on thresholded minimum error [S2].
*   **Planar Scanning Volume (PSV):** A collection of warped image planes representing different depth hypotheses, created by warping a secondary view to the main view [S2].

**Algorithm Steps:**

1.  **Visibility Regularization Setup:** The method assumes that visibility of pixels in different input views provides a reliable estimate to supervise the NeRF density [S2].
2.  **Visibility Prior Estimation:** For a given "main view" $I_m$ and a "secondary view" $I_s$:
    a.  **Plane Scan Volume Creation:** Create a set of depth planes for the secondary view [S2]. Warp the image $I_s$ onto these depth planes projected into the coordinate system of the main view $I_m$ [S2]. This generates a stack of warped images corresponding to different depth hypotheses [S2].
    b.  **Error Map Computation:** Compare each warped plane from the secondary view with the corresponding pixels in the main view $I_m$ [S2]. Compute an error map (e.g., photometric error) for each depth plane [S2]. The error map $E_d(\mathbf{u})$ for depth $d$ at pixel $\mathbf{u}$ measures the discrepancy between the warped secondary view and the main view [S2].
    c.  **Minimum Error Selection:** Identify the minimum error among all depth planes for each pixel: $E_{min}(\mathbf{u}) = \min_d E_d(\mathbf{u})$ [S2].
    d.  **Thresholding:** Threshold the minimum error map to obtain the visibility prior map $V$ [S2]. Pixels with $E_{min}(\mathbf{u}) < \tau$ (where $\tau$ is a threshold) are considered visible; others are occluded or unreliable [S2].
3.  **Density Supervision:** Use the visibility prior map $V$ to supervise the NeRF training [S2]. The density $\sigma(\mathbf{x})$ along the ray is constrained such that visible regions are encouraged to have appropriate density, while occluded regions are suppressed [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_visibility_prior(main_view, secondary_view, camera_poses, depth_hypotheses, threshold):
    # Standard projection and warping [G]
    min_error_map = [[float('inf')] * W for _ in range(H)]
    for depth in depth_hypotheses:
        warped = warp_image(secondary_view, camera_poses, depth)
        error_map = [[abs(warped[y][x] - main_view[y][x]) for x in range(W)] for y in range(H)]
        for y in range(H):
            for x in range(W):
                if error_map[y][x] < min_error_map[y][x]:
                    min_error_map[y][x] = error_map[y][x]
    visibility_map = [[1.0 if min_error_map[y][x] < threshold else 0.0 for x in range(W)] for y in range(H)]
    return visibility_map

def train_vip_nerf(images, poses, visibility_priors, num_epochs, lr, lambda_vis):
    model = initialize_nerf() # Standard NeRF initialization [G]
    optimizer = SGD(model.parameters(), lr=lr)
    for epoch in range(num_epochs):
        for image, pose, vis_prior in zip(images, poses, visibility_priors):
            rays = sample_rays_through_image(image) # Standard ray sampling [G]
            rgb, density = render_rays(model, rays, pose) # Standard volume rendering [G]
            rendering_loss = sum((rgb[i] - image[i])**2 for i in range(len(rgb))) / len(rgb)
            visibility_loss = sum((density[i] - vis_prior[i])**2 for i in range(len(density))) / len(density)
            total_loss = rendering_loss + lambda_vis * visibility_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
    return model
```

**Parameters:**
*   **Threshold ($\tau$):** The error threshold for visibility determination. Not given in the sources.
*   **Depth Hypotheses:** The set of depth values used for plane scanning [S2].
*   **$\lambda_{vis}$:** Weight for the visibility loss. Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Visibility-Based Interpolation
Interpolation methods that weigh Block-NeRFs based on per-pixel or per-image predicted visibility to improve sharpness of distant areas [S3]. On the Mission Bay dataset, Pixelwise Visibility achieved a PSNR of 27.39 and Imagewise Visibility achieved a PSNR of 27.41 [S3]. These methods produce sharper reconstructions of far-away areas but are prone to temporal inconsistency, making them suitable only for still images [S3].

## Operating characteristics
*   **Time and Memory Complexity:** Requires computing warps for multiple depth planes per view pair, increasing prior estimation cost, but avoids pre-training setup time [S2].
*   **Measured Performance:** On RealEstate-10K, achieves a PSNR 3–4 points higher than prior methods in 2, 3, and 4 input views [S2].
*   **Scaling:** Designed for sparse view scenarios (fewer than 50–100 views) [S2].
*   **Strengths and Limitations:** Strengths include improved sparse-view rendering quality without pre-training [S2]. Not given in the sources.
*   **When to use:** Sparse view synthesis where pre-trained depth or semantic models are unavailable [S2].
*   **When not:** Dense view scenarios or video rendering requiring temporal consistency [S3].

## Background
ViP-NeRF was introduced as a method to enhance NeRF efficiency in limited input scenarios by standardizing the training procedure with visibility prior derived from Planar Scanning Volume (PSV) [S1]. It is cited as [129] in the review [S1]. The method addresses the problem of rendering quality degradation in sparse view synthesis by introducing visibility priors to supervise density [S2].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
[S3] Block-NeRF: Scalable Large Scene Neural View Synthesis, https://doi.org/10.1109/cvpr52688.2022.00807, fetched 2026-10-26
