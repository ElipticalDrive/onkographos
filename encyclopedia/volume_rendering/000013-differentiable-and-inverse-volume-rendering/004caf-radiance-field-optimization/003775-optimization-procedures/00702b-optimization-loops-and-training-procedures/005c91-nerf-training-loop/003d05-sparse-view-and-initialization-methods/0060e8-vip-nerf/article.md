# ViP-NeRF
Also called: Visibility Prior NeRF

## Overview
ViP-NeRF enhances NeRF efficiency and rendering quality in limited input scenarios (typically fewer than 50–100 views) by introducing a visibility prior derived from Planar Scanning Volumes (PSV) [S1, S2]. It prevents artifacts caused by insufficient training data by using multi-view geometric consistency to supervise the density field $\sigma(\mathbf{x})$ [S2]. Builds on [Sparse View and Initialization Methods](9394-sparse-view-and-initialization-methods.md) [S1, S2]. It differs from [NeRFVS](8667-nerfvs.md), [Sparse NeRF Reconstruction with Geometric and Semantic Initialization](8779-sparse-nerf-reconstruction-with-geometric-and-semantic-initi.md), and [SAX-NeRF](10031-sax-nerf.md) by computing visibility priors directly from warped depth planes without requiring auxiliary networks or pre-training [S2].

## How it works
**Inputs:** A set of $N$ input images $\{I_i\}$ with known camera poses $\{P_i\}$ [S2].
**Outputs:** Trained NeRF parameters $\theta$ mapping $(\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G].

**Data Structures:**
1. **Visibility Prior Map:** A 2D binary array $V \in \{0, 1\}^{H \times W}$ for the main view, where $1$ indicates visible pixels and $0$ indicates occluded/invalid pixels [S2].
2. **Planar Scanning Volume (PSV):** A 3D tensor $\mathcal{P} \in \mathbb{R}^{K \times H \times W \times 3}$ storing warped RGB planes for $K$ depth hypotheses [S2].

**Algorithm Steps:**
1. **Visibility Prior Estimation:**
   a. Select a main view $I_m$ and a secondary view $I_s$ [S2].
   b. Define $K$ depth planes $D = \{d_1, \dots, d_K\}$ spanning the expected scene depth range [S2].
   c. For each $d_k \in D$, warp $I_s$ to the coordinate system of $I_m$ using $P_m$, $P_s$, and $d_k$ to obtain $W(I_s, d_k)$ [S2].
   d. Compute the photometric error map $E_k$ between $I_m$ and the warped plane for each depth hypothesis [S2].
   e. Identify the minimum error across all planes for each pixel coordinate $(u, v)$ [S2].
   f. Threshold the minimum error map to generate the visibility prior map $V_m$ [S2].
2. **Density Regularization:**
   a. During NeRF training, render the standard NeRF output (color $\hat{\mathbf{c}}$ and accumulated alpha $\hat{\alpha}$) for rays passing through $I_m$ [G].
   b. Compute the standard photometric loss between the rendered image and the ground truth main view image [G].
   c. Compute a visibility-aware density loss $\mathcal{L}_{\text{vis}}$ using $V_m$ to supervise the density distribution along rays [S2].
   d. Optimize the model parameters to minimize the total loss over the input views [S2].
3. **Training Loop:**
   The visibility priors are computed directly from the input views without requiring any pre-training of the NeRF itself [S2].

**Formulas:**
* Photometric error for plane $k$: $E_k(u, v) = \| I_m(u, v) - W(I_s, d_k)(u, v) \|_1$ [S2, G].
* Minimum error map: $E_{\min}(u, v) = \min_{k} E_k(u, v)$ [S2].
* Visibility prior map: $V_m(u, v) = \mathbb{I}(E_{\min}(u, v) < \tau)$ [S2, G].
* Total loss: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{photo}} + \lambda \mathcal{L}_{\text{vis}}$ [S2, G].
* Symbols: $(u, v)$ are pixel coordinates, $W(\cdot)$ denotes geometric warping, $\tau$ is the error threshold, and $\lambda$ is the loss weighting hyperparameter [S2, G].

**Parameters:**
* Threshold $\tau$, plane count $K$, and loss weight $\lambda$: Not given in the sources.

**Edge Cases and Pitfalls:**
* Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_visibility_prior(main_view, secondary_view, pose_main, pose_secondary, depth_planes):
    # Warp secondary view to main view for each depth plane
    error_maps = []
    for d in depth_planes:
        warped = warp_image(secondary_view, pose_main, pose_secondary, d)
        error_maps.append(l1_error(main_view, warped))
    # Minimum error across planes
    min_error = min(error_maps, axis=0)
    # Threshold to get binary visibility map
    visibility_map = (min_error < threshold).astype(float)
    return visibility_map

def train_vip_nerf(input_images, poses, depth_planes, threshold, lambda_vis):
    # Precompute visibility priors for all view pairs
    priors = {}
    for i in range(len(input_images)):
        for j in range(len(input_images)):
            if i != j:
                priors[(i, j)] = compute_visibility_prior(
                    input_images[i], input_images[j], poses[i], poses[j], depth_planes
                )
    # Standard NeRF training loop with visibility regularization
    for epoch in range(max_epochs):
        for i in range(len(input_images)):
            # Render NeRF output for main view i
            rendered_color, accumulated_alpha = render_nerf(poses[i], depth_samples)
            # Standard photometric loss
            loss_photo = mse(rendered_color, input_images[i])
            # Visibility-aware density loss (penalize density where prior=0, encourage where prior=1)
            loss_vis = compute_visibility_loss(rendered_color, accumulated_alpha, priors[(i, i)])
            # Total loss and gradient step
            total_loss = loss_photo + lambda_vis * loss_vis
            optimize_parameters(total_loss)
```

## Subtopics

### Visibility-Based Interpolation
Interpolation methods that weigh Block-NeRFs based on per-pixel or per-image predicted visibility to improve the sharpness of distant areas in large scene synthesis [S3]. On the Mission Bay dataset, Pixelwise Visibility achieved a PSNR of 27.39 and Imagewise Visibility achieved a PSNR of 27.41 [S3]. These methods produce sharper reconstructions of far-away areas but are prone to temporal inconsistency, making them suitable only for still images [S3].

## Operating characteristics
* **Performance:** On the RealEstate-10K dataset, ViP-NeRF achieves a PSNR index 3–4 points higher than the latest papers in 2, 3, and 4 input views [S2].
* **Strengths:** Does not require pre-training; effective for very sparse views (2–4 views) [S2].
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Limitations:** Not given in the sources.

## Background
ViP-NeRF was introduced as a method to improve NeRF efficiency in limited input scenarios by standardizing the training procedure with a visibility prior derived from Planar Scanning Volume (PSV) [S1]. It is discussed in comprehensive reviews of NeRF-based visual rendering [S1]. The method is cited as reference [129] in the SHERF framework overview [S1].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
[S3] Block-NeRF: Scalable Large Scene Neural View Synthesis, https://doi.org/10.1109/cvpr52688.2022.00807, fetched 2026-10-26
