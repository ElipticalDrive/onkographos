# SpS-NeRF

Also called: SparseSat-NeRF

## Overview
SpS-NeRF is a NeRF variant adapted for sparse single-date satellite images that employs dense depth supervision guided by a cross-correlation similarity metric from traditional semi-global MVS (SGM) matching [S1]. It extends Sat-NeRF to handle novel view generation and 3D geometry reconstruction from sparse satellite views by jointly optimizing RGB and depth losses, using uncertainty metrics from SGM correlation maps to robustify the supervision [S1]. Unlike learning-based depth completion methods used in indoor scenes, SpS-NeRF leverages traditional SGM, which is sufficient for satellite scenarios and avoids the need for ground truth depth maps for training [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ sparse satellite images with known camera poses (RPC functions as per Sat-NeRF), and corresponding dense depth maps computed via Semi-Global Matching (SGM) on downsampled images (factor 4) [S1]. The input depth maps are incomplete (due to occlusions) and imprecise (4x larger Ground Sample Distance) [S1].
*   **Outputs:** A neural radiance field model capable of rendering novel views and a refined Digital Surface Model (DSM) [S1].

**Data Structures:**
*   **Neural Network:** A fully-connected (non-convolutional) deep network $F_\Theta$ defining the continuous volumetric representation, identical to Sat-NeRF but omitting modules for transient objects and solar correction modeling, as the method targets synchronous acquisitions [S1].
*   **SGM Correlation Maps:** Used to derive an uncertainty metric $corr(r)$ for each ray $r$ [S1].

**Numbered Steps:**

1.  **Ray Sampling:** For each pixel in the target view, cast a ray $r$ through the scene [S1]. Use guided ray sampling borrowed from Roessle et al. (2022) [S1]. The sampling is influenced by the uncertainty metric $corr(r)$ [S1].
2.  **Query Points:** Sample $N$ query points $x_i$ along the ray $r$ through the 3D field [S1].
3.  **Network Forward Pass:** Query the network $F_\Theta$ at each $x_i$ to obtain density $\sigma_i$ and color $c_i$ [S1].
4.  **Volume Rendering (RGB):** Compute the accumulated color $C(r)$ for the ray using standard volume rendering integration [S1]:
    $$
    C(r) = \sum_{i=1}^{N} T_i \alpha_i c_i
    $$
    where:
    *   $\alpha_i = 1 - e^{-\sigma_i \delta_i}$ is the opacity of the current query point $x_i$ [S1],
    *   $\delta_i = t_{i+1} - t_i$ is the distance between adjacent query points [S1],
    *   $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the probability that the ray reaches $x_i$ without being blocked [S1].
5.  **Uncertainty Metric Calculation:** Compute the uncertainty metric $corr(r)$ based on the SGM cross-correlation maps [S1]. This metric is applied three times during optimization:
    *   (i) As a weight applied to the final depth loss [S1].
    *   (ii) As a threshold to determine whether the depth loss should be activated [S1].
    *   (iii) In guided ray sampling [S1].
    *   *Note:* The exact formula for $corr(r)$ is referenced as Equation (5) in the source but is not explicitly provided in the text snippets [S1]. The source states that for the ablation variant "SpS-NeRF \Corr", $corr(r)=1$ for every pixel [S1].
6.  **Depth Supervision:** Compute a depth loss similar to DDPNeRF [S1]. The loss encourages the network to estimate the depth within a margin $m$ of the input depth, weighted by $corr(r)$ [S1]. The exact loss formulation is referenced as Equation (6) in the source but is not explicitly provided in the text snippets [S1].
7.  **Joint Optimization:** Optimize the network parameters $\Theta$ by minimizing a combined loss of RGB rendering error and the weighted depth loss [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_step(images, depths, corr_maps, model, optimizer, m):
    total_loss = 0
    for img, depth_map, corr_map in zip(images, depths, corr_maps):
        rays = [img.pose.camera_ray(x, y) for y in range(img.height) for x in range(img.width)]
        rendered_colors, rendered_depths, weights, masks = [], [], [], []

        for r in rays:
            # Guided ray sampling influenced by uncertainty (Eq 5/6 context)
            # [G] Exact guided sampling algorithm from Roessle et al. (2022) is not detailed in sources; standard uniform sampling is used
            points = r.sample_uniform(128)
            sigma, color = model.query(points)
            N = len(points)

            # Volume rendering
            deltas = [points[i+1] - points[i] for i in range(N-1)] + [0.0]
            alpha = [1.0 - math.exp(-sigma[i] * deltas[i]) for i in range(N)]
            T = [1.0]
            for i in range(N-1):
                T.append(T[-1] * (1.0 - alpha[i]))
            rendered_c = sum(T[i] * alpha[i] * color[i] for i in range(N))
            rendered_d = sum(T[i] * alpha[i] * points[i] for i in range(N))

            rendered_colors.append(rendered_c)
            rendered_depths.append(rendered_d)
            weights.append(corr_map[r.pixel])
            # [G] Threshold logic not specified in sources; assume binary mask based on corr threshold
            masks.append(corr_map[r.pixel] < 0.5)

        rendered_colors = torch.stack(rendered_colors)
        rendered_depths = torch.stack(rendered_depths)
        weights = torch.stack(weights)
        masks = torch.stack(masks)

        rgb_loss = torch.mean((rendered_colors - img.pixel_values) ** 2)
        depth_error = torch.abs(rendered_depths - depth_map)
        # [G] Exact Eq 6 not provided; implementing described weighted margin loss
        depth_loss = torch.mean(masks * weights * torch.clamp(depth_error - m, min=0))
        loss = rgb_loss + 1.0 * depth_loss # [G] lambda_depth not specified
        total_loss += loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    return total_loss
```

**Parameters:**
*   **SGM Downsampling Factor:** 4 [S1].
*   **Margin $m$:** Used in depth loss formulation (value not specified in sources) [S1].
*   **Loss Weighting:** The balance between RGB and depth loss is implicit in the joint optimization; specific weights are not detailed in the provided text [S1].

**Edge Cases and Pitfalls:**
*   **Flat Surfaces:** SpS-NeRF lacks regularization on flat surfaces, leading to local irregularities, a common problem in NeRFs [S1]. Adding semantic information might be a possible solution [S1].
*   **GT Bias:** In the Djibouti dataset, the Ground Truth DSM was generated with the same SGM as the best performing SGM baseline ($SGM_{scl1}$), potentially biasing the comparison [S1].
*   **SGM Outliers:** SGM is susceptible to outliers, so the GT DSM is likely corrupted with some erroneous depth estimations [S1].
*   **Sparse Depths:** Without dense depths, sparse depths are not enough to complete missing information with 2 or 3 input images [S1].

## Subtopics

### Sat-NeRF
The parent method, an end-to-end model for learning multi-view satellite photogrammetry using native satellite camera models (RPC functions) [20274-sat-nerf.md].

### DDPNeRF
A method that learns a depth completion network from sparse depth maps, using explicit depth loss [S1]. SpS-NeRF borrows the depth supervision concept but replaces the learning-based prediction with SGM [S1].

### Roessle et al. (2022)
The source of the guided ray sampling strategy used in SpS-NeRF [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   **DFC2019 (2 views):** PSNR 20.2, SSIM 0.87, MAEin 3.02, MAEout 7.77 [S1].
    *   **DFC2019 (3 views):** PSNR 19.06, SSIM 0.86, MAEin 4.63, MAEout 2.05 [S1].
    *   **Djibouti (2 views):** PSNR 32.85, SSIM 0.92, MAEin 1.57, MAEout 1.15 [S1].
    *   **Djibouti (3 views):** PSNR 36.26, SSIM 0.95, MAEin 1.35, MAEout 0.81 [S1].
*   **Comparison with Baselines:**
    *   Outperforms NeRF and Sat-NeRF in all scenarios [S1].
    *   Better than $SGM_{scl1}$ (full-resolution SGM) in occluded and poorly textured areas (MAEout) [S1].
    *   Worse than $SGM_{scl1}$ in altitude extraction on valid pixels (MAEin) due to lack of regularization [S1].
    *   Better than $SGM_{scl1}$ close to building outlines and free of outliers [S1].
*   **Ablation Results (DFC2019 2 views):**
    *   Dense Sat-NeRF (vanilla Sat-NeRF with dense depths): PSNR 19.39, SSIM 0.86, MAEin 3.58, MAEout 7.91 [S1].
    *   SpS-NeRF \Corr (deactivated uncertainty metric): PSNR 19.67, SSIM 0.86, MAEin 3.21, MAEout 8.03 [S1].
    *   Full SpS-NeRF: PSNR 20.2, SSIM 0.87, MAEin 3.02, MAEout 7.77 [S1].
*   **Strengths:** Robust to shadows and transient objects (inherited from Sat-NeRF context, though transient modeling is omitted in SpS-NeRF for synchronous data), handles sparse views effectively, improves upon traditional SGM in occluded areas [S1].
*   **Limitations:** Lacks regularization on flat surfaces, sensitive to SGM outliers in GT, requires SGM pre-processing.
*   **When to use:** Sparse single-date satellite imagery where traditional MVS fails in occluded/poorly textured areas and learning-based depth prediction is not desired or feasible [S1].
*   **When not to use:** Dense view scenarios, indoor scenes (where learning-based methods like NerfingMVS/DDPNeRF are better), or when high precision on flat surfaces is critical without semantic regularization [S1].

## Background
SpS-NeRF was presented in 2023 by Zhang et al. in the ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences [S1]. It is an extension of Sat-NeRF (Marí et al., 2022) and incorporates concepts from DDPNeRF (Roessle et al., 2022) [S1]. The method was developed to address the challenge of generating convincing scene geometries from sparse satellite views, which is rare in earth observation compared to the many views required by standard NeRF variants [S1]. The research was funded by CNES (Centre national d’études spatiales) and the Djibouti dataset was obtained through the CNES ISIS framework [S1]. Numerical computations were performed on the SCAPAD cluster processing facility at the Institute de Physique du Globe de Paris [S1].

## Sources
[S1] Sparsesat-Nerf Dense Depth Supervised Neural Radiance Fields for Sparse Satellite Images, https://doi.org/10.5194/isprs-annals-X-1-W1-2023-895-2023, fetched 2026-10-26
