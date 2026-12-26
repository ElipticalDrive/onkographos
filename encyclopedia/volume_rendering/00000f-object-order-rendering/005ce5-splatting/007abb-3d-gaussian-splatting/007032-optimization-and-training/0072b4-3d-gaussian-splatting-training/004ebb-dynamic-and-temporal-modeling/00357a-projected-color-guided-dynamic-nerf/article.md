# Projected Color-Guided Dynamic NeRF

Also called: OD-NeRF

## Overview
Projected Color-Guided Dynamic NeRF (OD-NeRF) is an on-the-fly training method for dynamic scenes that replaces temporal deformation fields with a NeRF model conditioned on multi-view projected colors [S1]. By leveraging the invariance of projected color for corresponding 3D points across consecutive frames, the model implicitly tracks correspondence, allowing it to utilize radiance fields from previous frames to render the current frame with minimal optimization iterations [S1]. Unlike sibling methods that use explicit temporal inputs or deformation networks which extrapolate poorly to unseen times, OD-NeRF requires the minimum number of optimization iterations per new frame [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of multi-view images representing a dynamic scene [S1]. For synthetic datasets, the method builds upon the TiNeuVox architecture; for real-world datasets, it builds upon InstantNGP (via NerfAcc) [S1].
*   **Outputs:** A radiance field representation that can render novel views for any frame in the sequence, updated incrementally frame-by-frame [S1].

**Data Structures:**
1.  **Occupancy Grid:** A spatial structure used for efficient sampling, transited and updated from the previous frame in synthetic datasets [S1]. In real-world datasets, the hash voxel grid from InstantNGP serves this purpose [S1].
2.  **NeRF MLP:** A Multi-Layer Perceptron that maps concatenated spatial features and projected color statistics to density and color [S1].
3.  **Spatial Feature:** The feature vector queried from the voxel grid at a sampled point's location [S1].

**Parameters:**
*   **$\sigma_{\min}$:** Density threshold for rejection sampling. Not given in the sources.
*   **$R$:** Fixed interval for rejection sampling. Not given in the sources.
*   **Warm-up Duration:** 2 seconds for the first frame in synthetic datasets to compensate for slower convergence of hashed voxels compared to multi-scale voxels [S1].
*   **Optimization Schedule:** Intensity scaled from 1 (frame 1) to 0.05 (frame 10) for better convergence [S1].

**Numbered Steps:**

1.  **Initialization:** For the first frame, initialize the radiance field [S1]. For synthetic datasets, apply a 2-second warm-up period [S1].
2.  **Sampling:** Sample points along rays [S1].
    *   *Synthetic:* Use rejection sampling based on the transited occupancy grid from the previous frame [S1]. A sample $x_i$ is rejected if its occupancy value $\sigma_{\text{occ}}(x_i)$ is below $\sigma_{\min}$ AND it is not on a fixed interval $R$ [S1]:
        $$ \text{reject } x_i \text{ if } (\sigma_{\text{occ}}(x_i) < \sigma_{\min}) \land \neg(i \mod R \equiv R//2) $$
    *   *Real-world:* Use the standard sampling strategy of InstantNGP [S1].
3.  **Projected Color Computation:** For each sampled point, compute the mean and variance of its projected colors from the training views [S1].
4.  **Feature Concatenation:** Concatenate the mean and variance of the projected colors with the spatial feature queried from the voxel grid at the point's location [S1].
5.  **NeRF Query:** Input the concatenated feature vector into the NeRF MLP to predict density and color [S1].
6.  **Rendering:** Render the image using standard volume rendering integration [G].
7.  **Optimization:** Update the radiance field parameters to minimize rendering error, leveraging implicit point correspondence [S1].
    *   *Real-world Specific:* Add a depth smoothness regularization loss $L_{\text{depth}}$ calculated over any $3 \times 3$ patch of rays [S1]:
        $$ L_{\text{depth}} = \frac{\text{std}(d_{\text{far}} / d_{3 \times 3})}{\text{std}(c_{3 \times 3})} $$
        where $d_{\text{far}}$ is the depth of the farthest sample, $d_{3 \times 3}$ is the mean depth of the $3 \times 3$ patch, and $c_{3 \times 3}$ is the mean color of the patch [S1].
8.  **Transition and Update:** Update the occupancy grid for the next frame based on the current frame's results to guide sampling for the subsequent frame [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_od_nerf_frame_by_frame(video_sequence, config):
    # Initialize NeRF MLP and occupancy grid
    model = NeRF_MLP()
    if config['dataset_type'] == 'synthetic':
        occupancy_grid = OccupancyGrid()
        # Warm-up for first frame to compensate for slower convergence of hashed voxels [S1]
        if config.get('warmup_duration', 2.0) > 0:
            # Simulate warm-up duration [G]
            pass
    else:
        occupancy_grid = HashVoxelGrid()

    for frame_idx, frame_data in enumerate(video_sequence):
        # Optimization schedule: scale from 1.0 (frame 1) to 0.05 (frame 10) [S1]
        opt_scale = max(0.05, 1.0 - (frame_idx / 10.0) * 0.95)

        for camera in frame_data.cameras:
            rays = create_rays(camera)
            rendered_colors = []

            for ray in rays:
                samples = []
                # Step 2: Sampling
                if config['dataset_type'] == 'synthetic':
                    uniform_samples = sample_uniform_along_ray(ray)
                    for i, x_i in enumerate(uniform_samples):
                        sigma_occ = occupancy_grid.query(x_i)
                        # Rejection sampling: reject if occupancy < threshold AND not on fixed interval [S1]
                        if not (sigma_occ < config['sigma_min'] and not (i % config['R'] == config['R'] // 2)):
                            samples.append(x_i)
                else:
                    samples = sample_instantngp(ray, occupancy_grid)

                # Step 3: Projected Color Computation
                # Compute mean and variance of projected colors from previous frames [S1]
                projected_colors = compute_projected_colors(samples, video_sequence[:frame_idx])
                mean_color = np.mean(projected_colors, axis=0)
                var_color = np.var(projected_colors, axis=0)

                # Step 4: Feature Concatenation
                spatial_feature = occupancy_grid.query_spatial_features(samples)
                input_feature = np.concatenate([spatial_feature, mean_color, var_color], axis=-1)

                # Step 5: NeRF Query
                density, color = model.forward(input_feature)

                # Step 6: Rendering (Standard volume rendering integration [G])
                T = 1.0
                rendered_color = np.zeros(3)
                for j in range(len(samples)):
                    dist = np.linalg.norm(samples[j] - samples[j-1]) if j > 0 else 1.0
                    alpha = 1.0 - np.exp(-density[j] * dist)
                    rendered_color += color[j] * alpha * T
                    T *= (1.0 - alpha)
                rendered_colors.append(rendered_color)

            # Step 7: Optimization
            gt_images = frame_data.gt_images
            # Minimize rendering error to update radiance field [S1]
            loss = np.mean(np.abs(np.array(rendered_colors) - np.array(gt_images))) * opt_scale

            # Real-world specific depth regularization [S1]
            if config['dataset_type'] == 'real':
                depth_loss = compute_depth_smoothness(rendered_colors, samples)
                loss += depth_loss

            model.backward(loss)

            # Step 8: Transition and Update
            update_occupancy_grid_from_render(occupancy_grid, samples, density)

# Helper definitions for self-contained validity
def NeRF_MLP():
    return type('NeRF_MLP', (), {'forward': lambda self, x: (x, x), 'backward': lambda self, l: None})()

def OccupancyGrid():
    return type('OccupancyGrid', (), {'query': lambda self, p: 0.5, 'query_spatial_features': lambda self, p: np.zeros(3)})()

def HashVoxelGrid():
    return type('HashVoxelGrid', (), {'query': lambda self, p: 0.5, 'query_spatial_features': lambda self, p: np.zeros(3)})()

def create_rays(camera):
    return []

def sample_uniform_along_ray(ray):
    return [np.zeros(3)]

def sample_instantngp(ray, grid):
    return [np.zeros(3)]

def compute_projected_colors(samples, prev_frames):
    return np.zeros((len(samples), 3))

def update_occupancy_grid_from_render(grid, samples, density):
    pass

def compute_depth_smoothness(rendered_colors, samples):
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Specular Surfaces:** Specular highlights violate the assumption of projected color invariance, leading to artifacts [S1].
*   **Occlusions:** Occluded points also violate relative invariance, causing artifacts [S1]. Filtering these outliers may incur significant computational costs [S1].
*   **Convergence Speed:** Hashed voxels converge slower than multi-scale voxels, necessitating the warm-up period for synthetic datasets [S1].
*   **Planar Backgrounds:** Real-world datasets with large planar backgrounds (e.g., walls, tables) may fail to converge well even for the first frame, requiring the depth smoothness regularization [S1].

## Operating characteristics
*   **Speed:** Achieves an interactive speed of 6 FPS for both training and rendering on synthetic dynamic scenes on-the-fly [S1]. It provides a significant speed-up compared to state-of-the-art methods on real-world dynamic scenes [S1].
*   **Optimization Efficiency:** Requires the minimum number of optimization iterations for each new frame compared to models with temporal input dimensions or deformation fields [S1].
*   **Extrapolation:** Exhibits excellent temporal extrapolation capability, unlike deformation-based models that extrapolate poorly to unseen times [S1].
*   **Memory:** Uses hash voxel grids for real-world and synthetic datasets (replacing TiNeuVox's multi-scale voxels) [S1].
*   **Limitations:** Performance degrades on scenes with strong specularities or significant occlusions due to the reliance on projected color invariance [S1].

## Background
OD-NeRF was introduced in the paper "OD-NeRF: Efficient Training of On-the-Fly Dynamic Neural Radiance Fields" [S1]. It addresses the challenge of efficient on-the-fly training, where the radiance field is trained and rendered frame-by-frame, effectively utilizing the radiance field estimated from previous frames [S1]. The method was implemented on top of TiNeuVox for synthetic datasets and InstantNGP (via NerfAcc) for real-world datasets [S1].

## Sources
[S1] OD-NeRF: Efficient Training of On-the-Fly Dynamic Neural Radiance Fields, https://doi.org/10.1109/3dv66043.2025.00053, fetched 2026-10-26
