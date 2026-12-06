# Plenoxels Training
Also called: Plenoxels Training Implementation
## Overview
This method implements the training procedure for Plenoxels, an explicit voxel-based radiance field representation, and saves the final optimized voxel grid [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:** Multi-view images of a scene and corresponding camera poses [G].
**Outputs:** A final voxel grid saved to `./saved_grids/` with a fixed resolution of $128 \times 128 \times 128$ [S1, unofficial].

### Data Structures
The Plenoxels representation consists of two components stored in the voxel grid: coordinates of sparse voxels and their features, which include density values ($\sigma$) and spherical harmonic coefficients for color [S2].

### Steps
1. **Initialization:** Initialize the voxel grid with the target resolution of $128 \times 128 \times 128$ [S1, unofficial].
2. **Optimization:** Run the training loop defined in `main.py` [S1, unofficial]. The optimizer updates voxel opacity ($\sigma$) and SH coefficients using gradient-based optimization [G]. Specific learning rate schedules and parameters are handled by the configuration layer [G].
3. **Termination:** Upon completion, save the optimized voxel grid to the output directory `./saved_grids/` [S1, unofficial].

### Parameters
- **Grid Resolution:** $128 \times 128 \times 128$ [S1, unofficial].
- **Hardware:** Single GPU [S1, unofficial].
- **Runtime:** Approximately 30 minutes [S1, unofficial].

### Edge Cases and Pitfalls
- **Precision:** Not given in the sources [G].
- **Boundaries:** The method assumes a bounded scene volume mapped to the $128^3$ grid [G].
- **Degenerate Input:** Not given in the sources [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_along_rays(density, sh, poses):
    # Standard volume rendering: integrates density and SH color along rays
    return [render_ray(density, sh, p) for p in poses]

def compute_gradients(loss, params):
    # Standard backpropagation
    return [grad(loss, p) for p in params]

def write_arrays(density, sh, output_dir):
    # Writes arrays to disk
    save(density, sh, output_dir)

def train_plenoxels(input_images, camera_poses, output_dir="./saved_grids/"):
    resolution = 128
    SH_BANDS = 9
    voxel_density = zeros((resolution, resolution, resolution))
    voxel_sh = zeros((resolution, resolution, resolution, SH_BANDS))

    # Load configuration: learning rate, optimizer, batch size from parent config
    learning_rate = 0.01
    batch_size = 16

    for i in range(0, len(input_images), batch_size):
        images = input_images[i:i+batch_size]
        poses = camera_poses[i:i+batch_size]

        rendered = integrate_along_rays(voxel_density, voxel_sh, poses)
        loss = sum((rendered - images)**2) / len(images)

        grad_density, grad_sh = compute_gradients(loss, [voxel_density, voxel_sh])
        voxel_density -= learning_rate * grad_density
        voxel_sh -= learning_rate * grad_sh

    write_arrays(voxel_density, voxel_sh, output_dir)
```
Note: The internal optimization loop details (learning rate decay, specific loss terms) are delegated to the [Plenoxels Optimization Configuration](929-plenoxels-optimization-configuration.md) [G].
## Subtopics

### 3D Classification with Spatially Sparse Convolutions
This variant uses Plenoxels as input for 3D classification networks implemented with spatially sparse convolutional layers [S2]. It directly takes sparse voxels from Plenoxels as input, consisting of coordinates and features (SH coefficients and density values) [S2]. Data augmentation includes geometric methods (random rotation, coordinate dropout, random horizontal flip, coordinate uniform translation, random scaling) and feature-level augmentation (random feature jittering) [S2]. The optimizer is SGD with an initial learning rate of 0.1, cosine annealing for 100K iterations, and a batch size of 16 [S2]. Training is performed on a single GPU [S2].

### LipRF
LipRF utilizes a Lipschitz network to convert a pre-trained appearance representation into a stylized 3D scene [S3]. It is guided by style emulation through 2D PST methods on each view [S3]. Under the Lipschitz condition, adaptive regularization and gradual gradient aggregation are applied to balance reconstruction fidelity, stylization quality, and computational efficiency [S3].

## Operating characteristics
- **Time Complexity:** Approximately 30 minutes on a single GPU [S1, unofficial].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Trained on a single GPU [S1, unofficial].
- **Scaling:** The method produces a fixed $128 \times 128 \times 128$ grid [S1, unofficial]. Scaling to higher resolutions or progressive growing is handled by variants like [Plenoxels Training with Progressive Growing](1493-plenoxels-training-with-progressive-growing.md) [G].
- **Strengths:** Fast training time; explicit grid structure allows for easy saving and downstream tasks like 3D classification [S1, unofficial][S2].
- **Limitations:** Fixed resolution limits detail; not suitable for stylization without additional networks like LipRF [S3].
- **When to use:** When a fast, explicit voxel representation is needed for downstream perception tasks or when the final grid needs to be saved for reuse [G].
- **When not to use:** When high-resolution detail is required (use progressive growing variants) or when 3D stylization is the primary goal (use LipRF) [G].
## Background
The Plenoxels training implementation was introduced by [S1, unofficial]. It builds on the Plenoxels representation, which uses sparse voxels and lumispheres to render foregrounds and backgrounds [S2]. The method has been used in conjunction with perception tasks, such as 3D classification, where the sparse voxel features are directly fed into sparse convolutional networks [S2]. It also serves as a base for stylization methods like LipRF, which apply Lipschitz constraints to pre-trained radiance fields [S3].
## Sources
[S1] nissmar/Radiance-Fields, https://github.com/nissmar/Radiance-Fields, fetched 2026-10-27 (unofficial)
[S2] PeRFception: Perception using Radiance Fields, https://doi.org/10.48550/arxiv.2208.11537, fetched 2026-10-26
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
