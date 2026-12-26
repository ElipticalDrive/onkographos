# Coarse-to-Fine SDF Sampling for Mesh Creation

Also called: Speedup Mesh Creation via Coarse-to-Fine SDF Sampling

## Overview
This method accelerates high-resolution Signed Distance Function (SDF) grid generation for mesh extraction by evaluating a neural decoder at half resolution and refining only near-surface regions. [S1, unofficial]

## How it works
### Inputs and Outputs
- **Inputs**: `N` (target resolution), `decoder` (neural network function), `latent_vec` (shape code), `max_batch` (inference batch size). [S1, unofficial]
- **Outputs**: `sdf_grid` (tensor of shape `(N, N, N)`), `mesh_path` (PLY file). [S1, unofficial]

### Data Structures
- `samples`: Array of shape `(K, 3)` containing `(x, y, z)` coordinates. [S1, unofficial]
- `sdf_values`: Array of shape `(K,)` containing inferred SDF values. [S1, unofficial]
- `indices`: Integer arrays for `pos_samples`, `neg_samples`, and `valid_samples`. [S1, unofficial]

### Parameters
- `voxel_origin`: Grid center, set to `[-1, -1, -1]`. [S1, unofficial]
- `N`: Target resolution, e.g., 1024. [S1, unofficial]
- `max_batch`: Batch size for neural network inference. Not given in the sources.

### Steps
1. Initialize grid parameters: set `voxel_origin` to `[-1, -1, -1]`, calculate `voxel_size` as `2.0 / (N - 1)`, and calculate `voxel_size_half` as `2.0 / (N/2 - 1)`. [S1, unofficial]
2. Generate sample coordinates for half resolution: call `generate_grid` with `N/2`, `voxel_origin`, and `voxel_size_half` to obtain `samples_half`. [S1, unofficial]
3. Infer SDF values for the half-resolution grid: call `batch_infer` with the `decoder`, `latent_vec`, `samples_half`, and `max_batch` to obtain `sdf_half`. [S1, unofficial]
4. Upsample the half-resolution SDF values to full resolution `N` using cubic upsampling: call `upsample_trilinear(sdf_half, int(N/2), N)` to obtain `sdf_upsampled`. [S1, unofficial]
5. Classify upsampled samples into positive, negative, and valid (near-zero) regions using `classify_sdf` with the upsampled values and `voxel_size_half`. [S1, unofficial]
6. Generate sample coordinates for full resolution `N`: call `generate_grid` with `N`, `voxel_origin`, and `voxel_size` to obtain `samples_full`. [S1, unofficial]
7. Assign pre-computed SDF values to the full-resolution sample grid based on classification: set `samples_full[pos_samples, 3]` to `0.1`, `samples_full[neg_samples, 3]` to `-0.1`, and leave `samples_full[valid_samples, 3]` to be computed. [S1, unofficial]
8. Infer fine SDF values: evaluate the `decoder` only on `samples_full[valid_samples]` to fill the third column. [S1, unofficial]
9. Extract the final SDF values from the third column of the `samples_full` array and reshape to `(N, N, N)`. [S1, unofficial]
10. Convert the SDF grid to a PLY mesh using `convert_to_ply` with the SDF tensor, `voxel_origin`, `voxel_size`, and output filename. [S1, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import zoom

def generate_grid(res, origin, spacing):
    """Generates a 3D grid of coordinates."""
    coords = np.zeros((res, res, res, 3))
    for d in range(3):
        coords[..., d] = origin[d] + np.arange(res) * spacing
    return coords.reshape(-1, 3)

def batch_infer(decoder, latent, coords, max_batch):
    """Evaluates decoder in batches."""
    values = []
    for i in range(0, len(coords), max_batch):
        batch = coords[i:i+max_batch]
        values.append(decoder(batch, latent))
    return np.concatenate(values, axis=0)

def upsample_trilinear(values, old_res, new_res):
    """Reshapes to 3D grid and upsamples using trilinear interpolation [G]."""
    grid = values.reshape(old_res, old_res, old_res)
    factor = new_res / old_res
    return zoom(grid, factor, order=1).reshape(-1)

def classify_sdf(sdf_flat, threshold):
    """Classifies into positive, negative, and valid (near-zero) regions."""
    pos = np.where(sdf_flat > threshold)[0]
    neg = np.where(sdf_flat < -threshold)[0]
    valid = np.where(np.abs(sdf_flat) <= threshold)[0]
    return pos, neg, valid

def coarse_to_fine_sdf_sampling(decoder, latent_vec, N, voxel_origin, max_batch, output_path):
    # Step 1: Initialize parameters
    voxel_size = 2.0 / (N - 1)
    voxel_size_half = 2.0 / (N / 2 - 1)

    # Step 2: Generate half-resolution samples
    samples_half = generate_grid(N // 2, voxel_origin, voxel_size_half)

    # Step 3: Infer half-resolution SDF
    sdf_half = batch_infer(decoder, latent_vec, samples_half, max_batch)

    # Step 4: Upsample to full resolution
    sdf_upsampled = upsample_trilinear(sdf_half, N // 2, N)

    # Step 5: Classify regions
    threshold = voxel_size_half
    pos_idx, neg_idx, valid_idx = classify_sdf(sdf_upsampled, threshold)

    # Step 6: Generate full-resolution samples
    samples_full = generate_grid(N, voxel_origin, voxel_size)

    # Step 7: Assign pre-computed values
    samples_full_sdf = np.zeros((N**3, 4))
    samples_full_sdf[:, :3] = samples_full
    samples_full_sdf[pos_idx, 3] = 0.1
    samples_full_sdf[neg_idx, 3] = -0.1

    # Step 8: Infer fine SDF for valid samples
    valid_coords = samples_full[valid_idx]
    sdf_valid = batch_infer(decoder, latent_vec, valid_coords, max_batch)
    samples_full_sdf[valid_idx, 3] = sdf_valid

    # Step 9: Extract final grid
    sdf_grid = samples_full_sdf[:, 3].reshape(N, N, N)

    # Step 10: Convert to PLY (standard marching cubes implementation) [G]
    # convert_to_ply(sdf_grid, voxel_origin, voxel_size, output_path)
    return sdf_grid
```

## Subtopics

### Adaptive Fine Sphoxel Sampling
This variant is used in omnidirectional scene reconstruction with binoctrees. [S2] It initializes the fine volume $V_{fine}$ with the coarse volume $V_{coarse}$. [S2] During optimization, it periodically fetches all leaf sphoxels in $V_{coarse}$, infers the SDF $d$, and marks a sphoxel as being in $V_{fine}$ if $\|d\|$ is smaller than the sphoxel's radius. [S2] All marked sphoxels are then subdivided to allow surface optimization at finer resolutions. [S2] The subdivision schedule occurs every 10k iterations until the leaf node size reaches a threshold angular size of 0.001–0.0001. [S2]

## Operating characteristics
- **Time Complexity**: Reduces neural network inference calls from $O(N^3)$ to $O((N/2)^3 + N_{valid})$, where $N_{valid}$ is the number of samples near the zero-crossing surface. [S1, unofficial]
- **Memory Complexity**: Requires storing the coarse SDF grid, the upsampled full-resolution grid, and the full-resolution coordinate/SDF arrays. [S1, unofficial]
- **Strengths**: Avoids full-resolution neural network evaluation while preserving topological consistency near the surface. [S1, unofficial]
- **Limitations**: Upsampling artifacts may miss high-frequency details; the threshold selection directly controls the valid region size and inference cost. [G]
- **When to use**: High-resolution mesh extraction from implicit neural representations where the surface is smooth and well-approximated by a lower-resolution grid. [S1, unofficial]
- **When not to use**: Scenes with extremely high-frequency details that fall outside the coarse approximation or require exact per-voxel evaluation. [G]

## Background
The method originates from the DIST-Renderer project, an unofficial implementation for color training pipelines. [S1, unofficial] It is designed to speed up the mesh creation process for 3D shapes represented by neural implicit functions. [S1, unofficial]

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
