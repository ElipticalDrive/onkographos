# Coarse-to-Fine SDF Sampling for Mesh Creation

Also called: Speedup Mesh Creation via Coarse-to-Fine SDF Sampling

## Overview
This method accelerates the generation of high-resolution Signed Distance Function (SDF) grids for mesh extraction by avoiding full-resolution neural network inference. It solves the computational bottleneck of evaluating a decoder network at every voxel in a dense $N \times N \times N$ grid. The method sets itself apart from sibling methods like [Grid-based Density Sampling with Blue Noise](2608-grid-based-density-sampling-with-blue-noise.md) by using a deterministic hierarchical upsampling strategy rather than stochastic density-based sampling, and from [Tetrahedral Grid Generation](3509-tetrahedral-grid-generation.md) by maintaining a regular Cartesian voxel structure suitable for standard marching cubes algorithms.

## How it works
The method proceeds in two main phases: a coarse inference phase to establish the global shape, and a fine refinement phase that fills in high-frequency details only where necessary.

### Inputs and Outputs
- **Inputs**:
  - $N$: Target resolution for the final SDF grid (integer, e.g., 1024).
  - `decoder`: A neural network function $f(\mathbf{x}, \mathbf{z}) \rightarrow \mathbb{R}$ that takes a 3D coordinate $\mathbf{x}$ and a latent vector $\mathbf{z}$ and returns the SDF value.
  - `latent_vec`: The latent code representing the shape.
  - `max_batch`: Maximum number of samples to process in a single neural network forward pass.
- **Outputs**:
  - `sdf_grid`: A 3D tensor of shape $(N, N, N)$ containing SDF values.
  - `mesh`: A PLY file containing the extracted mesh.

### Data Structures
1. **Sample Coordinates**: A 2D array of shape $(K, 3)$ containing $(x, y, z)$ coordinates for $K$ sample points.
2. **SDF Values**: A 1D array or tensor of shape $(K,)$ containing the inferred SDF values.
3. **Classification Masks**: Boolean arrays or indices for `pos_samples`, `neg_samples`, and `valid_samples`.

### Parameters
- `voxel_origin`: The center of the voxel grid. Typically $[-1, -1, -1]$ or $[0, 0, 0]$ depending on normalization. [S1, unofficial] uses $[-1, -1, -1]$.
- `N`: Target resolution. [S1, unofficial] uses 1024.
- `max_batch`: Batch size for neural network inference. Not given in the sources.

### Steps

1. **Initialize Coarse Grid Parameters**:
   - Set `voxel_origin` to $[-1, -1, -1]$. [S1, unofficial]
   - Calculate coarse resolution $N_{coarse} = N / 2$.
   - Calculate coarse voxel size $s_{coarse} = 2.0 / (N_{coarse} - 1)$.
   - Calculate half voxel size $s_{half} = 2.0 / (N/2 - 1)$. [S1, unofficial]

2. **Generate Coarse Samples**:
   - Generate sample coordinates for the coarse grid of size $N_{coarse}$.
   - Let `samples_half` be the array of shape $(N_{coarse}^3, 3)$.

3. **Infer Coarse SDF Values**:
   - Call `infer_samples` with `decoder`, `latent_vec`, `samples_half`, and `max_batch`.
   - Let `sdf_values_half` be the resulting SDF values of shape $(N_{coarse}^3,)$.

4. **Upsample to Full Resolution**:
   - Upsample `sdf_values_half` from resolution $N_{coarse}$ to $N$ using cubic interpolation.
   - Let `sdf_upsampled` be the resulting tensor of shape $(N, N, N)$.
   - Reshape `sdf_upsampled` to a 1D array of shape $(N^3,)$ for indexing.

5. **Classify Regions**:
   - Define a threshold $\epsilon$ for "valid" (near-zero) regions. The sources do not specify $\epsilon$ explicitly, but imply a small value relative to `voxel_size_half`. [S1, unofficial]
   - Iterate through all $N^3$ positions. For each position, check the value in `sdf_upsampled`.
   - Classify indices into:
     - `pos_samples`: where `sdf_upsampled` > $\epsilon$.
     - `neg_samples`: where `sdf_upsampled` < $-\epsilon$.
     - `valid_samples`: where $|sdf\_upsampled| \le \epsilon$.

6. **Generate Full Resolution Samples**:
   - Calculate full voxel size $s_{full} = 2.0 / (N - 1)$.
   - Generate sample coordinates for the full resolution grid of size $N$.
   - Let `samples_full` be the array of shape $(N^3, 3)$.

7. **Assign Pre-computed SDF Values**:
   - Initialize `samples_full` with a third column (SDF values) set to 0 or undefined.
   - For each index in `pos_samples`, set `samples_full[index, 3] = 0.1`. [S1, unofficial]
   - For each index in `neg_samples`, set `samples_full[index, 3] = -0.1`. [S1, unofficial]
   - Leave `samples_full[valid_samples, 3]` as undefined/zero to be computed by the neural network.

8. **Infer Fine SDF Values (Implicit in "Extract")**:
   - The sources describe extracting the final SDF values from the third column of the `samples` array. This implies that the `valid_samples` (near-zero regions) are re-evaluated using the `decoder` to get precise SDF values, while `pos_samples` and `neg_samples` retain the fixed boundary values (0.1 and -0.1) to ensure topological consistency and avoid over-shooting. [S1, unofficial]
   - *Note*: The source code snippet does not explicitly show the second neural network call for `valid_samples`, but the logic of "leave... to be computed" and the final extraction implies this step. [G]

9. **Extract Final Grid**:
   - Extract the third column of `samples_full` (the SDF values).
   - Reshape to $(N, N, N)$.

10. **Mesh Extraction**:
    - Convert the SDF grid to a PLY mesh using `convert_sdf_samples_to_ply` with the SDF tensor, `voxel_origin`, `voxel_size`, and output filename. [S1, unofficial]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coarse_to_fine_sdf_sampling(decoder, latent_vec, N, voxel_origin, max_batch):
    """
    Generates a high-resolution SDF grid using coarse-to-fine sampling.
    
    Args:
        decoder: Function f(x, z) -> sdf
        latent_vec: Latent code
        N: Target resolution
        voxel_origin: Center of the grid, e.g., [-1, -1, -1]
        max_batch: Batch size for inference
        
    Returns:
        sdf_grid: Tensor of shape (N, N, N)
    """
    # Step 1: Initialize Coarse Grid Parameters
    N_coarse = N // 2
    voxel_size_half = 2.0 / (N_coarse - 1)
    
    # Step 2: Generate Coarse Samples
    samples_half = get_samples(N_coarse, voxel_origin, voxel_size_half)
    
    # Step 3: Infer Coarse SDF Values
    sdf_values_half = infer_samples(decoder, latent_vec, samples_half, max_batch)
    
    # Step 4: Upsample to Full Resolution
    # Assuming upsample_cubic handles the interpolation from N_coarse to N
    sdf_upsampled = upsample_cubic(sdf_values_half, N_coarse, N)
    
    # Step 5: Classify Regions
    # Define a small epsilon for valid region. Not given in sources, [G] use 1e-3 or similar small value.
    epsilon = 1e-3 
    pos_samples = []
    neg_samples = []
    valid_samples = []
    
    # Iterate through upsampled grid to classify
    # Note: sdf_upsampled is (N, N, N). Flatten for indexing.
    sdf_flat = sdf_upsampled.flatten()
    
    for idx, val in enumerate(sdf_flat):
        if val > epsilon:
            pos_samples.append(idx)
        elif val < -epsilon:
            neg_samples.append(idx)
        else:
            valid_samples.append(idx)
            
    # Step 6: Generate Full Resolution Samples
    voxel_size_full = 2.0 / (N - 1)
    samples_full = get_samples(N, voxel_origin, voxel_size_full)
    
    # Initialize SDF column with zeros or NaNs
    # samples_full shape: (N^3, 3). Add 4th column for SDF.
    samples_full_sdf = np.zeros((N**3, 4))
    samples_full_sdf[:, :3] = samples_full
    
    # Step 7: Assign Pre-computed SDF Values
    for idx in pos_samples:
        samples_full_sdf[idx, 3] = 0.1
    for idx in neg_samples:
        samples_full_sdf[idx, 3] = -0.1
        
    # Step 8: Infer Fine SDF Values for Valid Samples
    # Only evaluate neural network for valid samples
    valid_coords = samples_full[valid_samples]
    sdf_valid = infer_samples(decoder, latent_vec, valid_coords, max_batch)
    
    for i, idx in enumerate(valid_samples):
        samples_full_sdf[idx, 3] = sdf_valid[i]
        
    # Step 9: Extract Final Grid
    sdf_grid = samples_full_sdf[:, 3].reshape(N, N, N)
    
    return sdf_grid
```

## Subtopics

### Adaptive Fine Sphoxel Sampling
This variant is used in omnidirectional scene reconstruction with binoctrees. Instead of a regular grid, it uses a hierarchical binoctree structure. It initializes the fine volume $V_{fine}$ with the coarse volume $V_{coarse}$. During optimization, it periodically fetches all leaf sphoxels in $V_{coarse}$, infers the SDF $d$, and marks a sphoxel as being in $V_{fine}$ if $\|d\|$ is smaller than the sphoxel's radius. All marked sphoxels are then subdivided to allow surface optimization at finer resolutions. The subdivision schedule occurs every 10k iterations until the leaf node size reaches a threshold angular size of 0.001–0.0001. [S2]

## Operating characteristics
- **Time Complexity**: Reduces neural network inference calls from $O(N^3)$ to $O(N^3/8 + N_{valid})$, where $N_{valid}$ is the number of samples near the zero-crossing surface. This provides a significant speedup for high-resolution grids where the surface occupies a small fraction of the volume.
- **Memory Complexity**: Requires storing the coarse SDF grid and the full-resolution coordinate grid. The SDF values for the full grid are stored, but inference is sparse.
- **Strengths**: Efficiently generates high-resolution meshes without excessive computational cost. Maintains topological consistency by fixing values far from the surface.
- **Limitations**: Relies on the accuracy of the coarse grid and the upsampling process. If the coarse grid misses fine details, they may not be recovered if they fall outside the "valid" region. The choice of $\epsilon$ is critical and not standardized in the sources.
- **When to use**: When generating high-resolution meshes from implicit neural representations where the surface is smooth and well-approximated by a lower-resolution grid.
- **When not to use**: For scenes with extremely high-frequency details that are not captured by the coarse grid, or when the surface topology is complex and may change significantly between coarse and fine scales.

## Background
The method originates from the DIST-Renderer project, an unofficial implementation for color training pipelines. It is designed to speed up the mesh creation process for 3D shapes represented by neural implicit functions. The approach leverages the observation that SDF values far from the surface do not need precise evaluation, allowing for a coarse-to-fine sampling strategy. [S1, unofficial]

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
