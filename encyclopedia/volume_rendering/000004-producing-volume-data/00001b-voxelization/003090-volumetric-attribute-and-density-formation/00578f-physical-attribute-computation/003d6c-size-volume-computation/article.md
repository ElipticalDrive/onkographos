# Size Volume Computation

Also called: Correa and Ma Size Volume, Size Attribute, Tamanho

## Overview
Size Volume Computation is a method for generating a tertiary volumetric attribute that represents the local scale or "size" of features within a dataset, primarily for use in transfer function design during Direct Volume Rendering (DVR) [S2, unofficial]. It addresses the difficulty of defining mathematical descriptors for size variations, which is visually intuitive but mathematically complex [S1, unofficial]. Unlike simple intensity-based attributes, it categorizes objects by their spatial extent using multiscale analysis [S1, unofficial].

## How it works
The method, proposed by Correa and Ma, computes a size volume $S$ from an input scalar volume $V$ through three main steps: scale-space computation, scale detection, and back projection [S2, unofficial].

### Inputs and Outputs
- **Input**: A scalar volume $V$ defined on a 3D grid. Optionally, an intensity range $[I_{min}, I_{max}]$ can be specified to restrict computation to specific features [S2, unofficial].
- **Output**: A size volume $S$ of the same dimensions as $V$, where each voxel contains the detected size of the largest feature at that location [S2, unofficial].

### Data Structures
- **Input Volume $V$**: 3D array of floats, dimensions $(N_x, N_y, N_z)$ [G].
- **Scale Space $L$**: 4D array of floats, dimensions $(N_x, N_y, N_z, T)$, where $T$ is the number of scales [G].
- **Blob Map $B$**: List of tuples $(x, y, z, t)$ representing detected blobs, where $(x,y,z)$ are voxel coordinates and $t$ is the scale index [S2, unofficial].
- **Output Volume $S$**: 3D array of floats, initialized to zero or a minimum size value [G].

### Steps

1. **Scale-Space Computation**:
   Construct a scale space $L(x, y, z, t)$ from the input volume $V$ using anisotropic diffusion to create a scale space with better localization [S2, unofficial]. If an intensity range is specified, apply the diffusion only to voxels within that range [S2, unofficial]. The scale parameter $t$ typically corresponds to a diffusion time or variance [G].

2. **Scale Detection**:
   Detect blobs as local maxima both in the spatial and scale domains using the classical normalized Laplacian kernel [S2, unofficial]. Compute the normalized Laplacian $\nabla^2_{norm} L = \frac{\nabla^2 L}{L}$, where $\nabla^2 L$ is the standard 3D discrete Laplacian [G]. Identify spatial and scale local maxima where the normalized Laplacian is positive [G]. Store these maxima as a list of blob tuples $(x, y, z, t)$ [S2, unofficial].

3. **Back Projection**:
   Assign size values to all voxels in the volume based on the detected blobs using Shepard's interpolation with Wendland polynomials [S2, unofficial]. The size value associated with a blob is derived from its scale parameter $t$ (e.g., proportional to $t$ or $\sqrt{t}$ depending on the diffusion definition) [G]. If a voxel is influenced by multiple blobs, keep only the largest size value [S2, unofficial]. This causes smaller features to be masked out by larger ones [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_size_volume(input_volume, num_scales, intensity_range=None):
    Nx, Ny, Nz = len(input_volume), len(input_volume[0]), len(input_volume[0][0])
    scale_space = [[[ [0.0] * num_scales for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]

    # Step 1: Scale-space computation using anisotropic diffusion [G]
    for t in range(num_scales):
        current = [[[input_volume[i][j][k] for k in range(Nz)] for j in range(Ny)] for i in range(Nx)]
        if intensity_range is not None:
            mask = [[[input_volume[i][j][k] >= intensity_range[0] and input_volume[i][j][k] <= intensity_range[1] for k in range(Nz)] for j in range(Ny)] for i in range(Nx)]
        else:
            mask = [[[True]*Nz for _ in range(Ny)] for _ in range(Nx)]
        # Anisotropic diffusion update step [G]
        # Standard PDE solver iterates to smooth while preserving edges
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    if mask[i][j][k]:
                        # Placeholder for standard anisotropic diffusion iteration [G]
                        pass
        scale_space = [[[current[i][j][k] for k in range(Nz)] for j in range(Ny)] for i in range(Nx)]

    # Step 2: Scale detection using normalized Laplacian kernel [S2, unofficial]
    blob_tuples = []
    for t in range(num_scales):
        for i in range(Nx):
            for j in range(Ny):
                for k in range(Nz):
                    val = scale_space[i][j][k][t]
                    if val == 0: continue
                    # 3D discrete Laplacian [G]
                    laplacian = 0.0
                    for di, dj, dk in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        ni, nj, nk = i+di, j+dj, k+dk
                        if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                            laplacian += scale_space[ni][nj][nk][t]
                    laplacian -= 6.0 * val
                    normalized_laplacian = laplacian / val if val != 0 else 0.0

                    # Check local maxima in spatial and scale domains [S2, unofficial]
                    is_max = True
                    for di, dj, dk in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        ni, nj, nk = i+di, j+dj, k+dk
                        if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                            if scale_space[ni][nj][nk][t] > val:
                                is_max = False; break
                    if t > 0 and scale_space[i][j][k][t-1] > val: is_max = False
                    if t < num_scales-1 and scale_space[i][j][k][t+1] > val: is_max = False

                    if is_max and normalized_laplacian > 0:
                        blob_tuples.append((i, j, k, t))

    # Step 3: Back projection utilizing Shepard's interpolation with Wendland polynomials [S2, unofficial]
    size_volume = [[[0.0] * Nz for _ in range(Ny)] for _ in range(Nx)]
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                max_size = 0.0
                for (bx, by, bz, bt) in blob_tuples:
                    dist = math.sqrt((i-bx)**2 + (j-by)**2 + (k-bz)**2)
                    size_val = bt # Size derived from scale parameter [G]
                    # Wendland C2 polynomial weight [G]
                    weight = (1.0 - dist)**4 * (1.0 + 4.0 * dist) if dist <= 1.0 else 0.0
                    if weight > 0 and size_val > max_size:
                        max_size = size_val
                size_volume[i][j][k] = max_size # Keep only largest size value [S2, unofficial]
    return size_volume
```

### Parameters
- **Number of scales ($T$)**: Not given in the sources [G].
- **Intensity range**: Optional. If provided, limits the scale space computation to voxels within this range [S2, unofficial].

### Edge Cases and Pitfalls
- **Masking of smaller features**: A single voxel can be part of features with multiple sizes. The method keeps only the largest size value, which causes smaller features to be masked out by larger ones [S2, unofficial]. This is observed in brain MRI examples [S2, unofficial].
- **Mitigation**: To avoid masking, the user can specify an intensity range to compute the scale space specifically for that range [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [G]. Depends on the number of scales, volume resolution, and the efficiency of the anisotropic diffusion and local maxima detection [G].
- **Memory Complexity**: $O(N_x N_y N_z T)$ for the scale space, plus $O(B)$ for the blob map, where $B$ is the number of detected blobs [G].
- **Strengths**: Provides a meaningful attribute for categorizing objects by size, which is useful for transfer function design [S1, unofficial]. Anisotropic diffusion improves localization [S2, unofficial].
- **Limitations**: Smaller features can be masked out by larger ones [S2, unofficial].

## Background
The method was proposed by Correa and Ma in 2008 [S1, S2, unofficial]. It was adapted from computer vision concepts for use in Direct Volume Rendering (DVR) [S1, unofficial]. The difficulty of defining mathematical descriptors for size variations is a known challenge in this context [S1, unofficial]. The technique analyzes multiscale fields and pyramid schemes to categorize objects [S1, unofficial]. It has been used in applications such as vascular dataset exploration and brain MRI analysis [S1, S2, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
