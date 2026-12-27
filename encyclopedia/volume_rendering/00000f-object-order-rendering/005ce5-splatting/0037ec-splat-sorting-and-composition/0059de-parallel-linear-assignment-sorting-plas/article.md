# Parallel Linear Assignment Sorting (PLAS)
Also called: FLAS, Fast Linear Assignment Sorting, PLAS sorting, Self-Organizing Gaussian Grids sorting

## Overview
Parallel Linear Assignment Sorting (PLAS) is a highly parallel 2D sorting algorithm designed to organize millions of high-dimensional Gaussian splat attributes into a 2D grid layout [S1]. It solves the problem of inefficient traditional grid-sorting algorithms (like SOM or LAS) when applied to large-scale 3D Gaussian Splatting (3DGS) data, enabling continuous sorting during training without inflating duration [S1]. PLAS increases spatial correlation within 2D attribute grids, which facilitates efficient compression, while maintaining the visual quality required for rendering [S1, S2].

## How it works
PLAS maps unstructured 3D Gaussians to a 2D grid such that local spatial relationships are preserved, leveraging the rendering invariance to sequential ordering [S1, S2]. The algorithm finds a single permutation that satisfies all attribute channels simultaneously, as each grid position corresponds to a specific Gaussian splat object [S1].

### Inputs and Outputs
*   **Input:** A set of $N$ Gaussian splats, each defined by a vector of attributes $\mathbf{a}_i$. Typical attributes include 3D position, scale, rotation, opacity, and Spherical Harmonics (SH) coefficients [S2].
*   **Output:** A 2D grid of shape $n_{sidelen} \times n_{sidelen}$ containing the sorted attributes, aligned such that all attributes of a given Gaussian occupy the same grid coordinate across different maps [S2].

### Data Structures
1.  **Gaussian Attributes:** Each splat $i$ has a parameter vector. For 3DGS, this typically includes 59 attributes: 3 for position, 3 for scale, 4 for rotation (quaternion), 1 for opacity, 3 for SH-DC, and 45 for SH-AC [S2].
2.  **Key Vector:** A 6-dimensional vector $\mathbf{k}_i$ is constructed for sorting, composed of the 3D position and the 3 SH-DC coefficients [S2]. This assumes Gaussians with similar positions and colors share similar values in other attributes [S2].
3.  **Grid:** A 2D grid of size $n_{sidelen} \times n_{sidelen}$, where $n_{sidelen} = \lfloor \sqrt{n_{gs}} \rfloor$ [S3, unofficial]. The grid stores indices mapping to the original splats.
4.  **Target Grid:** A smoothed version of the current grid state, used as the reference for assignment [S1].

### Parameters
*   **Initial Radius ($\phi$):** $\phi = w^2 - 1$, where $w$ is the total grid width ($n_{sidelen}$) [S1].
*   **Block Size ($\beta$):** $\beta = \phi + 1$ [S1].
*   **Minimum Block Size:** 16. Blocks smaller than 16 inhibit efficient parallelization [S1].
*   **Improvement Threshold:** 0.01% relative improvement in mean L2 distance triggers a new random block shift; if no improvement after shifting, $\phi$ is reduced [S1].
*   **Radius Decay Factor:** $\phi_{new} = 0.95 \phi_{old}$ [S1].
*   **Convergence:** The process stops when $\phi < 1$ and sorting has converged [S1].
*   **Attribute Normalization:** All Gaussian attributes (coordinates, scale, etc.) are normalized independently to $[0, 1]$ and scaled with individual weights before distance calculation. Activated values (e.g., exponentially activated scale) are used, matching renderer expectations [S1].

### Steps
1.  **Initialization:**
    *   Calculate $n_{gs}$, the number of splats [S3, unofficial].
    *   Determine grid side length $n_{sidelen} = \lfloor \sqrt{n_{gs}} \rfloor$ [S3, unofficial].
    *   If $n_{sidelen}^2 < n_{gs}$, prune splats with the lowest opacity values until the count matches $n_{sidelen}^2$ [S1][S3, unofficial].
    *   Map Gaussians to random positions in the $n_{sidelen} \times n_{sidelen}$ grid to avoid local minima [S1].
    *   Construct the key vector $\mathbf{k}_i$ for each Gaussian using position and SH-DC coefficients [S2].

2.  **Main Loop (until $\phi < 1$ and converged):**
    *   **Low-Pass Filtering:** Apply a Gaussian blur with radius $\phi$ to the current grid of key vectors to construct an idealized target grid $\mathbf{T}$ [S1].
    *   **Block Shifting:** Shift all blocks by a random $\Delta x$ and $\Delta y$ to ensure sorting across block borders and cover all grid borders [S1].
    *   **Parallel Block Processing:**
        *   Divide the grid into non-overlapping blocks of size $\beta \times \beta$ [S1].
        *   For each block, split its elements into randomly assigned, non-overlapping groups of 4 [S1].
        *   For each group of 4 elements, evaluate all 24 possible permutations [S1].
        *   Calculate the total L2 distance between the permuted elements and their corresponding positions in the target grid $\mathbf{T}$, using the normalized and weighted attribute distances [S1].
        *   Select the permutation that yields the lowest total distance and swap the elements in the grid accordingly [S1].
    *   **Convergence Check:**
        *   Measure the mean L2 distance between the sorted grid and the target grid $\mathbf{T}$ [S1].
        *   If the improvement compared to the previous iteration is less than 0.01%, shift blocks by a new random $\Delta x, \Delta y$ and repeat the block processing [S1].
        *   If the distance does not improve after shifting, reduce the radius: $\phi = 0.95 \phi$ [S1].
        *   If $\phi < 1$, terminate [S1].

3.  **Finalization:**
    *   Apply the final permutation uniformly to all 59 attribute grids to maintain alignment [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import itertools

def gaussian_blur_2d(data, radius):
    """Applies a 2D Gaussian blur to a (H, W, D) array using separable convolution [G]."""
    kernel_size = 2 * radius + 1
    x = np.arange(kernel_size)
    kernel = np.exp(-((x - radius)**2) / (2 * radius**2))
    kernel = kernel / kernel.sum()
    blurred = np.zeros_like(data)
    for d in range(data.shape[2]):
        col = np.convolve(data[:, :, d].flatten(), kernel, mode='same').reshape(data.shape[:2])
        blurred[:, :, d] = np.convolve(col.flatten(), kernel, mode='same').reshape(data.shape[:2])
    return blurred

def plas_sort(splats):
    """
    Sorts Gaussian splats into a 2D grid using PLAS.
    Args:
        splats: List of dicts/objects with 'means' (3D), 'sh_dc' (3D), 'opacity' (float), and other attrs.
    Returns:
        sorted_grids: Dict mapping attr names to (n_sidelen, n_sidelen, D) arrays.
        permutation: Array of indices mapping original splat order to grid positions.
    """
    n_gs = len(splats)
    n_sidelen = int(np.sqrt(n_gs))
    target_count = n_sidelen * n_sidelen
    
    # Prune lowest opacity splats if N is not a perfect square [S1][S3, unofficial]
    if n_gs > target_count:
        opacities = np.array([s['opacity'] for s in splats])
        prune_idx = np.argsort(opacities)[:n_gs - target_count]
        mask = np.ones(n_gs, dtype=bool)
        mask[prune_idx] = False
        splats = [s for i, s in enumerate(splats) if mask[i]]
        n_gs = target_count

    # Construct key vectors: [x, y, z, sh_dc_0, sh_dc_1, sh_dc_2] [S2]
    keys = np.array([[s['means'][0], s['means'][1], s['means'][2],
                      s['sh_dc'][0], s['sh_dc'][1], s['sh_dc'][2]] for s in splats])
    
    # Normalize keys independently to [0, 1] per dimension [S1]
    keys_min = keys.min(axis=0)
    keys_max = keys.max(axis=0)
    keys_range = keys_max - keys_min
    keys_range[keys_range == 0] = 1.0
    keys_norm = (keys - keys_min) / keys_range
    
    # Initialize grid with random permutation to avoid local minima [S1]
    grid_indices = np.random.permutation(n_gs)
    grid_shape = (n_sidelen, n_sidelen)
    
    # Initial radius and convergence tracking [S1]
    phi = n_sidelen**2 - 1
    prev_dist = float('inf')

    while phi >= 1:
        # Retrieve normalized keys for the current grid layout [G]
        keys_flat = keys_norm[grid_indices]
        
        # Low-pass filtering to construct idealized target grid [S1]
        keys_2d = keys_flat.reshape(grid_shape, -1)
        target_2d = gaussian_blur_2d(keys_2d, radius=int(phi))
        target_flat = target_2d.reshape(-1, target_2d.shape[-1])
        
        # Shift all blocks by random Δx, Δy to cover grid borders [S1]
        delta_x = np.random.randint(0, n_sidelen)
        delta_y = np.random.randint(0, n_sidelen)
        shifted_grid = np.roll(grid_indices.reshape(grid_shape), shift=(delta_y, delta_x), axis=(0, 1))
        shifted_flat = shifted_grid.reshape(-1)
        
        # Determine block size, enforcing minimum of 16 [S1]
        beta = phi + 1
        if beta < 16:
            beta = 16
            
        new_indices = np.zeros_like(grid_indices)
        
        # Process blocks in parallel (simulated sequentially here) [S1]
        for y in range(0, n_sidelen, beta):
            for x in range(0, n_sidelen, beta):
                y_end = min(y + beta, n_sidelen)
                x_end = min(x + beta, n_sidelen)
                block_flat = shifted_flat[y:y_end, x:x_end].reshape(-1)
                
                # Pad to multiple of 4 for grouping
                pad_len = (4 - len(block_flat) % 4) % 4
                if pad_len > 0:
                    block_flat = np.pad(block_flat, (0, pad_len), constant_values=-1)
                groups = block_flat.reshape(-1, 4)
                
                for group in groups:
                    if -1 in group:
                        continue
                    # Map flat indices back to 2D coordinates within the block
                    coords = [divmod(idx, n_sidelen) for idx in group]
                    
                    best_perm = None
                    best_dist = float('inf')
                    
                    # Evaluate all 24 permutations for the group of 4 [S1]
                    for p in itertools.permutations(group):
                        dist = sum(np.linalg.norm(keys_norm[p_i] - target_flat[c_i]) for p_i, c_i in zip(p, coords))
                        if dist < best_dist:
                            best_dist = dist
                            best_perm = p
                    
                    # Apply best permutation to the new grid
                    for i, val in enumerate(best_perm):
                        new_indices[coords[i][0] * n_sidelen + coords[i][1]] = val
                        
        grid_indices = new_indices
        
        # Measure mean L2 distance between sorted grid and target grid [S1]
        current_dist = np.mean(np.linalg.norm(keys_norm[grid_indices] - target_flat, axis=1))
        
        # Convergence logic: shift if improvement < 0.01%, else decay radius [S1]
        if prev_dist - current_dist < 0.0001 * prev_dist:
            continue
        else:
            prev_dist = current_dist
            phi = 0.95 * phi

    # Finalization: apply permutation uniformly to all attribute grids [S2]
    sorted_grids = {}
    for attr_name in splats[0].keys():
        if attr_name in ['means', 'sh_dc']:
            continue
        attr_values = np.array([s[attr_name] for s in splats])
        sorted_grids[attr_name] = attr_values[grid_indices].reshape(grid_shape, -1)
        
    return sorted_grids, grid_indices
```

### Edge Cases and Pitfalls
*   **Attribute Alignment:** Attribute channels cannot be sorted individually because each grid position belongs to the same Gaussian splat object. A single permutation must satisfy all attributes to avoid additional storage for alignment [S1].
*   **Block Size:** Blocks smaller than 16 inhibit efficient parallelization on the GPU [S1].
*   **Non-Perfect Squares:** If the number of Gaussians is not a perfect square, the grid size must be adjusted by pruning low-opacity splats [S1].
*   **Precision:** Distance calculations should use normalized and weighted attributes to ensure fair comparison across different attribute types (e.g., position vs. scale) [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm runs in seconds for millions of Gaussians on a GPU [S1]. The complexity is dominated by the block-wise linear assignment, which is $O(N \cdot \beta^2 \cdot 24)$ per iteration, where $N$ is the number of splats and $\beta$ is the block size [S1]. The number of iterations depends on the radius decay [S1].
*   **Memory Complexity:** Requires storage for the 2D grid of attributes and the target grid [S1].
*   **Performance:** PLAS significantly reduces storage size by a factor of 17x to 42x while maintaining high visual quality [S1]. It enables continuous sorting during training without inflating training duration [S1].
*   **Strengths:** Highly parallel, efficient for large-scale data, improves compression efficiency [S1, S2].
*   **Limitations:** Requires pruning if $N$ is not a perfect square. The sorting is an approximation and may not achieve the global optimum [S1].

## Background
PLAS was introduced by Morgenstern et al. in the paper "Compact 3D Scene Representation via Self-Organizing Gaussian Grids" [S1]. It is an adaptation of Linear Assignment Sorting (LAS) and Fast Linear Assignment Sorting (FLAS) [S1, S2]. LAS outperforms other sorting methods for non-parallel computations by swapping vectors simultaneously using a continuously filtered map [S1]. PLAS extends these methods to handle millions of items in parallel, addressing the inefficiency of traditional grid-sorting algorithms like SOM and Self-Sorting Map for large data volumes [S1]. It is used in 3D Gaussian Splatting compression to structure high-dimensional features in a smooth 2D grid [S1].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
[S2] Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC., https://doi.org/10.3390/s26134125, fetched 2026-10-27
[S3] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
