# Depth-aware Gaussian Rasterization

Also called: Gaussian Splatting Depth Rendering

## Overview
Depth-aware Gaussian Rasterization is a CUDA kernel that renders a depth image from 3D Gaussians by iterating through splats in a tile, computing alpha accumulation, and recording the depth of the first Gaussian that causes the accumulated alpha to exceed a threshold [S2, unofficial]. It also supports computing a continuous depth value via alpha-weighted accumulation of the camera-space Z-depth for each pixel [S2, unofficial].

## How it works
The method operates on a tile-based rasterization grid, processing chunks of Gaussians to manage shared memory constraints [S2, unofficial]. It computes the 2D projection of each Gaussian using conic parameters and accumulates depth contributions based on opacity and transmittance [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   `xyz_camera_frame`: Tensor of shape $(N, 3)$, containing the 3D Gaussian centers in camera coordinates [S2, unofficial].
*   `uvs`: Tensor of shape $(N, 2)$, containing the 2D mean positions used in the kernel [S2, unofficial].
*   `opacity`: Tensor of shape $(N, 1)$, containing the opacity $\alpha_i$ of each Gaussian [S2, unofficial].
*   `conic`: Tensor of shape $(N, 3)$, containing the inverse 2D covariance matrix parameters $(a, b, c)$ for each Gaussian [S2, unofficial].
*   `splat_start_end_idx_by_tile_idx`: Integer array of size $T+1$ (where $T$ is the number of tiles), defining the start and end indices of Gaussians assigned to each tile [S2, unofficial].
*   `gaussian_idx_by_splat_idx`: Integer array mapping splat indices to original Gaussian indices [S2, unofficial].
*   `image_width`, `image_height`: Integer dimensions of the output image [S2, unofficial].
*   `alpha_threshold`: Float threshold for early termination in discrete depth sampling [S2, unofficial].
*   `CHUNK_SIZE`: Template parameter defining the number of Gaussians loaded into shared memory per chunk [S2, unofficial].

**Outputs:**
*   `depth_image`: Tensor of shape $(H, W)$, containing the computed depth for each pixel [S2, unofficial].

### Data Structures
*   **Shared Memory (per tile block):**
    *   `_gaussian_idx_by_splat_idx`: Array of size `CHUNK_SIZE` [S2, unofficial].
    *   `_uvs`: Array of size `CHUNK_SIZE * 2` [S2, unofficial].
    *   `_opacity`: Array of size `CHUNK_SIZE` [S2, unofficial].
    *   `_conic`: Array of size `CHUNK_SIZE * 3` [S2, unofficial].

### Algorithm Steps
1.  **Kernel Launch Configuration:** Block size is $(16, 16, 1)$ and grid size is $(\lceil \text{image\_width}/16 \rceil, \lceil \text{image\_height}/16 \rceil, 1)$ [S2, unofficial].
2.  **Thread and Tile Indexing:** Calculate thread indices: $u\_splat = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$, $v\_splat = \text{blockIdx.y} \times \text{blockDim.y} + \text{threadIdx.y}$, $\text{tile\_idx} = \text{blockIdx.x} + \text{blockIdx.y} \times \text{gridDim.x}$ [S2, unofficial].
3.  **Pixel Validation:** Determine valid pixel range: $\text{valid\_pixel} = (u\_splat < \text{image\_width} \land v\_splat < \text{image\_height})$ [S2, unofficial].
4.  **Splat Range Retrieval:** Get splat range for the tile: $\text{splat\_idx\_start} = \text{splat\_start\_end\_idx\_by\_tile\_idx}[\text{tile\_idx}]$, $\text{splat\_idx\_end} = \text{splat\_start\_end\_idx\_by\_tile\_idx}[\text{tile\_idx} + 1]$, $\text{num\_splats\_this\_tile} = \text{splat\_idx\_end} - \text{splat\_idx\_start}$ [S2, unofficial].
5.  **Chunk Calculation:** Calculate number of chunks: $\text{num\_chunks} = (\text{num\_splats\_this\_tile} + \text{CHUNK\_SIZE} - 1) / \text{CHUNK\_SIZE}$ [S2, unofficial].
6.  **Chunk Loop:** Iterate $\text{chunk\_idx}$ from $0$ to $\text{num\_chunks} - 1$, synchronizing threads with $\_\_syncthreads()$ [S2, unofficial].
7.  **Shared Memory Load:** For each thread, load data into shared memory if $\text{tile\_splat\_idx} < \text{num\_splats\_this\_tile}$: compute $\text{global\_splat\_idx} = \text{splat\_idx\_start} + \text{tile\_splat\_idx}$, load $\text{gaussian\_idx}$, $\_uvs$, $\_opacity$, $\_conic$ into shared arrays [S2, unofficial]. Synchronize after loading: $\_\_syncthreads()$ [S2, unofficial].
8.  **Splat Processing:** If $\text{valid\_pixel}$ and depth not yet found, loop $i$ from $0$ to $\text{chunk\_end} - \text{chunk\_start} - 1$ [S2, unofficial].
9.  **Projection & Regularization:** Extract mean UVs: $u\_mean = \_uvs[i \times 2 + 0]$, $v\_mean = \_uvs[i \times 2 + 1]$ [S2, unofficial]. Compute difference: $u\_diff = u\_splat - u\_mean$, $v\_diff = v\_splat - v\_mean$ [S2, unofficial]. Construct 2D covariance elements from conic parameters, adding $0.25$ to diagonal elements $a$ and $c$: $a = \_conic[i \times 3 + 0] + 0.25$, $b = \_conic[i \times 3 + 1] \times 0.5$, $c = \_conic[i \times 3 + 2] + 0.25$ [S2, unofficial]. Compute determinant: $\text{det} = a \times c - b \times b$ [S2, unofficial]. Compute squared Mahalanobis distance: $mh\_sq = (c \cdot u\_diff^2 - 2b \cdot u\_diff \cdot v\_diff + a \cdot v\_diff^2) / \text{det}$ [S2, unofficial].
10. **Accumulation & Termination:** Compute weight contribution: $\text{weight} = \alpha_i \cdot (1.0 - \alpha_{accum})$ and update accumulator: $\alpha_{accum} \leftarrow \alpha_{accum} + \text{weight}$ [S2, unofficial]. If $\alpha_{accum} > \alpha_{threshold}$, retrieve 3D position from $\text{xyz\_camera\_frame}$ using $\text{gaussian\_idx\_by\_splat\_idx}[i]$, compute Euclidean depth $d_i = \sqrt{x^2 + y^2 + z^2}$, write to $\text{depth\_image}$, set $\text{found\_depth} = \text{true}$, and break the loop [S2, unofficial].

### Parameters
*   `alpha_threshold`: Float. The accumulated alpha value at which the kernel stops accumulating for a pixel and returns the current Gaussian's depth [S2, unofficial].
*   `CHUNK_SIZE`: Integer template parameter. Controls shared memory usage per tile block [S2, unofficial].

### Edge Cases and Pitfalls
*   **Conic Matrix Instability:** The conic matrix must be positive definite [S2, unofficial]. Adding $0.25$ to the diagonal elements $a$ and $c$ prevents numerical instability when the covariance is near-singular [S2, unofficial].
*   **Shared Memory Synchronization:** $\_\_syncthreads()$ must be called before and after loading data into shared memory to ensure all threads have completed the load before any thread reads the data [S2, unofficial].
*   **Boundary Conditions:** Pixels outside the image bounds ($u\_splat \ge \text{image\_width}$ or $v\_splat \ge \text{image\_height}$) are skipped [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def depth_aware_rasterization(
    xyz_camera_frame: np.ndarray,  # (N, 3)
    uvs: np.ndarray,               # (N, 2)
    opacity: np.ndarray,           # (N, 1)
    conic: np.ndarray,             # (N, 3)
    splat_start_end_idx_by_tile_idx: np.ndarray, # (T+1,)
    gaussian_idx_by_splat_idx: np.ndarray,       # (S,)
    image_width: int,
    image_height: int,
    alpha_threshold: float = 0.95,
    chunk_size: int = 256,
    eps: float = 1e-6
) -> np.ndarray:
    """
    Simulates the depth-aware Gaussian rasterization logic.
    Processes tiles and chunks to match the CUDA kernel behavior.
    """
    H, W = image_height, image_width
    depth_image = np.zeros((H, W), dtype=np.float32)
    
    tile_h, tile_w = 16, 16
    num_tiles_x = (W + tile_w - 1) // tile_w
    num_tiles_y = (H + tile_h - 1) // tile_h
    
    for ty in range(num_tiles_y):
        for tx in range(num_tiles_x):
            tile_idx = tx + ty * num_tiles_x
            
            start_idx = splat_start_end_idx_by_tile_idx[tile_idx]
            end_idx = splat_start_end_idx_by_tile_idx[tile_idx + 1]
            num_splats_in_tile = end_idx - start_idx
            
            if num_splats_in_tile == 0:
                continue
                
            num_chunks = (num_splats_in_tile + chunk_size - 1) // chunk_size
            
            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * chunk_size
                chunk_end = min((chunk_idx + 1) * chunk_size, num_splats_in_tile)
                
                # Load chunk data (simulating shared memory)
                local_gaussian_indices = []
                local_uvs = []
                local_opacities = []
                local_conics = []
                
                for i in range(chunk_start, chunk_end):
                    global_splat_idx = start_idx + i
                    local_gaussian_indices.append(gaussian_idx_by_splat_idx[global_splat_idx])
                    local_uvs.append(uvs[global_splat_idx])
                    local_opacities.append(opacity[global_splat_idx])
                    local_conics.append(conic[global_splat_idx])
                
                # Process pixels in this tile
                y_start, y_end = ty * tile_h, min((ty + 1) * tile_h, H)
                x_start, x_end = tx * tile_w, min((tx + 1) * tile_w, W)
                
                for y in range(y_start, y_end):
                    for x in range(x_start, x_end):
                        alpha_accum = 0.0
                        depth_num = 0.0
                        alpha_pix = 0.0
                        found_depth = False
                        
                        for i in range(len(local_uvs)):
                            u_mean, v_mean = local_uvs[i]
                            alpha_i = local_opacities[i]
                            a, b, c = local_conics[i]
                            
                            # Conic regularization
                            a_reg = a + 0.25
                            c_reg = c + 0.25
                            b_reg = b * 0.5
                            
                            u_diff = x - u_mean
                            v_diff = y - v_mean
                            
                            det = a_reg * c_reg - b_reg * b_reg
                            if det == 0:
                                continue
                                
                            mh_sq = (c_reg * u_diff**2 - 2 * b_reg * u_diff * v_diff + a_reg * v_diff**2) / det
                            
                            # Weight calculation
                            weight = alpha_i * (1.0 - alpha_accum)
                            alpha_accum += weight
                            
                            # Depth calculation
                            g_idx = local_gaussian_indices[i]
                            xyz = xyz_camera_frame[g_idx]
                            depth_i = math.sqrt(xyz[0]**2 + xyz[1]**2 + xyz[2]**2)
                            
                            depth_num += depth_i * weight
                            alpha_pix += weight
                            
                            # Early termination check
                            if alpha_accum > alpha_threshold and not found_depth:
                                depth_image[y, x] = depth_i
                                found_depth = True
                                break
                        
                        if not found_depth:
                            if alpha_pix > eps:
                                depth_image[y, x] = depth_num / alpha_pix
                            else:
                                depth_image[y, x] = 0.0
                                
    return depth_image
```

## Operating characteristics
The kernel launches with a block size of $(16, 16, 1)$ and a grid size of $(\lceil W/16 \rceil, \lceil H/16 \rceil, 1)$ [S2, unofficial]. Shared memory usage is bounded by `CHUNK_SIZE` per tile block [S2, unofficial]. Early termination when `alpha_accum > alpha_threshold` reduces computation for occluded pixels [S2, unofficial]. Not given in the sources: exact asymptotic time and memory complexity, measured performance metrics on specific hardware, or quantitative bias analysis of the threshold versus continuous depth methods.

## Background
The method rasterizes Gaussians while computing depth, discriminants, and group indices for depth-based rendering [S1, unofficial]. Not given in the sources: specific introduction date, author names, or downstream application details.

## Sources
[S1] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S2] joeyan/gaussian_splatting, https://github.com/joeyan/gaussian_splatting, fetched 2026-11-03 (unofficial)
