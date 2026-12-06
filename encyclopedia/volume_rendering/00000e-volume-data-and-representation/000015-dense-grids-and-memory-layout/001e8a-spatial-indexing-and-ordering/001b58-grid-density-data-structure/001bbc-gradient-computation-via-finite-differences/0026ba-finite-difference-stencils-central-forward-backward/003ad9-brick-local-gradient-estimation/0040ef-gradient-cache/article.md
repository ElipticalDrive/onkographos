# Gradient Cache

Also called: Grimm et al. Gradient Cache, Per-brick Gradient Cache, Per Brick Gradient Caching

## Overview
The Gradient Cache is a per-brick caching mechanism that stores computed volume gradients to avoid redundant finite difference calculations during ray casting [S1, S2][S3, unofficial]. It differs from precomputing gradients for the entire volume by requiring only modest, volume-size-independent memory, and differs from cell-local caching by persisting across cells within a single brick [S3, unofficial]. It is a specialized optimization of [Brick-local Gradient Estimation](8810-brick-local-gradient-estimation.md) that trades repeated border computations for reduced intra-brick redundancy [S1].

## How it works
**Inputs:**
*   Volume data decomposed into bricks [S1, S2].
*   Brick dimensions: $B_x, B_y, B_z$ (number of voxels per brick) [S3, unofficial].
*   Current brick being processed [S2].

**Outputs:**
*   Cached gradient values for grid points within the current brick [S1][S3, unofficial].
*   Validity bits indicating which gradients have been computed [S1][S3, unofficial].

**Data Structures:**
1.  **Gradient Cache:** An array storing 3-component gradients [S3, unofficial].
    *   Size: $(B_x + 1) \times (B_y + 1) \times (B_z + 1)$ entries [S3, unofficial].
    *   The $+1$ dimension allows interpolation across brick boundaries [S3, unofficial].
    *   Each entry stores 3 single-precision floating-point numbers (4 bytes each), totaling 12 bytes per entry [S3, unofficial].
2.  **Valid Bit Array:** A bit array indicating cache presence [S3, unofficial].
    *   Size: $(B_x + 1) \times (B_y + 1) \times (B_z + 1)$ bits [S3, unofficial].
    *   Bit value `1` indicates the gradient is computed and stored; `0` indicates it is not [S3, unofficial].

**Algorithm:**
The cache is initialized (cleared) when processing begins for a brick and flushed (reset) when processing ends [S1, S2].
1.  **Ray Entry:** When a ray enters a new cell within the current brick, identify the eight corner grid points of that cell [S3, unofficial].
2.  **Cache Query:** For each of the eight corners:
    a.  Calculate the index of the corner in the cache and bit array [G].
    b.  Check the corresponding bit in the Valid Bit Array [S3, unofficial].
3.  **Cache Miss (Bit is 0):**
    a.  Compute the gradient at the corner using finite differences (e.g., central differences) on the volume data [S3, unofficial].
    b.  Store the 3-component gradient in the Gradient Cache at the corresponding index [S3, unofficial].
    c.  Set the corresponding bit in the Valid Bit Array to `1` [S3, unofficial].
4.  **Cache Hit (Bit is 1):**
    a.  Retrieve the pre-computed gradient from the Gradient Cache at the corresponding index [S3, unofficial].
5.  **Brick Completion:** After all rays for the current brick are processed, reset the Valid Bit Array to all zeros and discard the Gradient Cache contents to prepare for the next brick [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def process_brick(volume_data, brick_origin, brick_dims, rays, step_size=0.5):
    """
    Process a single brick using the Gradient Cache.
    """
    bx, by, bz = brick_dims
    W, H, D = bx + 1, by + 1, bz + 1
    cache_size = W * H * D
    
    # Initialize cache and bit array
    gradient_cache = [None] * cache_size
    valid_bits = [0] * cache_size
    
    rendered_output = []
    
    for ray in rays:
        pos = list(ray.origin)
        dir = list(ray.direction)
        alpha = 0.0
        color = [0.0, 0.0, 0.0]
        
        # Clamp start position to brick bounds
        for i in range(3):
            pos[i] = max(brick_origin[i], min(pos[i], brick_origin[i] + brick_dims[i]))
            
        # Trace ray through brick
        while brick_origin[0] <= pos[0] <= brick_origin[0] + brick_dims[0] and \
              brick_origin[1] <= pos[1] <= brick_origin[1] + brick_dims[1] and \
              brick_origin[2] <= pos[2] <= brick_origin[2] + brick_dims[2]:
            
            # Cell indices for the 8 corners
            cx, cy, cz = int(pos[0]), int(pos[1]), int(pos[2])
            cx = max(0, min(cx, bx))
            cy = max(0, min(cy, by))
            cz = max(0, min(cz, bz))
            
            corner_grads = []
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        gx, gy, gz = cx + dx, cy + dy, cz + dz
                        idx = gz * (W * H) + gy * W + gx
                        
                        if valid_bits[idx] == 0:
                            # Central difference gradient computation
                            sx, sy, sz = max(0, min(gx, bx-1)), max(0, min(gy, by-1)), max(0, min(gz, bz-1))
                            grad = compute_central_diff(volume_data, sx, sy, sz)
                            gradient_cache[idx] = grad
                            valid_bits[idx] = 1
                        else:
                            grad = gradient_cache[idx]
                        corner_grads.append(grad)
            
            # Trilinear interpolation of gradient vector
            fx, fy, fz = pos[0] - cx, pos[1] - cy, pos[2] - cz
            grad_at_pos = trilinear_interpolate(corner_grads, fx, fy, fz)
            
            # Front-to-back compositing (simplified shading using cached gradient)
            density = volume_data[max(0, min(int(pos[0]), bx)), max(0, min(int(pos[1]), by)), max(0, min(int(pos[2]), bz))]
            alpha_contribution = 1.0 - math.exp(-density * step_size)
            color[0] += alpha * alpha_contribution * grad_at_pos[0]
            color[1] += alpha * alpha_contribution * grad_at_pos[1]
            color[2] += alpha * alpha_contribution * grad_at_pos[2]
            alpha *= (1.0 - alpha_contribution)
            
            pos[0] += dir[0] * step_size
            pos[1] += dir[1] * step_size
            pos[2] += dir[2] * step_size
            
        rendered_output.append(color)
        
    # Reset cache for next brick
    valid_bits = [0] * cache_size
    gradient_cache = [None] * cache_size
    return rendered_output

def compute_central_diff(volume, x, y, z):
    dx = (volume[x+1, y, z] - volume[x-1, y, z]) / 2.0
    dy = (volume[x, y+1, z] - volume[x, y-1, z]) / 2.0
    dz = (volume[x, y, z+1] - volume[x, y, z-1]) / 2.0
    return [dx, dy, dz]

def trilinear_interpolate(corners, fx, fy, fz):
    # corners is a flat list of 8 [gx, gy, gz] gradients
    v00 = [corners[0][i]*(1-fx) + corners[1][i]*fx for i in range(3)]
    v10 = [corners[2][i]*(1-fx) + corners[3][i]*fx for i in range(3)]
    v01 = [corners[4][i]*(1-fx) + corners[5][i]*fx for i in range(3)]
    v11 = [corners[6][i]*(1-fx) + corners[7][i]*fx for i in range(3)]
    
    v0 = [v00[i]*(1-fy) + v10[i]*fy for i in range(3)]
    v1 = [v01[i]*(1-fy) + v11[i]*fy for i in range(3)]
    
    return [v0[i]*(1-fz) + v1[i]*fz for i in range(3)]
```

**Parameters:**
*   Brick dimensions ($B_x, B_y, B_z$): Not given in the sources.
*   Floating-point precision: Single precision (4 bytes) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Border Redundancy:** Gradients at brick boundaries are computed multiple times (up to 8 times for a corner shared by 8 bricks) because the cache is reset per brick [S1, S2][S3, unofficial]. This is considered a low performance penalty because the number of shared gradients is small compared to the total [S2].
*   **Perspective Distortion:** High speedup is primarily observed with orthogonal projection [S1].
*   **Cache Reset Overhead:** The cache must be fully reset between bricks [S2].
*   **Memory Complexity:** Memory usage is independent of the total volume size and depends only on the brick size [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces gradient computation cost by a factor of approximately 2.2 on average for orthogonal projection [S1].
*   **Memory Complexity:** Memory usage is independent of the total volume size and depends only on the brick size. Cache size is $12 \times (B_x + 1)(B_y + 1)(B_z + 1)$ bytes [S3, unofficial]. This is significantly less than precomputing gradients for the entire volume, which increases dataset size by a factor of 4 (assuming 2-byte components) or more [S3, unofficial].
*   **Strengths:** Requires only a modest amount of memory, independent of volume size, and avoids the storage overhead of precomputed gradients [S3, unofficial]. Provides an average speedup of ~2.2 for orthogonal projection [S1].
*   **Limitations:** Reduced effectiveness in perspective rendering due to lower cache reuse; redundant computation at brick boundaries [S1, S2].
*   **When to use:** Orthographic projection, large datasets where precomputing gradients is too memory-intensive, interactive rendering requiring on-the-fly gradient estimation [S1][S3, unofficial].
*   **When not to use:** Perspective rendering with significant ray divergence, or when brick boundaries are frequent relative to ray density [S1].

## Background
The Gradient Cache was proposed by Grimm et al. in 2004 [S1, S2]. It was introduced as an optimization for interactive volume rendering with ray tracing, specifically addressing the computational cost of gradient estimation in the "derivative first" manner [S1]. It was developed to balance performance and memory usage for large medical datasets, where precomputing gradients was deemed too expensive [S3, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
[S3] Efficient Volume Visualization of Large Medical Datasets, https://old.cescg.org/CESCG-2004/web/Bruckner-Stefan/html/, fetched 2026-10-30 (unofficial)
